"""Memory-lean quantisation-aware training: 7 bytes per weight instead of 22.

Each quantised Linear keeps its latent as 16-bit fixed point (in units of its initial step), a bf16 first moment, an
8-bit logarithmic second moment (dithered, so unbiased in the mean), and the bf16 quantised weight the forward pass uses. The update runs inside backward, as soon as a
layer's gradient exists, and writes the new quantised weight in place, so full-model gradients never coexist."""

import os
import zlib

import torch
import torch.nn.functional as F

from quantkit_c72.quant import GroupQuant


V_MIN_LOG2, V_PER_OCTAVE = -60.0, 5.0  # v from 2^-60 to 2^-9 in steps of 2^(1/5)


def _step(X, m, v, q, g, s, sm, sv, s0, z, col, d_col, d_row, lo, hi, lr, lrs, b1, b2, c1, c2, sg, unit):
    """One update. X int16 [o,G,n]; m, q, g bf16 [o,G,n]; v uint8 [o,G,n]; s, sm, sv, s0, z [o,G]; col [n-broadcastable].
    The dither is (d_col [1,1,n] + d_row [o,G,1]) mod 1 - 0.5, formed here so that it is fused into the update instead of
    being written out at the full weight shape in float32 (130 GB per 7B step)."""
    dither = (d_col + d_row) % 1.0 - 0.5
    base = (s0.unsqueeze(-1) * col) * unit
    W = X.float() * base
    t = s.to(torch.bfloat16).float().unsqueeze(-1) * col
    zz = z.unsqueeze(-1)
    x = W / t + zz
    gf = g.float() * sg
    r = x.round().clamp(lo, hi)
    inside = (x >= lo - 0.5) & (x <= hi + 0.5)
    gs = (gf * torch.where(inside, r - x, r - zz) * col).sum(-1)
    gw = gf * inside
    mn = m.float() * b1 + gw * (1 - b1)
    old = torch.where(v == 0, 0.0, torch.exp2(v.float() * (1.0 / V_PER_OCTAVE) + V_MIN_LOG2))
    vn = old * b2 + gw * gw * (1 - b2)
    sm2 = sm * b1 + gs * (1 - b1)
    sv2 = sv * b2 + gs * gs * (1 - b2)
    s2 = (s - lrs * (sm2 / c1) / ((sv2 / c2).sqrt() + 1e-8)).clamp(min=1e-7)
    W2 = W - lr * (mn / c1) / ((vn / c2).sqrt() + 1e-8)
    X2 = (W2 / base + dither).round().clamp(-32767, 32767)
    t2 = s2.to(torch.bfloat16).float().unsqueeze(-1) * col
    r2 = ((X2 * base) / t2 + zz).round().clamp(lo, hi)
    qn = (r2 - zz) * t2
    X.copy_(X2)
    m.copy_(mn)
    v.copy_(torch.where(vn < 2.0**V_MIN_LOG2, 0.0, ((torch.log2(vn.clamp(min=2.0**V_MIN_LOG2)) - V_MIN_LOG2) * V_PER_OCTAVE - dither).round().clamp(1, 255)))
    q.copy_(qn)
    s.copy_(s2)
    sm.copy_(sm2)
    sv.copy_(sv2)


class Clock:
    """Shared by every layer: learning rates, Adam step count, micro-batches per step."""

    def __init__(self, betas=(0.9, 0.98), accum=1, seed=0, dev=None):
        self.lr = self.lrs = 0.0
        self.t, self.b1, self.b2, self.accum, self.scale_g = 1, betas[0], betas[1], accum, 1.0
        self.seed, self.norms = seed, []
        self.dev, self.gen = dev, None  # gen: the dither's own generator, same seed on both replicas (quantkit_c72.pair)
        self._key = self._sc = self._host = None
        self.pending = None  # overlap: (layer, parameter, exchange handle) whose update waits for the next layer's hook

    def pair_with(self, pair, rank: int, layers: dict, seed: int = 1234) -> None:
        """Average every layer's gradient with the other replica (same names, same order) and dither from a shared seed."""
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        for n, q in layers.items():
            q.pair, q.rank, q.key, q.nx = pair, rank, n, 0

    def start(self, t: int, lr: float, lrs: float, accum: int, clip: float) -> None:
        """Before a step: rates, and the clip coefficient from the previous step's gradient norm (this step's is only known
        after every layer has already updated)."""
        self.t, self.lr, self.lrs, self.accum = t, lr, lrs, accum
        if self.norms:  # stays on the GPU (float64, as the Python float it replaces): no sync per step
            self.scale_g = (clip / (torch.stack(self.norms).norm().double() + 1e-6)).clamp(max=1.0).float()
            self.norms = []

    def flush(self) -> None:
        """Overlap mode: finish the last layer's deferred update (call after backward, before the next forward)."""
        if self.pending is not None:
            q, p, h = self.pending
            self.pending = None
            q._update(p, h)

    def scalars(self, dev):
        """(lr, lrs, 1 - b1^t, 1 - b2^t, scale_g) as float32 tensors on dev, built once per step for every layer: one
        asynchronous copy from pinned memory instead of five blocking copies (each a full stream sync) per layer."""
        sg = self.scale_g
        key = (self.t, self.lr, self.lrs, id(sg) if torch.is_tensor(sg) else sg, str(dev))
        if self._key != key:
            vals = [self.lr, self.lrs, 1 - self.b1**self.t, 1 - self.b2**self.t] + ([] if torch.is_tensor(sg) else [sg])
            host = torch.tensor(vals, dtype=torch.float32)
            if torch.device(dev).type == "cuda":
                host = host.pin_memory()
            t = host.to(dev, non_blocking=True)
            self._host, self._key = host, key  # keep the pinned buffer alive until the copy is long done
            self._sc = (t[0], t[1], t[2], t[3], sg.to(dev) if torch.is_tensor(sg) else t[4])
        return self._sc


class InplaceLinear(torch.nn.Module):
    trains_latent = True
    norm_fn = None  # SN56_TRITON_UPDATE: quantkit_c72.inplace_triton.grad_norm
    cached = None
    pair = None
    fused = False  # SN56_TRITON_FUSE (CUDA + Triton only)
    lattice = None  # "e8": weights are E8 points of the latent (quantkit_c72.e8), re-rounded after every update
    lid = 0  # wrap_inplace: from the layer's name, so both replicas seed its dither alike

    def __init__(self, lin: torch.nn.Linear, gq, lo: int, hi: int, clock: Clock, col=None, unit_bits: int = 11, use_compile=True, latent=None):
        super().__init__()
        dev = lin.weight.device
        self.bits, self.group, self.lo, self.hi, self.clock, self.unit = gq.bits, gq.group_size, lo, hi, clock, 2.0**-unit_bits
        o, i = lin.weight.shape
        self.out_features, self.in_features = o, i
        self.use_compile, self.latent_init = use_compile, latent  # quantkit_c72.ddp.layer_recipe rebuilds the layer from these
        s = gq.scale.to(dev).float().view(o, -1).contiguous()
        z = (gq.zero if gq.zero is not None else torch.zeros_like(gq.scale)).to(dev).float().view(o, -1).contiguous()
        sh = (o, s.shape[1], i // s.shape[1])
        w = lin.weight.data.float().view(sh)
        self.col = torch.ones(1, device=dev) if col is None else col.to(dev).float()
        colv = self.col
        if latent is None:  # fixed: the latent rounds to the given levels
            q = gq.q.to(dev).float().view(sh)
            deq = (q - z.unsqueeze(-1)) * s.unsqueeze(-1)
            lim = 0.45 * s.unsqueeze(-1)
            w = deq + torch.maximum(torch.minimum(w - deq, lim), -lim)
        self.register_buffer("X", (w / (s.unsqueeze(-1) * colv * self.unit)).round().clamp(-32767, 32767).to(torch.int16))
        self.register_buffer("m", torch.zeros(sh, dtype=torch.bfloat16, device=dev))
        self.register_buffer("v", torch.zeros(sh, dtype=torch.uint8, device=dev))
        self.register_buffer("sm", torch.zeros_like(s))
        self.register_buffer("sv", torch.zeros_like(s))
        self.register_buffer("s0", s.clone())
        self.register_buffer("scale", s.clone())
        self.register_buffer("zero", z)
        self.weight = torch.nn.Parameter(torch.empty(o, i, dtype=torch.bfloat16, device=dev))
        self.bias = lin.bias
        self.requant()
        from quantkit_c72.qat import compiled

        self.fn = compiled(_step, static=True) if use_compile else _step
        if use_compile and dev.type == "cuda" and os.environ.get("SN56_TRITON_UPDATE", "1") == "1":
            from quantkit_c72.inplace_triton import step_triton, triton

            if triton is not None:
                self.fused = os.environ.get("SN56_TRITON_FUSE", "0") == "1"
                self.fn = step_triton  # hand-written kernel (quantkit_c72/inplace_triton.py): 8B e2e 1 GPU 49.3% vs 46.7% MFU (H100); SN56_TRITON_UPDATE=0 for the compiled one
        self.count = 0
        self.weight.register_post_accumulate_grad_hook(self._hook)

    @torch.no_grad()
    def _lv(self):
        t = self.scale.to(torch.bfloat16).float().unsqueeze(-1) * self.col
        x = self.X.float() * (self.s0.unsqueeze(-1) * self.col * self.unit) / t + self.zero.unsqueeze(-1)
        return x.round().clamp(self.lo, self.hi), t

    @torch.no_grad()
    def requant(self):
        if self.lattice == "e8":
            if self.X.is_cuda and self.use_compile and os.environ.get("SN56_E8_KERNEL", "1") == "1":
                from quantkit_c72.e8_triton import e8_requant, triton

                if triton is not None:  # one fused pass (quantkit_c72/e8_triton.py), same arithmetic as _e8
                    e8_requant(self.X, self.s0, self.scale, self.col, self.unit, self.weight.data)
                    return
            P, t = self._e8()
            self.weight.data.copy_((P * t).view(self.weight.shape))  # both [o, 1, i]
            return
        r, t = self._lv()
        self.weight.data.copy_(((r - self.zero.unsqueeze(-1)) * t).view(self.weight.shape))

    @torch.no_grad()
    def _e8(self):
        """E8 points of the latent (freeform: one group per row, zero point 0) and the steps t [o, 1, i]."""
        from quantkit_c72.e8 import quantise

        t = self.scale.to(torch.bfloat16).float().unsqueeze(-1) * self.col
        x = self.X.float() * (self.s0.unsqueeze(-1) * self.col * self.unit) / t
        o = self.X.shape[0]
        return quantise(x.reshape(o, -1)).view(x.shape), t

    @torch.no_grad()
    def points(self):
        """The E8 points the forward weights hold: weight / steps, to the nearest half (exact: the bf16 rounding of
        P x step moves it by at most |P| x 2^-9 < 0.13 steps), so the export always equals what training saw."""
        t = (self.scale.to(torch.bfloat16).float().unsqueeze(-1) * self.col).reshape(self.weight.shape[0], -1)
        return torch.round(self.weight.detach().float() / t * 2) * 0.5

    @torch.no_grad()
    def _hook(self, p):
        self.count += 1
        if self.count < self.clock.accum:
            return
        self.count = 0
        c = self.clock
        if self.pair is not None and not self.pair.aborted:
            if self.pair.overlap:
                # Queue the exchange now; this layer's update runs at the next layer's hook (or Clock.flush), while
                # the compute stream goes on with the backward of the layers below.
                from quantkit_c72.pair import start_avg

                starter = getattr(self.pair, "start_avg", None)  # quantkit_c72.ddp.DistPair has its own (async all-reduce)
                h = (starter or (lambda *a: start_avg(self.pair, *a)))((self.key, self.nx), self.rank, p.grad)
                self.nx += 1
                prev, c.pending = c.pending, (self, p, h)
                if prev is not None:
                    prev[0]._update(prev[1], prev[2])
                return
            self.pair.avg_((self.key, self.nx), self.rank, p.grad)
            self.nx += 1
        self._update(p, None)

    @torch.no_grad()
    def _update(self, p, h):
        c, o, n = self.clock, self.X.shape[0], self.X.shape[2]
        dev, sh = p.device, self.X.shape
        if h is not None:
            from quantkit_c72.pair import finish_avg

            finisher = getattr(self.pair, "finish_avg", None)
            (finisher or (lambda *a: finish_avg(self.pair, *a)))(h, self.rank)
            if self.fused and getattr(self.pair, "summed", False):
                p.grad.mul_(0.5)  # the fused kernel takes the averaged gradient
        lr, lrs, c1, c2, sg_c = c.scalars(dev)
        # quantkit_c72.ddp.DistPair.summed: p.grad holds the replicas' sum; halving the norm and the gradient scale instead of
        # the gradient is exact (x 0.5 is) and saves a pass over every gradient per step. Not with the fused kernel.
        half = h is not None and getattr(self.pair, "summed", False) and not self.fused
        n_g = self.norm_fn(p.grad) if self.norm_fn is not None else p.grad.norm(dtype=torch.float32)
        if half:
            n_g = n_g * 0.5
        c.norms.append(n_g)
        if self.fused:  # SN56_TRITON_FUSE=1: spike cap and dither uniforms inside the Triton kernel (5 launches fewer)
            seed = (c.t * 1_000_003 + self.lid * 7_919 + c.seed) & 0x7FFFFFFF  # same on both replicas: shared step, name and seed
            self.fn(self.X, self.m, self.v, p.data.view(sh), p.grad.view(sh), self.scale, self.sm, self.sv, self.s0, self.zero, self.col, None, None,
                    self.lo, self.hi, lr, lrs, c.b1, c.b2, c1, c2, sg_c, self.unit, n_g=n_g, seed=seed, write_q=not self.lattice,
                    frozen_steps=c.lrs == 0 and os.environ.get("SN56_SKIP_FROZEN", "1") == "1")
            p.grad = None
            if self.lattice:
                self.requant()
            return
        # A layer alone above the whole clip budget (a spike the lagged coefficient cannot know) is cut to it.
        sg = torch.minimum(sg_c, 1.0 / (n_g + 1e-6))
        if half:
            sg = sg * 0.5
        d_col, d_row = torch.rand(1, 1, n, device=dev, generator=c.gen), torch.rand(o, sh[1], 1, device=dev, generator=c.gen)
        kw = {}
        if self.fn.__name__ == "step_triton":
            if self.lattice:
                kw["write_q"] = False  # the E8 kernel writes them
            if c.lrs == 0 and os.environ.get("SN56_SKIP_FROZEN", "1") == "1":
                kw["frozen_steps"] = True  # freeform: steps frozen, the kernel skips the step's gradient pass
        self.fn(self.X, self.m, self.v, p.data.view(sh), p.grad.view(sh), self.scale, self.sm, self.sv, self.s0, self.zero, self.col, d_col, d_row,
                self.lo, self.hi, lr, lrs, c.b1, c.b2, c1, c2, sg, self.unit, **kw)
        p.grad = None
        if self.lattice:  # the kernel wrote scalar levels' weights: replace them by the latent's E8 points
            self.requant()

    def forward(self, x):
        return F.linear(x, self.weight, None if self.bias is None else self.bias.to(x.dtype))

    @torch.no_grad()
    def free(self):
        """Drop every tensor. The gradient hook keeps this module reachable from C++, so dropping references is not enough."""
        for n in ("X", "m", "v", "sm", "sv", "s0", "scale", "zero"):
            setattr(self, n, torch.empty(0))
        self.weight.grad = None
        self.weight.data = torch.empty(0)

    @torch.no_grad()
    def reset_moments(self):
        for t in (self.m, self.v, self.sm, self.sv):
            t.zero_()

    def begin_step(self):
        pass

    def end_step(self):
        pass

    @torch.no_grad()
    def levels(self):
        return self._lv()[0].view(self.weight.shape).to(torch.int8)

    @torch.no_grad()
    def export(self):
        return GroupQuant(self.levels().cpu(), self.scale.to(torch.bfloat16).cpu(), self.zero.to(torch.int8).cpu(), self.bits, self.group)


def wrap_inplace(model, inits: dict, make) -> dict:
    """Replace the Linears named in inits; make(linear, gq) -> InplaceLinear."""
    mods = dict(model.named_modules())
    out = {}
    for name in list(inits):
        path = name[: -len(".weight")]
        parent, leaf = path.rsplit(".", 1)
        q = make(mods[path], inits[name])
        q.lid = zlib.crc32(name.encode()) & 0xFFFFF
        setattr(mods[parent], leaf, q)
        out[name] = q
    return out
