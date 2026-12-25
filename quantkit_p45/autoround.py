"""AutoRound-style block-wise rounding (Cheng et al. 2023, "Optimize Weight Rounding via Signed Gradient Descent").

Per decoder layer, every quantised Linear learns
  * a rounding offset V in [-0.5, 0.5] per weight:  q = clamp(round(W / s + V + z), lo, hi)
  * per-group clipping factors alpha (low end) and beta (high end) of the asymmetric range, bounded to [clip_min, clip_max]
    relative to the start range: wmin = alpha * wmin0, wmax = beta * wmax0, s = (wmax - wmin) / (hi - lo),
    z = round(lo - wmin / s)
with SignSGD (step lr * sign(grad), lr decaying linearly to 0) on the relative output MSE of the layer against the bf16
layer. The layer's inputs come from the already-quantised layers below, its targets from the bf16 prefix (as in
blockwise.quantise_blocks). The parameters of the iteration with the lowest batch loss are kept, and the layer falls back
to its start when that is not better on a fixed probe set.

The start range comes from a GroupQuant start (the MSE init): with V = 0 and alpha = beta = 1 the layer reproduces the
start's scale, zero point and nearest-rounding codes exactly. Rounding uses the straight-through estimator; the scale is
rounded to bf16 in the forward pass (straight-through), so the trained layer equals its export."""

import gc
import os
import time

import torch

from quantkit_p45.quant import GroupQuant


def _round_ste(x):
    return x + (torch.round(x) - x).detach()


class ARLinear(torch.nn.Module):
    """A Linear with learnable rounding offsets and clipping factors over a fixed bf16 weight."""

    def __init__(self, lin: torch.nn.Linear, gq: GroupQuant, clip=(0.5, 1.5)):
        super().__init__()
        o, i = lin.weight.shape
        g = gq.group_size
        self.out_features, self.in_features, self.group, self.bits = o, i, g, gq.bits
        self.lo, self.hi = -(1 << (gq.bits - 1)), (1 << (gq.bits - 1)) - 1
        dev = lin.weight.device
        self.register_buffer("w", lin.weight.detach().float().view(o, i // g, g).clone())
        s0 = gq.scale.to(dev).float().view(o, -1, 1)
        z0 = (gq.zero.to(dev).float() if gq.zero is not None else torch.zeros_like(gq.scale, dtype=torch.float32, device=dev)).view(o, -1, 1)
        # the start's representable range: codes lo..hi map to (lo - z0) s0 .. (hi - z0) s0; kept in units of s0 so that the
        # identity start reproduces s0 and z0 bit-exactly
        self.register_buffer("s0", s0.clamp_min(1e-8))
        self.register_buffer("lo0", (self.lo - z0).clamp(max=-1e-3))
        self.register_buffer("hi0", (self.hi - z0).clamp(min=1e-3))
        self.v = torch.nn.Parameter(torch.zeros(o, i // g, g, device=dev))
        self.alpha = torch.nn.Parameter(torch.ones(o, i // g, 1, device=dev))
        self.beta = torch.nn.Parameter(torch.ones(o, i // g, 1, device=dev))
        self.clip = clip
        self.bias = lin.bias

    def _params(self):
        lo_u, hi_u = self.lo0 * self.alpha, self.hi0 * self.beta  # clipped range in units of s0
        s = (self.s0 * ((hi_u - lo_u) / (self.hi - self.lo))).clamp_min(1e-8)
        s = s + (s.to(torch.bfloat16).float() - s).detach()  # the exported scale is bf16
        z = _round_ste(self.lo - lo_u * (self.s0 / s)).clamp(self.lo, self.hi)
        return s, z

    def qweight(self):
        s, z = self._params()
        q = _round_ste(self.w / s + self.v + z).clamp(self.lo, self.hi)  # z inside the rounding: ties as mse_init
        return ((q - z) * s).view(self.out_features, self.in_features)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.qweight().to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    @torch.no_grad()
    def project(self):
        self.v.clamp_(-0.5, 0.5)
        self.alpha.clamp_(*self.clip)
        self.beta.clamp_(*self.clip)

    @torch.no_grad()
    def export(self) -> GroupQuant:
        s, z = self._params()
        q = torch.round(self.w / s + self.v + z).clamp(self.lo, self.hi)
        o, i = self.out_features, self.in_features
        return GroupQuant(q.view(o, i).to(torch.int8).cpu(), s.view(o, -1).to(torch.bfloat16).cpu(), z.view(o, -1).to(torch.int8).cpu(),
                          self.bits, self.group)


def pack_samples(examples, seq: int, n: int, seed: int):
    """n rows of seq tokens: shuffled examples' ids concatenated and cut (fewer rows when the data runs out)."""
    import random

    rng = random.Random(seed)
    order = rng.sample(range(len(examples)), len(examples))
    rows, buf = [], []
    for k in order:
        buf.extend(examples[k][0])
        while len(buf) >= seq and len(rows) < n:
            rows.append(buf[:seq])
            buf = buf[seq:]
        if len(rows) >= n:
            break
    if not rows and buf:
        rows.append(buf)
    return torch.tensor(rows, dtype=torch.long)


class _Stop(Exception):
    pass


@torch.no_grad()
def _layer0_inputs(model, ids, chunk=8):
    """Hidden states entering layer 0 for every row and the kwargs (position embeddings, mask) of one chunk."""
    layers = model.model.layers
    hs, kw = [], {}

    def catch(module, args, kwargs):
        hs.append(args[0].detach() if args else kwargs["hidden_states"].detach())
        if not kw:
            kw.update({k: v for k, v in kwargs.items() if k != "hidden_states"})
        raise _Stop

    h = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    try:
        for a in range(0, ids.shape[0], chunk):
            try:
                model.model(input_ids=ids[a : a + chunk].to(model.device), use_cache=False)
            except _Stop:
                pass
    finally:
        h.remove()
    return torch.cat(hs), kw


def _out(x):
    return x[0] if isinstance(x, (tuple, list)) else x


def _kw_for(kw, n, chunk):
    """kwargs captured on `chunk` rows, for a call on n rows (masks with a batch dimension are cut or kept)."""
    out = {}
    for k, v in kw.items():
        if torch.is_tensor(v) and v.dim() == 4 and v.shape[0] == chunk and n != chunk:
            v = v[:1].expand(n, *v.shape[1:]) if n > 1 else v[:1]
        out[k] = v
    return out


def autoround_blocks(student, inits: dict, examples, seconds: float, log=print, seed=0, iters=200, lr=None, batch=8, seq=2048,
                     n_samples=512, clip=(0.5, 1.5), exports=None) -> dict:
    """Run AutoRound over every decoder layer of `student` within `seconds` (adaptive per layer: the time left is split over
    the layers left, and a layer's iteration count is cut when its measured step time would overrun its share). inits:
    {param name: GroupQuant} start per quantised weight. Each trained layer's Linears are replaced by plain bf16 Linears
    holding the dequantised weights; exports gets {param name: GroupQuant}. Returns {layer: (init probe err, final probe
    err, iterations)}."""
    t_start = time.time()
    layers = student.model.layers
    dev = next(layers.parameters()).device
    ids = pack_samples(examples, seq, n_samples, seed)
    chunk = min(8, ids.shape[0])
    with torch.no_grad():
        x, kw = _layer0_inputs(student, ids, chunk)
    n = x.shape[0]
    log(f"autoround: {n} rows x {ids.shape[1]} tokens, {iters} iters, batch {batch}, clip {clip}, {seconds:.0f} s for {len(layers)} layers")
    del ids
    student_in, teacher_in = x, x
    run = lambda layer, H: torch.cat([_out(layer(H[a : a + chunk], **_kw_for(kw, H[a : a + chunk].shape[0], chunk)))  # noqa: E731
                                      for a in range(0, H.shape[0], chunk)])
    g = torch.Generator().manual_seed(seed)
    probe = torch.arange(min(n, max(batch, 8)))
    out = {}
    for li in range(len(layers)):
        t0 = time.time()
        layer = layers[li]
        prefix = f"model.layers.{li}."
        for p in layer.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            targets = run(layer, teacher_in)
            norm2 = targets.float().pow(2).mean((-1, -2)).clamp_min(1e-12)  # per row
        qs = {}
        for name, m in list(layer.named_modules()):
            if isinstance(m, torch.nn.Linear) and prefix + name + ".weight" in inits:
                parent, leaf = name.rsplit(".", 1) if "." in name else ("", name)
                host = layer.get_submodule(parent) if parent else layer
                q = ARLinear(m, inits[prefix + name + ".weight"], clip)
                setattr(host, leaf, q)
                qs[prefix + name + ".weight"] = (q, host, leaf, m)
        params = [p for q, *_ in qs.values() for p in (q.v, q.alpha, q.beta)]

        def loss_on(rows):
            H = student_in[rows]
            o = _out(layer(H, **_kw_for(kw, H.shape[0], chunk)))
            return ((o.float() - targets[rows].float()).pow(2).mean((-1, -2)) / norm2[rows]).mean()

        with torch.no_grad():
            e_init = float(loss_on(probe))
        # time share: what is left over the layers left (the propagation below costs about two forwards)
        left = seconds - (time.time() - t_start)
        share = max(0.0, left / (len(layers) - li))
        n_it, lr0 = iters, (lr if lr else 1.0 / iters)
        best, best_state, it = float("inf"), None, 0
        t_it = None
        while it < n_it:
            if it == 3:  # measured step time: cut the iterations (and rescale the default lr) to fit the share
                t_it = (time.time() - t_loop) / 3
                fit = int(max(0.0, share - (time.time() - t0)) / max(t_it, 1e-6)) + 3
                if fit < n_it:
                    n_it = max(it + 1, fit)
                    if not lr:
                        lr0 = 1.0 / n_it
            if it == 0:
                t_loop = time.time()
            rows = torch.randint(0, n, (min(batch, n),), generator=g)
            loss = loss_on(rows.to(student_in.device))
            lv = float(loss.detach())
            if lv < best:
                best = lv
                best_state = [p.detach().clone() for p in params]
            loss.backward()
            cur = lr0 * (1.0 - it / n_it)
            with torch.no_grad():
                for p in params:
                    if p.grad is not None:
                        p.add_(p.grad.sign(), alpha=-cur)
                        p.grad = None
                for q, *_ in qs.values():
                    q.project()
            it += 1
        with torch.no_grad():
            e_last = float(loss_on(probe))
            if best_state is not None:
                last = [p.detach().clone() for p in params]
                for p, b in zip(params, best_state):
                    p.copy_(b)
                e_best = float(loss_on(probe))
                if e_last < e_best:  # the batch-loss pick is noisy: keep whichever is better on the probe
                    for p, b in zip(params, last):
                        p.copy_(b)
                    e_best = e_last
                del last
            else:
                e_best = e_last
            if e_best > e_init:  # never worse than the start
                for q, *_ in qs.values():
                    q.v.zero_(), q.alpha.fill_(1.0), q.beta.fill_(1.0)
                e_best = e_init
            flips = []
            for path, (q, host, leaf, m) in qs.items():
                gq = q.export()
                s0 = inits[path]
                flips.append(float((gq.q.detach().cpu() != s0.q.detach().cpu()).float().mean()))
                if exports is not None:
                    exports[path] = gq
                lin = torch.nn.Linear(q.in_features, q.out_features, bias=q.bias is not None, device=dev, dtype=torch.bfloat16)
                lin.weight.data = gq.dequant().to(torch.bfloat16).to(dev).contiguous()
                if q.bias is not None:
                    lin.bias.data = q.bias.data
                lin.weight.requires_grad_(False)
                setattr(host, leaf, lin)
            student_in = run(layer, student_in)
            teacher_in = targets
        out[li] = (e_init, e_best, it)
        log(f"autoround block {li + 1}/{len(layers)}: {it} iters{f' ({t_it * 1e3:.0f} ms each)' if t_it else ''}, probe error "
            f"{e_init:.4f} -> {e_best:.4f}, codes changed {sum(flips) / max(len(flips), 1):.1%} ({time.time() - t0:.1f} s)")
        for path in qs:
            inits.pop(path, None)
        del qs, params, best_state, targets, norm2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def knobs():
    """The environment knobs of the fixed track's AutoRound stage."""
    e = os.environ.get
    iters = int(e("SN56_AR_ITERS", "200"))
    return dict(iters=iters, lr=float(e("SN56_AR_LR")) if e("SN56_AR_LR") else None, batch=int(e("SN56_AR_BATCH", "8")),
                seq=int(e("SN56_AR_SEQ", "2048")), n_samples=int(e("SN56_AR_SAMPLES", "512")),
                clip=(float(e("SN56_AR_CLIP_MIN", "0.5")), float(e("SN56_AR_CLIP_MAX", "1.5"))))
