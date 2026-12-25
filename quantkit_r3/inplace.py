import os
import zlib
import torch
import torch.nn.functional as F
from quantkit_r3.bf16 import bf16_round
from quantkit_r3.quant import GroupQuant
V_MIN_LOG2, V_PER_OCTAVE = (-60.0, 5.0)
_ANCH_HL = float(os.environ.get('SN56_ANCHOR', '0') or 0)
_ANCH_EVERY = int(os.environ.get('SN56_ANCHOR_EVERY', '10') or 10)

def _step(X, m, v, q, g, s, sm, sv, s0, z, col, d_col, d_row, lo, hi, lr, lrs, b1, b2, c1, c2, sg, unit, gl=None, sam=0.0, sam_ir=None):
    dither = (d_col + d_row) % 1.0 - 0.5
    if gl is not None:
        lr, lrs = (lr * gl.unsqueeze(-1), lrs * gl)
    base = s0.unsqueeze(-1) * col * unit
    W = X.float() * base
    t = bf16_round(s).unsqueeze(-1) * col
    zz = z.unsqueeze(-1)
    x = W / t + zz
    gf = g.float() * sg
    r = x.round().clamp(lo, hi)
    inside = (x >= lo - 0.5) & (x <= hi + 0.5)
    gs = (gf * torch.where(inside, r - x, r - zz) * col).sum(-1)
    gw = gf * inside
    mn = m.float() * b1 + gw * (1 - b1)
    v32 = v.dtype == torch.float32
    old = v if v32 else torch.where(v == 0, 0.0, torch.exp2(v.float() * (1.0 / V_PER_OCTAVE) + V_MIN_LOG2))
    vn = old * b2 + gw * gw * (1 - b2)
    sm2 = sm * b1 + gs * (1 - b1)
    sv2 = sv * b2 + gs * gs * (1 - b2)
    s2 = (s - lrs * (sm2 / c1) / ((sv2 / c2).sqrt() + 1e-08)).clamp(min=1e-07)
    W2 = W - lr * (mn / c1) / ((vn / c2).sqrt() + 1e-08)
    X2 = (W2 / base + dither).round().clamp(-32767, 32767)
    t2 = bf16_round(s2).unsqueeze(-1) * col
    r2 = (X2 * base / t2 + zz).round().clamp(lo, hi)
    qn = (r2 - zz) * t2
    if sam and sam_ir is not None:
        qn = qn + sam * t2 * (g.float() * inside * sam_ir).clamp(-3.0, 3.0)
    elif sam:
        qn = qn + sam * t2 * (mn / c1 / ((vn / c2).sqrt() + 1e-08)).clamp(-1.0, 1.0)
    X.copy_(X2)
    m.copy_(mn)
    if v32:
        v.copy_(vn)
    else:
        v.copy_(torch.where(vn < 2.0 ** V_MIN_LOG2, 0.0, ((torch.log2(vn.clamp(min=2.0 ** V_MIN_LOG2)) - V_MIN_LOG2) * V_PER_OCTAVE - dither).round().clamp(1, 255)))
    q.copy_(qn)
    s.copy_(s2)
    sm.copy_(sm2)
    sv.copy_(sv2)

class Clock:

    def __init__(self, betas=(0.9, 0.98), accum=1, seed=0, dev=None):
        self.lr = self.lrs = 0.0
        self.t, self.b1, self.b2, self.accum, self.scale_g = (1, betas[0], betas[1], accum, 1.0)
        self.seed, self.norms = (seed, [])
        self.dev, self.gen = (dev, None)
        self._key = self._sc = self._host = None
        self.pending = None
        self.defer, self.deferred = (False, [])
        self.n_upd = 0

    def pair_with(self, pair, rank: int, layers: dict, seed: int=1234) -> None:
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        for n, q in layers.items():
            q.pair, q.rank, q.key, q.nx = (pair, rank, n, 0)

    def start(self, t: int, lr: float, lrs: float, accum: int, clip: float) -> None:
        self.t, self.lr, self.lrs, self.accum = (t, lr, lrs, accum)
        if self.defer:
            self.norms = []
        elif self.norms:
            self.scale_g = (clip / (torch.stack(self.norms).norm().double() + 1e-06)).clamp(max=1.0).float()
            self.norms = []

    @torch.no_grad()
    def run_deferred(self, clip: float) -> None:
        items, self.deferred = (self.deferred, [])
        if not items:
            return
        norms = [p.grad.norm(dtype=torch.float32) for _, p in items]
        stacked = torch.stack(norms)
        self.scale_g = (clip / (stacked.norm().double() + 1e-06)).clamp(max=1.0).float()
        if os.environ.get('SN56_SKIP_UNUSED_REST_GRADS', '0') != '1':
            for q, p in items:
                q._update(p, None)
            self.norms = []
            return
        caps = torch.minimum(self.scale_g, 1.0 / (stacked + 1e-06)).unbind()
        for (q, p), norm, cap in zip(items, norms, caps, strict=True):
            q._update(p, None, cached_norm=norm, cached_cap=cap)
        self.norms = []

    def flush(self) -> None:
        if self.pending is not None:
            q, p, h = self.pending
            self.pending = None
            q._update(p, h)

    def scalars(self, dev):
        sg = self.scale_g
        key = (self.t, self.lr, self.lrs, id(sg) if torch.is_tensor(sg) else sg, str(dev))
        if self._key != key:
            vals = [self.lr, self.lrs, 1 - self.b1 ** self.t, 1 - self.b2 ** self.t] + ([] if torch.is_tensor(sg) else [sg])
            host = torch.tensor(vals, dtype=torch.float32)
            if torch.device(dev).type == 'cuda':
                host = host.pin_memory()
            t = host.to(dev, non_blocking=True)
            self._vec = t
            self._host, self._key = (host, key)
            self._sc = (t[0], t[1], t[2], t[3], sg.to(dev) if torch.is_tensor(sg) else t[4])
        return self._sc

class InplaceLinear(torch.nn.Module):
    trains_latent = True
    sam_l2 = False
    sam = 0.0
    glr = None
    lr_mult = None
    norm_fn = None
    cached = None
    pair = None
    fused = False
    lattice = None
    lid = 0

    def __init__(self, lin: torch.nn.Linear, gq, lo: int, hi: int, clock: Clock, col=None, unit_bits: int=11, use_compile=True, latent=None, margin: float=0.45, v32: bool=False):
        super().__init__()
        dev = lin.weight.device
        self.bits, self.group, self.lo, self.hi, self.clock, self.unit = (gq.bits, gq.group_size, lo, hi, clock, 2.0 ** (-unit_bits))
        o, i = lin.weight.shape
        self.out_features, self.in_features = (o, i)
        self.use_compile, self.latent_init = (use_compile, latent)
        s = gq.scale.to(dev).float().view(o, -1).contiguous()
        z = (gq.zero if gq.zero is not None else torch.zeros_like(gq.scale)).to(dev).float().view(o, -1).contiguous()
        sh = (o, s.shape[1], i // s.shape[1])
        w = lin.weight.data.float().view(sh)
        self.col = torch.ones(1, device=dev) if col is None else col.to(dev).float()
        colv = self.col
        if latent is None:
            q = gq.q.to(dev).float().view(sh)
            deq = (q - z.unsqueeze(-1)) * s.unsqueeze(-1)
            lim = margin * s.unsqueeze(-1)
            w = deq + torch.maximum(torch.minimum(w - deq, lim), -lim)
        self.register_buffer('X', (w / (s.unsqueeze(-1) * colv * self.unit)).round().clamp(-32767, 32767).to(torch.int16))
        self.register_buffer('m', torch.zeros(sh, dtype=torch.bfloat16, device=dev))
        self.register_buffer('v', torch.zeros(sh, dtype=torch.float32 if v32 else torch.uint8, device=dev))
        self.register_buffer('sm', torch.zeros_like(s))
        self.register_buffer('sv', torch.zeros_like(s))
        self.register_buffer('s0', s.clone())
        self.register_buffer('scale', s.clone())
        self.register_buffer('zero', z)
        self.weight = torch.nn.Parameter(torch.empty(o, i, dtype=torch.bfloat16, device=dev))
        self.bias = lin.bias
        self.requant()
        from quantkit_r3.qat import compiled
        self.fn = compiled(_step, static=True) if use_compile else _step
        if use_compile and dev.type == 'cuda' and (os.environ.get('SN56_TRITON_UPDATE', '1') == '1'):
            from quantkit_r3.inplace_triton import step_triton, triton
            if triton is not None:
                self.fused = os.environ.get('SN56_TRITON_FUSE', '0') == '1'
                self.fn = step_triton
        self.count = 0
        self.weight.register_post_accumulate_grad_hook(self._hook)

    @torch.no_grad()
    def _lv(self):
        t = bf16_round(self.scale).unsqueeze(-1) * self.col
        x = self.X.float() * (self.s0.unsqueeze(-1) * self.col * self.unit) / t + self.zero.unsqueeze(-1)
        return (x.round().clamp(self.lo, self.hi), t)

    @torch.no_grad()
    def requant(self):
        if self.lattice == 'e8':
            if self.X.is_cuda and self.use_compile and (os.environ.get('SN56_E8_KERNEL', '1') == '1'):
                from quantkit_r3.e8_triton import e8_requant, triton
                if triton is not None:
                    e8_requant(self.X, self.s0, self.scale, self.col, self.unit, self.weight.data)
                    return
            P, t = self._e8()
            self.weight.data.copy_((P * t).view(self.weight.shape))
            return
        r, t = self._lv()
        self.weight.data.copy_(((r - self.zero.unsqueeze(-1)) * t).view(self.weight.shape))

    @torch.no_grad()
    def _e8(self):
        from quantkit_r3.e8 import quantise
        t = bf16_round(self.scale).unsqueeze(-1) * self.col
        x = self.X.float() * (self.s0.unsqueeze(-1) * self.col * self.unit) / t
        o = self.X.shape[0]
        return (quantise(x.reshape(o, -1)).view(x.shape), t)

    @torch.no_grad()
    def points(self):
        t = (bf16_round(self.scale).unsqueeze(-1) * self.col).reshape(self.weight.shape[0], -1)
        return torch.round(self.weight.detach().float() / t * 2) * 0.5

    @torch.no_grad()
    def _hook(self, p):
        self.count += 1
        if self.count < self.clock.accum:
            return
        self.count = 0
        c = self.clock
        if c.defer and self.pair is None:
            c.deferred.append((self, p))
            return
        if self.pair is not None and (not self.pair.aborted):
            if self.pair.overlap:
                from quantkit_r3.pair import start_avg
                starter = getattr(self.pair, 'start_avg', None)
                h = (starter or (lambda *a: start_avg(self.pair, *a)))((self.key, self.nx), self.rank, p.grad)
                self.nx += 1
                prev, c.pending = (c.pending, (self, p, h))
                if prev is not None:
                    prev[0]._update(prev[1], prev[2])
                return
            self.pair.avg_((self.key, self.nx), self.rank, p.grad)
            self.nx += 1
        self._update(p, None)

    @torch.no_grad()
    def _update(self, p, h, *, cached_norm=None, cached_cap=None):
        c, o, n = (self.clock, self.X.shape[0], self.X.shape[2])
        c.n_upd += 1
        dev, sh = (p.device, self.X.shape)
        if h is not None:
            from quantkit_r3.pair import finish_avg
            finisher = getattr(self.pair, 'finish_avg', None)
            (finisher or (lambda *a: finish_avg(self.pair, *a)))(h, self.rank)
            if self.fused and getattr(self.pair, 'summed', False):
                p.grad.mul_(0.5)
        lr, lrs, c1, c2, sg_c = c.scalars(dev)
        if self.lr_mult is not None:
            lv = c._vec[:2] * self.lr_mult
            lr, lrs = (lv[0], lv[1])
        half = h is not None and getattr(self.pair, 'summed', False) and (not self.fused)
        if self.norm_fn is not None:
            n_g = self.norm_fn(p.grad)
        elif cached_norm is not None:
            n_g = cached_norm
        else:
            n_g = p.grad.norm(dtype=torch.float32)
        if half:
            n_g = n_g * 0.5
        c.norms.append(n_g)
        if self.fused:
            seed = c.t * 1000003 + self.lid * 7919 + c.seed & 2147483647
            self.fn(self.X, self.m, self.v, p.data.view(sh), p.grad.view(sh), self.scale, self.sm, self.sv, self.s0, self.zero, self.col, None, None, self.lo, self.hi, lr, lrs, c.b1, c.b2, c1, c2, sg_c, self.unit, n_g=n_g, seed=seed, write_q=not self.lattice, frozen_steps=c.lrs == 0 and os.environ.get('SN56_SKIP_FROZEN', '1') == '1', **{'gl': self.glr} if self.glr is not None else {}, **{'sam': self.sam} if self.sam else {}, **{'sam_ir': p.grad.numel() ** 0.5 / (n_g + 1e-12)} if self.sam and self.sam_l2 else {})
            p.grad = None
            if self.lattice:
                self.requant()
            return
        sg = cached_cap
        if sg is None or self.norm_fn is not None:
            sg = torch.minimum(sg_c, 1.0 / (n_g + 1e-06))
        if half:
            sg = sg * 0.5
        d_col, d_row = (torch.rand(1, 1, n, device=dev, generator=c.gen), torch.rand(o, sh[1], 1, device=dev, generator=c.gen))
        kw = {} if self.glr is None else {'gl': self.glr}
        if self.sam:
            kw['sam'] = self.sam
            if self.sam_l2:
                kw['sam_ir'] = p.grad.numel() ** 0.5 / ((n_g * 2 if half else n_g) + 1e-12)
        if self.fn.__name__ == 'step_triton':
            if self.lattice:
                kw['write_q'] = False
            if c.lrs == 0 and os.environ.get('SN56_SKIP_FROZEN', '1') == '1':
                kw['frozen_steps'] = True
        self.fn(self.X, self.m, self.v, p.data.view(sh), p.grad.view(sh), self.scale, self.sm, self.sv, self.s0, self.zero, self.col, d_col, d_row, self.lo, self.hi, lr, lrs, c.b1, c.b2, c1, c2, sg, self.unit, **kw)
        p.grad = None
        if self.lattice:
            self.requant()

    def forward(self, x):
        return F.linear(x, self.weight, None if self.bias is None else self.bias.to(x.dtype))

    @torch.no_grad()
    def free(self):
        for n in ('X', 'm', 'v', 'sm', 'sv', 's0', 'scale', 'zero'):
            setattr(self, n, torch.empty(0))
        self.weight.grad = None
        self.weight.data = torch.empty(0)

    @torch.no_grad()
    def reset_moments(self):
        for t in (self.m, self.v, self.sm, self.sv):
            t.zero_()

    @torch.no_grad()
    def begin_step(self):
        from quantkit_r3.qat import _QN
        if _ANCH_HL > 0 and self.training and (not self.lattice):
            self._anchor()
        if _QN['p'] > 0 and self.training and (not self.lattice):
            o, G, n = self.X.shape
            mk = torch.rand(o, G, 1, device=self.X.device) < _QN['p']
            lat = (self.X.float() * (self.s0.unsqueeze(-1) * self.col * self.unit)).to(torch.bfloat16)
            w = self.weight.data.view(o, G, n)
            w.copy_(torch.where(mk, lat, w))

    @torch.no_grad()
    def _anchor(self):
        if getattr(self, 'X0', None) is None:
            self.X0 = self.X.clone()
            self.S0a = self.scale.clone()
            self._ak = 0
            return
        self._ak += 1
        if self._ak % _ANCH_EVERY:
            return
        f = 2.0 ** (-_ANCH_EVERY / _ANCH_HL)
        d = (self.X.float() - self.X0.float()) * f
        self.X.copy_((self.X0.float() + d + torch.rand_like(d) - 0.5).round().clamp(-32767, 32767))
        self.scale.copy_(self.S0a + (self.scale - self.S0a) * f)
        self.requant()

    def end_step(self):
        pass

    @torch.no_grad()
    def levels(self):
        return self._lv()[0].view(self.weight.shape).to(torch.int8)

    @torch.no_grad()
    def export(self):
        return GroupQuant(self.levels().cpu(), self.scale.to(torch.bfloat16).cpu(), self.zero.to(torch.int8).cpu(), self.bits, self.group)

def wrap_inplace(model, inits: dict, make) -> dict:
    mods = dict(model.named_modules())
    out = {}
    for name in list(inits):
        path = name[:-len('.weight')]
        parent, leaf = path.rsplit('.', 1)
        q = make(mods[path], inits[name])
        q.lid = zlib.crc32(name.encode()) & 1048575
        setattr(mods[parent], leaf, q)
        out[name] = q
    return out
