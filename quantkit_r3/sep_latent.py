import math
import os
import torch
U_SCALE = 2.0 ** (-12)
U_MAX = 32767
P_LIM = 16383.0
BYTES_PER_WEIGHT = 4
try:
    import triton
    import triton.language as tl
    from quantkit_r3.e8_triton import _bf16r, _d8
except ImportError:
    triton = None

def _env(k, d):
    return os.environ.get(k, d)

def kind() -> str:
    k = _env('SEP_R3_LATENT_MODE', 'ste').strip().lower()
    if k not in ('ste', 'adaround'):
        raise ValueError(f'SEP_R3_LATENT_MODE={k!r}: ste or adaround')
    return k
_DISABLED: list = []

def mode() -> str:
    m = _env('SEP_R3_LATENT', 'off').strip().lower()
    return {'0': 'off', '': 'off', 'none': 'off', '1': 'mlp'}.get(m, m)

def _layer_of(name: str) -> int:
    parts = name.split('.')
    for k, p in enumerate(parts[:-1]):
        if p in ('layers', 'h', 'blocks') and parts[k + 1].isdigit():
            return int(parts[k + 1])
    return -1
if triton is not None:

    @triton.jit
    def _lat_kernel(P2, U, RA, CB, OUT, n, uscale, lim, tau, WEIGHT: tl.constexpr, SOFT: tl.constexpr, BLOCK: tl.constexpr):
        s = tl.program_id(0)
        k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        km = k < n
        rows = s * 8 + tl.arange(0, 8)
        msk = (rows[:, None] >= 0) & km[None, :]
        idx = rows[:, None].to(tl.int64) * n + k[None, :]
        p = tl.load(P2 + idx, mask=msk, other=0).to(tl.float32)
        u = tl.load(U + idx, mask=msk, other=0).to(tl.float32)
        x = tl.minimum(tl.maximum(p * 0.5 + u * uscale, -lim), lim)
        a = _d8(x, False)
        b = _d8(x - 0.5, False) + 0.5
        da = tl.sum((x - a) * (x - a), axis=0)
        db = tl.sum((x - b) * (x - b), axis=0)
        P = tl.where((db < da)[None, :], b, a)
        if WEIGHT:
            ra = tl.load(RA + rows)
            cb = tl.load(CB + k, mask=km, other=0.0)
            if SOFT:
                P = P + tau * (x - P)
            w = P * ra[:, None] * cb[None, :]
            tl.store(OUT + idx, _bf16r(w).to(tl.bfloat16), mask=msk)
        else:
            tl.store(OUT + idx, (P * 2.0).to(tl.int16), mask=msk)

def _kernel_ok(p2) -> bool:
    if triton is None or _env('SEP_LAT_KERNEL', '1') != '1':
        return False
    if _env('TRITON_INTERPRET', '0') == '1':
        return True
    return p2.is_cuda

def codes_ref(p2: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    from quantkit_r3.e8 import nearest
    o = p2.shape[0]
    out = torch.empty_like(p2, dtype=torch.int16)
    for r in range(0, o, 4096):
        x = (p2[r:r + 4096].float() * 0.5 + u[r:r + 4096].float() * U_SCALE).clamp_(-P_LIM, P_LIM)
        out[r:r + 4096] = (nearest(x) * 2.0).to(torch.int16)
    return out

def codes(p2: torch.Tensor, u: torch.Tensor, block: int=128) -> torch.Tensor:
    o, n = p2.shape
    if not _kernel_ok(p2) or o % 8:
        return codes_ref(p2, u)
    out = torch.empty_like(p2, dtype=torch.int16)
    _lat_kernel[o // 8, triton.cdiv(n, block)](p2.contiguous(), u.contiguous(), p2, p2, out, n, U_SCALE, P_LIM, 0.0, WEIGHT=False, SOFT=False, BLOCK=block)
    return out

def weight(p2: torch.Tensor, u: torch.Tensor, ra: torch.Tensor, cb: torch.Tensor, out: torch.Tensor | None=None, block: int=128, tau: float=0.0) -> torch.Tensor:
    o, n = p2.shape
    if not _kernel_ok(p2) or o % 8:
        from quantkit_r3 import sep_wbuild
        c = codes_ref(p2, u)
        if tau > 0:
            P = c.float() * 0.5
            x = (p2.float() * 0.5 + u.float() * U_SCALE).clamp_(-P_LIM, P_LIM)
            w = (P + tau * (x - P)) * ra[:, None] * cb[None, :]
            w = w.to(torch.bfloat16)
        else:
            w = sep_wbuild.build_ref(c, ra, cb)
        if out is not None:
            out.copy_(w)
            return out
        return w
    if out is None:
        out = torch.empty((o, n), device=p2.device, dtype=torch.bfloat16)
    _lat_kernel[o // 8, triton.cdiv(n, block)](p2.contiguous(), u.contiguous(), ra.float().contiguous(), cb.float().contiguous(), out, n, U_SCALE, P_LIM, float(tau), WEIGHT=True, SOFT=tau > 0, BLOCK=block)
    return out

def wanted_names(ql: dict, m: str | None=None) -> list:
    from quantkit_r3 import sep
    m = mode() if m is None else m
    if m == 'off' or _DISABLED:
        return []
    ok = [n for n, q in ql.items() if n not in sep.ROW_KEEP and n not in sep.POST_ROT and (n not in sep.SCALAR) and (q.out_features % 8 == 0)]
    rank = {'down_proj': 0, 'up_proj': 1, 'gate_proj': 2, 'gate_up_proj': 1, 'fc2': 0, 'fc1': 1, 'o_proj': 3, 'v_proj': 4, 'q_proj': 5, 'k_proj': 6, 'qkv_proj': 5, 'dense': 3}
    mlp = [n for n in ok if '.mlp.' in n]
    att = [n for n in ok if '.mlp.' not in n]
    key = lambda n: rank.get(n.rsplit('.', 2)[-2], 9)
    if m in ('late', 'early'):
        sgn = -1 if m == 'late' else 1
        return sorted(mlp, key=lambda n: (sgn * _layer_of(n), key(n)))
    out = sorted(mlp, key=key)
    if m == 'all':
        out += sorted(att, key=key)
    elif m != 'mlp':
        raise ValueError(f'SEP_R3_LATENT={m!r}: off, mlp, all, late or early')
    return out

def budget_bytes(ql: dict, dev) -> float:
    cap_gb = _env('SEP_R3_LAT_MAX_GB', '')
    cap_b = float(cap_gb) * 2 ** 30 if cap_gb else math.inf
    if _env('SEP_R3_LAT_MEM_GB', ''):
        return min(cap_b, float(_env('SEP_R3_LAT_MEM_GB', '0')) * 2 ** 30)
    dev = torch.device(dev)
    if dev.type != 'cuda':
        return cap_b
    free, _ = torch.cuda.mem_get_info(dev)
    free += torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
    weights = sum((2 * q.out_features * q.in_features for q in ql.values()))
    return min(cap_b, max(0.0, free - weights - float(_env('SEP_R3_LAT_RESERVE_GB', '14')) * 2 ** 30))

@torch.no_grad()
def enable(q, u0: torch.Tensor | None=None) -> None:
    o, i = (q.out_features, q.in_features)
    dev = q.p2.device
    q.lat_on = True
    q.register_buffer('u', torch.zeros(o, i, dtype=torch.int16, device=dev) if u0 is None else u0.to(dev, torch.int16).contiguous())
    q.register_buffer('mom', torch.zeros(o, i, dtype=torch.bfloat16, device=dev))
    q._wbuf = None
    q.lat_tau = 1.0 if kind() == 'adaround' else 0.0
    q._p8c = False

def enable_names(ql: dict, names) -> None:
    for n in names:
        enable(ql[n])

@torch.no_grad()
def init_u(q, w_teacher: torch.Tensor, margin: float) -> torch.Tensor:
    from quantkit_r3.e8 import nearest
    ra, cb = (t.detach() for t in q.steps())
    out = torch.zeros(q.out_features, q.in_features, dtype=torch.int16, device=q.p2.device)
    for r in range(0, q.out_features, 4096):
        P = q.p2[r:r + 4096].float() * 0.5
        W = w_teacher[r:r + 4096].to(P.device).float()
        d = (W / (ra[r:r + 4096, None] * cb[None, :]) - P).clamp_(-margin, margin)
        o_ = P.shape[0]
        d3 = d.view(o_ // 8, 8, -1)
        nrm = d3.norm(dim=1, keepdim=True)
        d3.mul_(torch.where(nrm > 0.6, 0.6 / nrm.clamp_min(1e-12), torch.ones_like(nrm)))
        uu = (d / U_SCALE).round_().clamp_(-U_MAX, U_MAX)
        x = P + uu * U_SCALE
        moved = (nearest(x) != P).view(o_ // 8, 8, -1).any(1, keepdim=True)
        uu.view(o_ // 8, 8, -1).masked_fill_(moved, 0.0)
        out[r:r + 4096] = uu.to(torch.int16)
    return out

def attach(ql: dict, teacher_params: dict | None, log=print, m: str | None=None) -> list:
    m = mode() if m is None else m
    names = wanted_names(ql, m)
    if not names:
        return []
    dev = next(iter(ql.values())).p2.device
    room = budget_bytes(ql, dev)
    chosen, used = ([], 0)
    for n in names:
        need = BYTES_PER_WEIGHT * ql[n].out_features * ql[n].in_features
        if used + need > room:
            continue
        chosen.append(n)
        used += need
    margin = float(_env('SEP_R3_LAT_MARGIN', '0'))
    for n in chosen:
        u0 = init_u(ql[n], teacher_params[n], margin) if margin > 0 and teacher_params is not None and (n in teacher_params) else None
        enable(ql[n], u0)
    tot = sum((ql[n].out_features * ql[n].in_features for n in names))
    got = sum((ql[n].out_features * ql[n].in_features for n in chosen))
    log(f"sep R3 latent codes ({m}): {len(chosen)} of {len(names)} candidate matrices, {got / 1000000.0:.1f} M of {tot / 1000000.0:.1f} M weights, +{used / 2 ** 30:.2f} GiB (budget {(room / 2 ** 30 if math.isfinite(room) else float('inf')):.1f} GiB); lr {lr():g} step, beta {beta():g}, every {_env('SEP_R3_LAT_EVERY', 'auto')}, rate lam {lam():g}, cap {cap():g}, start margin {margin:g}" + (f'; layers {_layer_span(chosen)}' if m in ('late', 'early') else '') + ('; majority vote across ranks' if vote() else ''))
    return chosen

def _layer_span(names) -> str:
    ls = sorted({_layer_of(n) for n in names})
    return f'{ls[0]}-{ls[-1]} ({len(ls)})' if ls else 'none'

def active(ql) -> bool:
    return any((getattr(q, 'lat_on', False) for q in ql.values()))

@torch.no_grad()
def drop(ql: dict, why: str, log=print) -> int:
    n = 0
    moved = tot = 0
    for q in ql.values():
        if not getattr(q, 'lat_on', False):
            continue
        c = codes(q.p2, q.u)
        moved += int((c != q.p2).sum())
        tot += c.numel()
        q.p2 = c
        q.lat_on = False
        for k in ('u', 'mom'):
            if k in q._buffers:
                del q._buffers[k]
            if k in q.__dict__:
                del q.__dict__[k]
        q._wbuf = None
        q.cached = None
        q._p8c = None
        n += 1
    if not _DISABLED:
        _DISABLED.append(why)
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f'sep R3 latent codes DROPPED ({why}): {n} matrices keep their trained codes ({moved / max(tot, 1):.2%} moved) as fixed codes; step-only R3 for the time left, no latents after this')
    return n

def vote() -> bool:
    return _env('SEP_R3_LAT_VOTE', '0') == '1'

def _test_oom(rank: int, update: int) -> None:
    t = _env('SEP_R3_LAT_TEST_OOM', '')
    if not t:
        return
    r_, u_ = t.split('@')
    if int(r_) == rank and update == int(u_):
        raise torch.OutOfMemoryError(f'test: simulated CUDA out of memory on rank {rank} at latent update {update}')

@torch.no_grad()
def vote_of(mom: torch.Tensor, chunk: int=1 << 26) -> torch.Tensor:
    import torch.distributed as dist
    nccl = dist.get_backend() == 'nccl'
    s = torch.empty(mom.shape, dtype=torch.int8, device=mom.device)
    fm, flat = (mom.view(-1), s.view(-1))
    for a in range(0, flat.numel(), chunk):
        seg = flat[a:a + chunk]
        seg.copy_(torch.sign(fm[a:a + chunk]))
        if nccl:
            dist.all_reduce(seg)
        else:
            buf = seg.to(torch.int32)
            dist.all_reduce(buf)
            seg.copy_(buf.to(torch.int8))
    return s

def _update_dir(u, d8, p2, lr_u, lam_, cap_u):
    d = torch.sign(d8.float())
    d = d + lam_ * torch.sign(p2.float() * 0.5 + u.float() * U_SCALE)
    un = torch.minimum(torch.maximum(torch.round(u.float() - lr_u * d), -cap_u), cap_u)
    u.copy_(un.to(torch.int16))

def lr() -> float:
    return float(_env('SEP_R3_LAT_LR', '1e-3'))

def beta() -> float:
    return float(_env('SEP_R3_LAT_BETA', '0.9'))

def lam() -> float:
    return float(_env('SEP_R3_RATE_LAM', '0'))

def cap() -> float:
    c = float(_env('SEP_R3_LAT_CAP', '1.0' if kind() == 'adaround' else '0'))
    return c if c > 0 else U_MAX * U_SCALE

def _update(u, mom, p2, lr_u, lam_, cap_u, beta_):
    d = torch.sign(mom.float())
    d = d + lam_ * torch.sign(p2.float() * 0.5 + u.float() * U_SCALE)
    un = torch.minimum(torch.maximum(torch.round(u.float() - lr_u * d), -cap_u), cap_u)
    u.copy_(un.to(torch.int16))
    mom.mul_(beta_)

def _update_reg(u, mom, p2, c2, lr_u, lam_, cap_u, beta_, rho):
    x = p2.float() * 0.5 + u.float() * U_SCALE
    d = torch.sign(mom.float()) + lam_ * torch.sign(x) + rho * torch.sign(x - c2.float() * 0.5)
    un = torch.minimum(torch.maximum(torch.round(u.float() - lr_u * d), -cap_u), cap_u)
    u.copy_(un.to(torch.int16))
    mom.mul_(beta_)
_compiled: dict = {}

def _update_fn(dev, fn=_update):
    if dev.type != 'cuda' or _env('SEP_LAT_COMPILE', '1') != '1':
        return fn
    if fn not in _compiled:
        _compiled[fn] = torch.compile(fn, dynamic=False)
    return _compiled[fn]

@torch.no_grad()
def allreduce_avg_(ts, chunk: int=1 << 26) -> None:
    import torch.distributed as dist
    nccl = dist.get_backend() == 'nccl'
    for t in ts:
        flat = t.view(-1)
        for a in range(0, flat.numel(), chunk):
            seg = flat[a:a + chunk]
            if nccl:
                dist.all_reduce(seg)
                seg.mul_(0.5)
            else:
                buf = seg.float()
                dist.all_reduce(buf)
                seg.copy_(buf.mul_(0.5).to(seg.dtype))

class LatentOpt:

    def __init__(self, qs, paired: bool, log=print):
        self.q = qs
        ev = _env('SEP_R3_LAT_EVERY', 'auto')
        self.every = max(1, int(ev)) if ev not in ('', 'auto') else 4 if paired else 1
        self.n = 0
        self.updates = 0
        self.lr, self.beta, self.lam, self.cap = (lr(), beta(), lam(), cap())
        self.fn = _update_fn(qs[0].p2.device)
        self.kind = kind()
        self.hard_at = float(_env('SEP_R3_ADA_HARD_AT', '0.5'))
        self.reg = float(_env('SEP_R3_ADA_REG', '0'))
        self.fn_reg = _update_fn(qs[0].p2.device, _update_reg) if self.kind == 'adaround' else None
        self.pressure = _env('SEP_R3_PRESSURE', '0') == '1'
        self.vote = vote() and paired
        self.fn_dir = _update_fn(qs[0].p2.device, _update_dir) if self.vote else None
        log(f"sep R3 latent optimiser: Signum on {len(qs)} matrices, update every {self.every} step(s){(' (two ranks)' if paired else '')}" + (' (majority vote, int8)' if self.vote else '') + (f'; adaround: soft forward annealed to hard at {self.hard_at:.0%} of the window, pull {self.reg:g}' if self.kind == 'adaround' else ''))

    def _rate(self, dev, mult, frac, two):
        lam_t = torch.tensor(self.lam, dtype=torch.float32, device=dev)
        if self.pressure:
            # The Signum kernel multiplies lam by the current learning rate.
            # Preserve code units per step across accumulation and LR decay.
            import torch.distributed as dist
            rate = getattr(self.q[0], 'r3_pull', 0.0) if 0.25 <= frac < 0.85 else 0.0
            extra = torch.tensor(rate * self.every / max(self.lr * mult, 1e-12),
                                 dtype=torch.float32, device=dev)
            if two:
                dist.broadcast(extra, src=0)
            lam_t.add_(extra)
        return lam_t

    @torch.no_grad()
    def step(self, mult: float, pair=None, frac: float=0.0) -> bool:
        self.n += 1
        tau = max(0.0, 1.0 - frac / self.hard_at) if self.kind == 'adaround' and self.hard_at > 0 else 0.0
        for q in self.q:
            q.lat_tau = tau
        if self.n % self.every:
            return False
        import torch.distributed as dist
        two = pair is not None and (not pair.aborted) and dist.is_available() and dist.is_initialized()
        _test_oom(dist.get_rank() if two else 0, self.updates + 1)
        if two and self.vote:
            if hasattr(pair, 'exchanges'):
                pair.exchanges += 1
                pair.bytes += sum((q.mom.numel() for q in self.q))
            dev = self.q[0].p2.device
            lr_t = torch.tensor(self.lr * mult / U_SCALE, dtype=torch.float32, device=dev)
            lam_t = self._rate(dev, mult, frac, two)
            cap_t = torch.tensor(float(min(U_MAX, round(self.cap / U_SCALE))), dtype=torch.float32, device=dev)
            for q in self.q:
                v = vote_of(q.mom)
                self.fn_dir(q.u, v, q.p2, lr_t, lam_t, cap_t)
                q.mom.mul_(self.beta)
                del v
            self.updates += 1
            return True
        if two:
            allreduce_avg_([q.mom for q in self.q])
            if hasattr(pair, 'exchanges'):
                pair.exchanges += 1
                pair.bytes += sum((q.mom.numel() * q.mom.element_size() for q in self.q))
        lr_u = self.lr * mult / U_SCALE
        cap_u = min(U_MAX, round(self.cap / U_SCALE))
        dev = self.q[0].p2.device
        lr_t = torch.tensor(lr_u, dtype=torch.float32, device=dev)
        lam_t = self._rate(dev, mult, frac, two)
        cap_t = torch.tensor(float(cap_u), dtype=torch.float32, device=dev)
        rho = self.reg * (1.0 - tau) if self.kind == 'adaround' else 0.0
        for q in self.q:
            if rho > 0:
                self.fn_reg(q.u, q.mom, q.p2, codes(q.p2, q.u), lr_t, lam_t, cap_t, self.beta, torch.tensor(rho, dtype=torch.float32, device=dev))
            else:
                self.fn(q.u, q.mom, q.p2, lr_t, lam_t, cap_t, self.beta)
        self.updates += 1
        return True

@torch.no_grad()
def stats(ql: dict) -> dict:
    moved = tot = 0
    su = 0.0
    for q in ql.values():
        if not getattr(q, 'lat_on', False):
            continue
        c = q.cur_p2()
        moved += int((c != q.p2).sum())
        tot += c.numel()
        su += float(q.u.float().abs().sum()) * U_SCALE
    return dict(moved=moved / max(tot, 1), mean_abs_u=su / max(tot, 1), n=tot)

@torch.no_grad()
def checksum(ql: dict) -> float:
    acc = 0.0
    for k, q in enumerate(ql.values(), 1):
        if getattr(q, 'lat_on', False):
            acc += k * float(q.u.sum(dtype=torch.float64))
    return acc

def mlp_attn_params(hidden: int, inter: int, layers: int, heads: int, kv_heads: int, head_dim: int | None=None) -> tuple:
    hd = head_dim or hidden // heads
    att = layers * (2 * hidden * heads * hd + 2 * hidden * kv_heads * hd)
    mlp = layers * 3 * hidden * inter
    return (mlp, att)

def memory_estimate(mlp: int, att: int) -> dict:
    return dict(mlp=BYTES_PER_WEIGHT * mlp, all=BYTES_PER_WEIGHT * (mlp + att))

def time_estimate(mlp: int, att: int, mode_: str) -> float:
    share = (mlp if mode_ == 'mlp' else mlp + att) / max(mlp + att, 1)
    return 0.5 * share * 0.85
REFERENCE = {'7B': dict(hidden=4096, inter=11008, layers=32, heads=32, kv_heads=32), '8B': dict(hidden=4096, inter=14336, layers=32, heads=32, kv_heads=8)}

def estimate_lines(config=None) -> list:
    rows = list(REFERENCE.items())
    if config is not None:
        try:
            rows.append(('this model', dict(hidden=config.hidden_size, inter=config.intermediate_size, layers=config.num_hidden_layers, heads=config.num_attention_heads, kv_heads=getattr(config, 'num_key_value_heads', None) or config.num_attention_heads, head_dim=getattr(config, 'head_dim', None))))
        except AttributeError:
            pass
    out = []
    for name, c in rows:
        mlp, att = mlp_attn_params(c['hidden'], c['inter'], c['layers'], c['heads'], c['kv_heads'], c.get('head_dim'))
        mem = memory_estimate(mlp, att)
        out.append(f"sep R3 latent estimate {name}: mlp {mlp / 1000000000.0:.3g} B weights +{mem['mlp'] / 2 ** 30:.1f} GiB per GPU, step time +{100 * time_estimate(mlp, att, 'mlp'):.0f}%; all {(mlp + att) / 1000000000.0:.3g} B +{mem['all'] / 2 ** 30:.1f} GiB, +{100 * time_estimate(mlp, att, 'all'):.0f}%")
    return out
