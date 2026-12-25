import json
import os
import re
import time
import torch
EVERY = int(os.environ.get('SN56_CODESTAT_EVERY', '0') or 0)

def _field(bits: int) -> int:
    return 2 if bits <= 2 else 4 if bits <= 4 else 8

def _pack(c: torch.Tensor, f: int) -> torch.Tensor:
    if f == 8:
        return c.clone()
    per = 8 // f
    pad = -c.numel() % per
    if pad:
        c = torch.cat([c, c.new_zeros(pad)])
    c = c.view(-1, per)
    out = c[:, 0].clone()
    for j in range(1, per):
        out |= c[:, j] << f * j
    return out

def _unpack(p: torch.Tensor, f: int, n: int) -> torch.Tensor:
    if f == 8:
        return p
    per = 8 // f
    sh = torch.arange(0, 8, f, device=p.device, dtype=torch.uint8)
    return (p.unsqueeze(1) >> sh & (1 << f) - 1).view(-1)[:n]

@torch.no_grad()
def codes(q) -> torch.Tensor:
    if hasattr(q, 'levels') and getattr(q, 'lattice', None) is None:
        return (q.levels().view(-1).to(torch.int16) - q.lo).to(torch.uint8)
    o, i = q.weight.shape
    sb = q.scale.to(torch.bfloat16).float()
    x = q.weight.float().view(o, sb.shape[1], -1) / sb.unsqueeze(-1) + q.zero.unsqueeze(-1)
    return (x.round().clamp(q.lo, q.hi) - q.lo).to(torch.uint8).view(-1)

def _kind(name: str) -> str:
    return name.removesuffix('.weight').rsplit('.', 1)[-1]

def _layer(name: str) -> int:
    m = re.search('\\.(\\d+)\\.', name)
    return int(m.group(1)) if m else -1

class Tracker:

    def __init__(self, named_q, log=print):
        t0 = time.time()
        self.q = [(n, q) for n, q in named_q]
        self.log = log
        self.n = [q.weight.numel() for _, q in self.q]
        self.f = [_field(q.bits) for _, q in self.q]
        self.start = [_pack(codes(q), f) for (_, q), f in zip(self.q, self.f)]
        self.prev = [s.clone() for s in self.start]
        self.ever = [torch.zeros((n + 7) // 8, dtype=torch.uint8, device=q.weight.device) for n, (_, q) in zip(self.n, self.q)]
        self.total = sum(self.n)
        self.last_step = 0
        nbytes = sum((t.numel() for t in self.start + self.prev + self.ever))
        log(f'qat code stats: tracking {len(self.q)} layers, {self.total / 1000000.0:.1f} M codes, every {EVERY} steps ({nbytes / 2 ** 30:.2f} GB on the device, {time.time() - t0:.2f} s)')

    @torch.no_grad()
    def record(self, step: int, frac: float, lr: float, tag: str='') -> None:
        t0 = time.time()
        win = now = ever = 0
        kinds: dict = {}
        layers: dict = {}
        sums = []
        for k, ((name, q), n, f) in enumerate(zip(self.q, self.n, self.f)):
            c = codes(q)
            d_now = c != _unpack(self.start[k], f, n)
            d_win = c != _unpack(self.prev[k], f, n)
            self.ever[k] |= _pack(d_now.to(torch.uint8), 1)
            e = _unpack(self.ever[k], 1, n)
            sums.append(torch.stack([d_win.sum(), d_now.sum(), e.sum(dtype=torch.int64)]))
            self.prev[k] = _pack(c, f)
        vals = torch.stack(sums).cpu().tolist()
        for (name, _), n, (w_, n_, e_) in zip(self.q, self.n, vals):
            win, now, ever = (win + w_, now + n_, ever + e_)
            a = kinds.setdefault(_kind(name), [0, 0, 0, 0])
            b = layers.setdefault(_layer(name), [0, 0, 0, 0])
            for t in (a, b):
                t[0] += w_
                t[1] += n_
                t[2] += e_
                t[3] += n
        T = max(self.total, 1)
        pct = lambda x, m=T: round(100.0 * x / max(m, 1), 4)
        span = step - self.last_step
        self.last_step = step
        el = time.time() - t0
        self.log(f"qat code stats{(' ' + tag if tag else '')} step {step} {frac:5.1%}: changed in the last {span} steps {pct(win):.3f}%, differ from start {pct(now):.3f}%, ever changed {pct(ever):.3f}%, back at start {pct(ever - now):.3f}% (lr {lr:.3g}; {el:.2f} s)")
        rec = {'step': step, 'frac': round(frac, 4), 'tag': tag, 'span': span, 'lr': lr, 'win': pct(win), 'now': pct(now), 'ever': pct(ever), 'back': pct(ever - now), 'sec': round(el, 3), 'by_type': {k: [pct(v[0], v[3]), pct(v[1], v[3]), pct(v[2], v[3])] for k, v in sorted(kinds.items())}, 'by_layer': {str(k): [pct(v[0], v[3]), pct(v[1], v[3]), pct(v[2], v[3])] for k, v in sorted(layers.items())}}
        self.log('qat codestat ' + json.dumps(rec, separators=(',', ':')))

def tracker(qlinears: dict, inplace: bool, log=print):
    if EVERY <= 0:
        return None
    named = [(n, q) for n, q in qlinears.items() if getattr(q, 'trains_latent', False) and hasattr(q, 'zero') and (hasattr(q, 'levels') and getattr(q, 'lattice', None) is None or (not hasattr(q, 'levels') and getattr(q, 'col', None) is None))]
    if not named:
        log(f'qat code stats: off (no trained QLinear/InplaceLinear layers among {len(qlinears)})')
        return None
    est = sum((q.weight.numel() if hasattr(q, 'weight') and q.weight is not None else 0 for _, q in named))
    bits = max((int(getattr(q, 'bits', 2) or 2) for _, q in named))
    gb = est * (2 * _field(bits) + 1) / 8 / 2 ** 30
    cap = float(os.environ.get('SN56_CODESTAT_MAX_GB', '3'))
    if est and gb > cap:
        log(f'qat code stats: off (device state {gb:.2f} GB > SN56_CODESTAT_MAX_GB {cap:g})')
        return None
    try:
        return Tracker(named, log)
    except Exception as e:
        log(f'qat code stats: off ({type(e).__name__}: {e})')
        return None
