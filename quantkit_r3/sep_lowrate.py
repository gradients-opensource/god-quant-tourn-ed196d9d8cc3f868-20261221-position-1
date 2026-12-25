import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
import torch

def _env(k, d):
    return os.environ.get(k, d)

def enabled() -> bool:
    return _env('SEP_LOWRATE_SCALAR', 'off').strip().lower() in ('on', '1', 'true', 'yes')

def eligible(pl) -> list:
    from quantkit_r3 import sep
    plain = _env('SEP_LOWRATE_PLAIN', '1') == '1'
    out = []
    for n in pl.a:
        if n in sep.ROW_KEEP or n in sep.POST_ROT or n in sep.PLAIN_FILL or (n in sep.PLAIN_MASK):
            continue
        if pl.owner.get(n) is None and (not plain):
            continue
        if pl.a[n].numel() % 8:
            continue
        out.append(n)
    return out

def sample_rows(rows: int, k: int) -> torch.Tensor:
    ns = rows // 8
    m = max(1, min(ns, k // 8))
    st = torch.linspace(0, ns - 1, m).round().long().unique()
    return (st[:, None] * 8 + torch.arange(8)[None, :]).reshape(-1)

@torch.no_grad()
def proxy(W: torch.Tensor, deq: torch.Tensor, a: torch.Tensor, b: torch.Tensor, U: torch.Tensor | None) -> float:
    dW = W.float() - deq.float()
    if U is None:
        return float((dW / a[:, None] / b[None, :]).pow(2).sum())
    X = torch.linalg.solve_triangular(U.float(), dW, upper=True, left=False)
    return float((X / a[:, None]).pow(2).sum())

def _bytes_e8(P2: torch.Tensor) -> int:
    from quantkit_r3.ffq import FFWriter
    return sum((len(v) for v in FFWriter._code_e8(P2.to(torch.int16).cpu().numpy()).values()))

def _bytes_sc(P2: torch.Tensor) -> int:
    from quantkit_r3 import sep
    from quantkit_r3.ffq import FFWriter
    return sum((len(v) for v in FFWriter._code(sep.sc_levels(P2)).values()))

class _Mat:

    def __init__(self, n, tp, pl, alpha, rows_k):
        from quantkit_r3 import sep
        self.n, self.pl, self.alpha = (n, pl, alpha)
        own = pl.owner.get(n)
        self.U = pl.groups[own].U if own is not None else None
        dev = self.U.device if self.U is not None else tp[n].device
        W = tp[n]
        self.idx = sample_rows(W.shape[0], rows_k).to(W.device)
        self.W = W[self.idx].float().to(dev)
        self.a = pl.a[n].float().to(dev)[self.idx.to(dev)]
        self.b = pl.b[n].float().to(dev)
        self.numel = self.W.numel()
        self.frac = W.shape[0] / self.W.shape[0]
        self.sep = sep

    def steps(self, c):
        sep = self.sep
        prev = sep.SCALAR.pop(self.n, None)
        try:
            if c is not None:
                sep.SCALAR[self.n] = dict(c=c, k=1.0)
            return sep.row_steps(self.pl, self.n, self.alpha).to(self.W.device)[self.idx.to(self.W.device)]
        finally:
            sep.SCALAR.pop(self.n, None)
            if prev is not None:
                sep.SCALAR[self.n] = prev

    def round(self, c, loss: bool=True):
        sep = self.sep
        from quantkit_r3.e8 import nearest
        from quantkit_r3.sep_triton import fb_e8
        A = self.steps(c)
        if self.U is not None:
            if c is None:
                P2 = fb_e8(self.W[None], self.U[None], A[None], self.b[None])[0]
            else:
                sc = torch.ones(1, self.W.shape[0], device=self.W.device)
                lam = sep.lowrate_lam()
                P2 = fb_e8(self.W[None], self.U[None], A[None], self.b[None], sc=sc)
                if lam > 0:
                    P2 = fb_e8(self.W[None], self.U[None], A[None], self.b[None], sc=sc, rt=sep.sc_tables(P2, sc), lam=lam)
                P2 = P2[0]
        else:
            X = self.W / (A[:, None] * self.b[None, :])
            P2 = 2.0 * nearest(X) if c is None else sep._scalar_plain(X)
        if not loss:
            return (P2, None)
        deq = (P2 * 0.5 * A[:, None] * self.b[None, :]).to(torch.bfloat16)
        return (P2, proxy(self.W, deq, self.a, self.b, self.U))

def _interp(pts, lnD0):
    for (c1, d1, b1), (c2, d2, b2) in zip(pts, pts[1:]):
        if (d1 - lnD0) * (d2 - lnD0) <= 0 and d1 != d2:
            t = (lnD0 - d1) / (d2 - d1)
            return (c1 + t * (c2 - c1), b1 + t * (b2 - b1), (b2 - b1) / (d2 - d1))
    return None

@torch.no_grad()
def choose(tp: dict, pl, alpha: float, log=print, ratio: float=0.7, deadline: float | None=None) -> dict:
    from quantkit_r3 import sep
    t0 = time.time()
    max_s = float(_env('SEP_LOWRATE_MAX_S', '300'))
    t_end = min(t0 + max_s, deadline) if deadline is not None else t0 + max_s
    max_bpp = float(_env('SEP_LOWRATE_MAX_BPP', '2.4'))
    margin = float(_env('SEP_LOWRATE_MARGIN', '0.01'))
    rows_k = int(_env('SEP_LOWRATE_ROWS', '2048'))
    force = _env('SEP_LOWRATE_FORCE', '')
    force_re = re.compile(force) if force else None
    for n in list(sep.SCALAR):
        sep.SCALAR.pop(n)
    names = eligible(pl)
    pool = ThreadPoolExecutor(max(1, min(8, len(os.sched_getaffinity(0)))))
    cands = []
    for n in names:
        if time.time() > t_end:
            break
        m = _Mat(n, tp, pl, alpha, rows_k)
        P2, _ = m.round(None, loss=False)
        est = ratio * sep.code_bits(P2) / m.numel
        if est <= max_bpp or (force_re and force_re.search(n)):
            cands.append((est, n))
        del m, P2
    cands.sort(key=lambda x: x[0])
    rows, saved, n_meas, timed_out = ([], 0.0, 0, False)
    for est, n in cands:
        if time.time() > t_end:
            timed_out = True
            break
        n_meas += 1
        m = _Mat(n, tp, pl, alpha, rows_k)
        P2e, De = m.round(None)
        fe = pool.submit(_bytes_e8, P2e)
        lnDe = math.log(max(De, 1e-30))
        got = {}

        def at(c):
            P2, D = m.round(c)
            got[c] = (P2, D, pool.submit(_bytes_sc, P2))
        for c in (0.7, 0.85, 1.0, 1.2):
            at(c)
        for _ in range(4):
            ds = [got[c][1] for c in sorted(got)]
            if min(ds) <= De <= max(ds):
                break
            lo, hi = (min(got), max(got))
            at(lo / 1.3 if min(ds) > De else hi * 1.3)
        pts = sorted(((math.log(c), math.log(max(v[1], 1e-30)), math.log(max(1, v[2].result()))) for c, v in got.items()))
        Be = fe.result()
        hit = _interp(pts, lnDe)
        if hit is None and force_re and force_re.search(n):
            hit = (0.0, 0.0, 0.0)
        if hit is None:
            rows.append((n, est, Be * 8 / m.numel, float('nan'), float('nan'), 'no bracket'))
            continue
        c_star = math.exp(hit[0])
        P2s, Ds = m.round(c_star)
        Bs = _bytes_sc(P2s)
        b_eq = Bs * math.exp(hit[2] * (lnDe - math.log(max(Ds, 1e-30))))
        gain = 1.0 - b_eq / max(Be, 1)
        forced = bool(force_re and force_re.search(n))
        take = forced or gain >= margin
        if take:
            ke = Be * 8 / max(sep.code_bits(P2e), 1e-09)
            ks = Bs * 8 / max(sep.scalar_bits(P2s), 1e-09)
            sep.SCALAR[n] = dict(c=c_star, k=ks / ke, gain=gain, bpp_e8=Be * 8 / m.numel)
            saved += (Be - b_eq) * m.frac
        rows.append((n, est, Be * 8 / m.numel, b_eq * 8 / m.numel, c_star, ('forced' if forced else 'scalar') if take else 'e8'))
        del got, m
    pool.shutdown()
    n_sc = len(sep.SCALAR)
    params = sum((int(pl.a[n].numel() * pl.b[n].numel()) for n in sep.SCALAR))
    summary = dict(eligible=len(names), candidates=len(cands), measured=n_meas, scalar=n_sc, params=params, saved_bytes=saved, seconds=time.time() - t0, timed_out=timed_out, rows=rows)
    log(f"sep lowrate: {len(names)} matrices, {len(cands)} with an E8 estimate <= {max_bpp:g} b/p, {n_meas} measured, {n_sc} switched to the scalar grid ({params / 1000000.0:.1f} M weights), estimated saving {saved / 1000000.0:.2f} MB at equal proxy loss{(' (time budget hit)' if timed_out else '')} ({summary['seconds']:.0f} s)")
    for n, est, be, bs, c, what in rows[:24]:
        log(f'  sep lowrate {n}: E8 {be:.3f} b/p (est {est:.3f}), scalar {bs:.3f} b/p at equal proxy (c {c:.3f}) -> {what}')
    return summary

def switch(tp: dict, pl, best: dict, measure, T, log=print, ratio: float=0.7, deadline: float | None=None) -> dict:
    from quantkit_r3 import sep
    try:
        s = choose(tp, pl, best['alpha'], log=log, ratio=ratio, deadline=deadline)
    except Exception as e:
        sep.SCALAR.clear()
        log(f'sep lowrate failed ({type(e).__name__}: {e}); E8 everywhere')
        return best
    if not s['scalar']:
        return best
    m = measure(best['alpha'])
    sc_new = sep.score(m['bytes'], m['r'], m['sigma'], T)
    sc_old = sep.score(best['bytes'], best['r'], best['sigma'], T)
    keep = sc_new <= sc_old or bool(_env('SEP_LOWRATE_FORCE', ''))
    log(f"sep lowrate R2 point at {best['alpha']:.5g}: r {best['r']:.4f} -> {m['r']:.4f}, about {best['bytes'] / 1000000.0:.1f} -> {m['bytes'] / 1000000.0:.1f} MB, expected S {(math.exp(sc_old) / 1000000.0 if math.isfinite(sc_old) else float('inf')):.1f} -> {(math.exp(sc_new) / 1000000.0 if math.isfinite(sc_new) else float('inf')):.1f} MB -> {('scalar kept' if keep else 'worse: E8 everywhere')}")
    if not keep:
        sep.SCALAR.clear()
        measure(best['alpha'])
        return best
    return dict(best, r=m['r'], sigma=m['sigma'], bytes=m['bytes'], score=sc_new, lowrate=s['scalar'])
