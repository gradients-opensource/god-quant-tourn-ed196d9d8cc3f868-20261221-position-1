import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from quantkit_r3 import sep
PROBE_ROWS = int(os.environ.get('SEP_TCQ_PROBE_ROWS', '256'))
_POOL: list = []

def sample_rows(rows: int, seg: int, k: int=PROBE_ROWS) -> tuple:
    k = min(rows - rows % 8 or rows, max(8, k - k % 8))
    a = 0
    if seg and seg > 0 and (seg % 8 == 0):
        a = min(rows // 2 // seg * seg, max(0, (rows - k) // seg * seg))
    return (a, min(rows, a + k))

def probe_submit(p2, is_tcq: bool, seg: int):
    from quantkit_r3.rc import classes, encode8x, encode_tcq
    if not _POOL:
        _POOL.append(ThreadPoolExecutor(int(os.environ.get('SEP_TCQ_PROBE_THREADS', '8'))))
    a, b = sample_rows(p2.shape[0], seg)
    d = p2[a:b].to(dtype=__import__('torch').int16).cpu().numpy()

    def run():
        r, c = classes(d)
        return 8 * len(encode_tcq(d, r, c, seg) if is_tcq else encode8x(d, r, c))
    return _POOL[0].submit(run)

def _env(k, d):
    return os.environ.get(k, d)

def arm(drift_on: bool, log=print) -> bool:
    sep.TCQ_CODES.clear()
    sep.TCQ_EST.clear()
    sep.TCQ_MULT[0] = 1.0
    sep.TCQ_NEXT.clear()
    if _env('SEP_TCQ', 'off') != 'final':
        return False
    if drift_on:
        log('sep TCQ: off (SEP_DRIFT re-rounds the R3 codes)')
        return False
    from quantkit_r3 import sep_latent
    if sep_latent.mode() != 'off':
        log('sep TCQ: off (SEP_R3_LATENT trains the codes on the E8 grid)')
        return False
    sep.TCQ_NEXT.update(log=log)
    return True

def final_codes(model, teacher_params, pl, alpha: float, block: int, cfg: dict):
    from quantkit_r3 import tcq as _tcq
    log = cfg.get('log', print)
    t_q = time.time()
    seg = int(_env('SEP_TCQ_SEG', str(_tcq.SEG)))
    lam = float(_env('SEP_TCQ_LAMBDA', '0'))
    try:
        px, pb8 = ({}, {'_seg': seg})
        b_e8, _ = sep.round_all(model, teacher_params, pl, alpha, block=block, proxy=px, probe=pb8)
        d_e8 = sum(px.values())
        mult = float(_env('SEP_TCQ_MULT', '0') or 0)
        d_t1 = float('nan')
        lo, hi = (float(_env('SEP_TCQ_MULT_LO', '0.9')), float(_env('SEP_TCQ_MULT_HI', '1.4')))
        n_match = int(_env('SEP_TCQ_MATCH', '1') or 0)
        if mult > 0:
            mult, n_match = (min(max(mult, lo), hi), 0)
        else:
            mult = 1.0
            if n_match > 0:
                pt = {}
                sep.round_all(model, teacher_params, pl, alpha, block=block, tcq=dict(alpha=alpha, seg=seg, lam=lam), proxy=pt)
                d_t1 = sum(pt.values())
                if d_t1 > 0 and d_e8 > 0:
                    mult = min(max(math.sqrt(d_e8 / d_t1), lo), hi)
        steps = []
        for it in range(max(1, n_match)):
            pt, pbt = ({}, {'_seg': seg})
            kept = None
            bits, kept = sep.round_all(model, teacher_params, pl, alpha, block=block, keep=True, tcq=dict(alpha=alpha * mult, seg=seg, lam=lam), proxy=pt, probe=pbt)
            d_t = sum(pt.values())
            steps.append((mult, d_t))
            if it + 1 >= n_match or not (d_t > 0 and d_e8 > 0 and (d_t1 > 0)) or abs(d_t / d_e8 - 1.0) < 0.01:
                break
            m0, d0 = steps[-2] if len(steps) > 1 else (1.0, d_t1)
            kap = math.log(d_t / d0) / math.log(mult / m0) if abs(math.log(mult / m0)) > 1e-06 and d0 > 0 else 2.0
            kap = min(max(kap, 0.8), 2.5)
            new = min(max(mult * (d_e8 / d_t) ** (1.0 / kap), lo), hi)
            if abs(new / mult - 1.0) < 0.002:
                break
            mult = new
            for f_ in pbt.values():
                if hasattr(f_, '__len__'):
                    f_[1].cancel()
            del kept
        sep.TCQ_MULT[0] = mult
        est = {}
        for n in sep.TCQ_CODES:
            e8_est, f8 = pb8[n]
            _, ft = pbt[n]
            r8, rt = (f8.result(), ft.result())
            est[n] = e8_est * (rt / r8 if r8 > 0 else 1.0)
        bits = bits - sum((pbt[n][0] for n in est)) + sum(est.values())
        sep.TCQ_EST.clear()
        sep.TCQ_EST.update(est)
        g8 = sum((pb8[n][0] for n in est))
        d_t = sum(pt.values())
        log(f"sep TCQ: {len(sep.TCQ_CODES)} matrices trellis-coded (segments {seg or 'whole columns'}, lambda {lam:g}) at {mult:.4f} x alpha" + (f' ({len(steps)} matching roundings: ' + ', '.join((f'{m_:.4f}x {d_ / max(d_e8, 1e-30):.3f}' for m_, d_ in steps)) + ')' if len(steps) > 1 else '') + f'; loss proxy E8 {d_e8:.4g}' + (f', TCQ at 1x {d_t1:.4g}' if math.isfinite(d_t1) else '') + f', TCQ {d_t:.4g} ({d_t / max(d_e8, 1e-30):.3f}x); size estimate {b_e8 / 8000000.0:.2f} -> {bits / 8000000.0:.2f} MB (trellis-coded matrices x{sum(est.values()) / max(g8, 1e-09):.4f} on real coder bytes of {PROBE_ROWS}-row samples) ({time.time() - t_q:.0f} s)')
        return (bits, kept)
    except Exception as e:
        log(f'sep TCQ failed ({type(e).__name__}: {e}); E8 codes')
        sep.TCQ_CODES.clear()
        sep.TCQ_EST.clear()
        sep.TCQ_MULT[0] = 1.0
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return None
