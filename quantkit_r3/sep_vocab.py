import math
import os
import time
EMB_MARK = 'embed_tokens'
HEAD = 'lm_head.weight'

def _env(name, default):
    return os.environ.get(name, default)

def enabled() -> bool:
    return _env('SEP_VOCAB_AUTO', '0').strip().lower() in ('1', 'on', 'true', 'yes')

def _mults(name, default) -> list:
    v = _env(name, default).strip()
    out = sorted({float(x) for x in v.split(',') if x.strip()}) if v else []
    if out and 1.0 not in out:
        out = sorted(out + [1.0])
    return out

def local_slope(pts, r_aim: float, cap: float, n_near: int=8) -> float:
    lo = 1.0 + max(1e-05, (r_aim - 1.0) / 20)
    q = [(math.log(p['r'] - 1.0), math.log(p['bytes'])) for p in pts if math.isfinite(p.get('r', math.nan)) and lo < p['r'] < cap and (p.get('bytes', 0) > 0)]
    if len(q) < 3:
        return math.nan
    x0 = math.log(max(r_aim - 1.0, 0.0001))
    q = sorted(q, key=lambda t: abs(t[0] - x0))[:n_near]
    mx, my = (sum((x for x, _ in q)) / len(q), sum((y for _, y in q)) / len(q))
    sxx = sum(((x - mx) ** 2 for x, _ in q))
    if sxx <= 1e-12:
        return math.nan
    s = sum(((x - mx) * (y - my) for x, y in q)) / sxx
    return s if s < 0 else math.nan

def bytes_at(nbytes: float, r: float, r_aim: float, s: float) -> float:
    if not (math.isfinite(r) and r > 1.0 and math.isfinite(s)):
        return math.inf
    return nbytes * ((r_aim - 1.0) / (r - 1.0)) ** s

def pick(table: list, min_gain: float=0.01, fit: str='parabola') -> tuple:
    fin = [(m, b) for m, b in table if math.isfinite(b) and b > 0]
    base = next((b for m, b in fin if m == 1.0), None)
    if base is None or len(fin) < 2:
        return (1.0, base if base is not None else math.inf, 'no base')
    m_best, b_best = min((t for t in fin if min_gain >= 0 or t[0] != 1.0), key=lambda t: t[1])
    how = 'best reading'
    fin = sorted(fin)
    i = fin.index((m_best, b_best))
    if fit == 'parabola' and 0 < i < len(fin) - 1:
        near = fin[i - 1:i + 2]
        xs, ys = ([math.log(m) for m, _ in near], [math.log(b) for _, b in near])
        c = _quad_fit(xs, ys)
        if c is not None and c[2] > 1e-09:
            xv = -c[1] / (2 * c[2])
            if min(xs) <= xv <= max(xs):
                yv = c[0] + c[1] * xv + c[2] * xv * xv
                m_best, b_best, how = (math.exp(xv), math.exp(yv), 'parabola vertex')
    if b_best > base * (1.0 - min_gain):
        return (1.0, base, f'{how}: saving {100 * (1 - b_best / base):+.2f} % < {100 * min_gain:.1f} %')
    return (m_best, b_best, how)

def _quad_fit(xs, ys):
    S = [[sum((x ** (i + j) for x in xs)) for j in range(3)] for i in range(3)]
    v = [sum((y * x ** i for x, y in zip(xs, ys))) for i in range(3)]
    M = [row[:] + [vv] for row, vv in zip(S, v)]
    for k in range(3):
        piv = max(range(k, 3), key=lambda i: abs(M[i][k]))
        if abs(M[piv][k]) < 1e-12:
            return None
        M[k], M[piv] = (M[piv], M[k])
        for i in range(3):
            if i != k:
                f = M[i][k] / M[k][k]
                M[i] = [a - f * b for a, b in zip(M[i], M[k])]
    return [M[i][3] / M[i][i] for i in range(3)]

def _top(W, b):
    import torch
    b = b.to(W.device).float()
    return torch.cat([(W[i:i + 8192].float().abs() / b[None, :]).amax(1) for i in range(0, W.shape[0], 8192)])

def run(pl, pts, best, measure, T, remaining, r4_need, eval_times, secs, tp, log=print, research=None):
    if not enabled():
        return (pts, best)
    if not math.isfinite(best.get('score', math.inf)):
        log('sep vocab: skipped (no R2 point passes the cap)')
        return (pts, best)
    emb = next((n for n in pl.a if EMB_MARK in n), None)
    head = HEAD if HEAD in pl.a else None
    em = _mults('SEP_VOCAB_EMB_MULTS', '0.35,0.5,0.7,1.0') if emb else []
    hm = _mults('SEP_VOCAB_HEAD_MULTS', '0.7,1.0,1.3') if head else []
    if len(em) < 2 and len(hm) < 2:
        log('sep vocab: skipped (no coded embedding / untied head, or no candidates)')
        return (pts, best)
    n_ev = int(_env('SEP_VOCAB_EVALS', '6'))
    min_gain = float(_env('SEP_VOCAB_MIN_GAIN', '0.01'))
    fit = _env('SEP_VOCAB_FIT', 'parabola').strip().lower()
    ts = sorted(eval_times[1:] or eval_times)
    t_ev = ts[len(ts) // 2] if ts else 10.0
    n_meas = max(0, len(em) - 1) + max(0, len(hm) - 1) + 1
    need = (n_meas + n_ev) * t_ev
    budget = float(_env('SEP_VOCAB_SHARE', '0.1')) * max(0.0, remaining() - r4_need[0])
    if need > budget:
        log(f'sep vocab: skipped, needs ~{need:.0f} s ({n_meas} + {n_ev} evals x {t_ev:.1f} s), {budget:.0f} s in its budget')
        return (pts, best)
    t0 = time.time()
    t_end = t0 + budget
    r_aim = best.get('aim', T.knee)
    s = local_slope(pts, r_aim, T.cap)
    if not math.isfinite(s):
        s = float(_env('SEP_VOCAB_SLOPE', '-0.13'))
        log(f'sep vocab: no usable local R2 slope; the fallback {s:g} (SEP_VOCAB_SLOPE)')
    alpha = best['alpha']
    a_keep = {n: pl.a[n].clone() for n in (emb, head) if n}
    c_keep = {n: pl.cap[n].clone() for n in (emb, head) if n and n in pl.cap}
    ref = dict(r=best['r'], bytes=best['bytes'], sigma=best['sigma'], alpha=alpha)
    readings = {}

    def set_mult(n, m):
        pl.a[n] = a_keep[n] * m
        if n in c_keep:
            cap = c_keep[n]
            if m > 1.0:
                top = _top(tp[n], pl.b[n]).to(cap.device) / 1.4
                cap = cap.maximum(cap * m).minimum(top.maximum(cap))
            pl.cap[n] = cap.clone()

    def sweep(n, cands, base_pt, tag):
        tab = []
        for m in cands:
            if m == 1.0:
                p = base_pt
            else:
                set_mult(n, cur_mult[n] * m)
                p = measure(alpha)
                set_mult(n, cur_mult[n])
            readings[tag, m] = p
            tab.append((m, bytes_at(p['bytes'], p['r'], r_aim, s), p))
        m_star, b_star, how = pick([(m, b) for m, b, _ in tab], min_gain, fit)
        base_b = next((b for m, b, _ in tab if m == 1.0))
        log(f'sep vocab {tag} (alpha {alpha:.4e}, aim {r_aim:.4f}, slope {s:.3f}): ' + '; '.join((f"x{m:.2f}: r {p['r']:.4f}, {p['bytes'] / 1000000.0:.1f} MB, B@aim {b / 1000000.0:.1f} MB ({100 * (b / base_b - 1):+.2f} %)" for m, b, p in tab)) + f' -> x{m_star:.3f} ({how}; predicted {100 * (b_star / base_b - 1):+.2f} %)')
        return (m_star, min(((b, m) for m, b, _ in tab)))
    cur_mult = {n: 1.0 for n in (emb, head) if n}
    cur_pt = ref
    try:
        for n, cands, tag in ((emb, em, 'embedding' if head else 'embedding (tied: embedding = head)'), (head, hm, 'head')):
            if len(cands) < 2:
                continue
            if n == head and time.time() + (len(cands) - 1 + n_ev) * t_ev > t_end:
                log('sep vocab head: skipped (time)')
                continue
            m_, (b_read, m_read) = sweep(n, cands, cur_pt, tag)
            set_mult(n, m_)
            if m_ != 1.0 and (tag, m_) not in readings:
                p_v = measure(alpha)
                b_v = bytes_at(p_v['bytes'], p_v['r'], r_aim, s)
                if b_v > b_read:
                    log(f"sep vocab {tag}: vertex x{m_:.3f} measured B@aim {b_v / 1000000.0:.1f} MB > the best reading's {b_read / 1000000.0:.1f} MB -> x{m_read:.3f}")
                    m_ = m_read
                    set_mult(n, m_)
                    p_v = readings[tag, m_]
                cur_pt = p_v
            elif m_ != 1.0:
                cur_pt = readings[tag, m_]
            cur_mult[n] = m_
    except Exception as e:
        for n in a_keep:
            pl.a[n] = a_keep[n]
        pl.cap.update(c_keep)
        log(f'sep vocab failed ({type(e).__name__}: {e}); the R2 steps kept')
        secs['vocab'] = time.time() - t0
        return (pts, best)
    moved = {n: m for n, m in cur_mult.items() if m != 1.0}
    if not moved:
        log(f'sep vocab: embedding x1.000, head x1.000 (kept the R2 steps; {time.time() - t0:.0f} s)')
        secs['vocab'] = time.time() - t0
        return (pts, best)
    from quantkit_r3 import sep
    p_cur = cur_pt
    try:
        p_ = sep.trend_p([q for q in pts if math.isfinite(q['r'])], r_aim)
        a0 = alpha * math.exp((math.log(max(r_aim - 1, 0.0001)) - math.log(max(p_cur['r'] - 1, 0.0001))) / max(p_, 0.5))
        a0 = min(alpha * 2.0, max(alpha / 2.0, a0))
    except Exception:
        a0 = alpha
    try:
        new = research(a0, n_ev, t_end)
        ok = [q for q in new if math.isfinite(q['score'])]
        if not ok:
            raise RuntimeError(f'{len(new)} points, none under the cap')
        nb = min(new, key=lambda q: q['score'])
    except Exception as e:
        nb, new = (None, None)
        log(f'sep vocab re-search failed ({type(e).__name__}: {e})')
    desc = ', '.join((f"{('embedding' if n == emb else 'head')} x{m:.3f}" for n, m in moved.items()))
    tol = float(_env('SEP_VOCAB_TOL', '0.01'))
    if nb is None or not nb['score'] < best['score'] + math.log1p(tol):
        for n in a_keep:
            pl.a[n] = a_keep[n]
        pl.cap.update(c_keep)
        if nb is not None:
            log(f"sep vocab: {desc} re-searched: best expected S {math.exp(nb['score']) / 1000000.0:.1f} MB, not within {100 * tol:.1f} % of R2's {math.exp(best['score']) / 1000000.0:.1f} MB -> put back ({time.time() - t0:.0f} s)")
        secs['vocab'] = time.time() - t0
        return (pts, best)
    log(f"sep vocab chosen: {desc}; R2 re-search {len(new)} evals from alpha {a0:.4e}: best alpha {nb['alpha']:.5g}: r {nb['r']:.4f}, {nb['bytes'] / 1000000.0:.1f} MB, expected S {math.exp(nb['score']) / 1000000.0:.1f} MB (R2 had {math.exp(best['score']) / 1000000.0:.1f} MB; {time.time() - t0:.0f} s)")
    secs['vocab'] = time.time() - t0
    return (new, nb)
