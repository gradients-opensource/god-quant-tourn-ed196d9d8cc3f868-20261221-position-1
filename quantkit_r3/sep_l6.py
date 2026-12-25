import math
import os
import time
VOCAB_GROUPS = ('embed', 'head')

def _env(name, default):
    return os.environ.get(name, default)

def enabled() -> bool:
    return _env('SEP_L6_ROBUST', '0').strip().lower() in ('1', 'on', 'true', 'yes')

def _paired(rows_hi, rows_lo, st):
    dd = [a - b for a, b in zip(rows_hi, rows_lo)]
    n = len(dd)
    if n == 0:
        return (0.0, math.inf)
    mean = sum(dd) / n
    se = math.sqrt(sum(((d - mean) ** 2 for d in dd)) / max(1, n - 1) * n) / st
    return (sum(dd) / st, se)

def chord(hi: dict, lo: dict, st: float, z: float=2.0) -> dict:
    dr, se = _paired(hi['rows'], lo['rows'], st)
    dB = lo['bytes'] - hi['bytes']
    e = dr / dB if dB > 0 and dr > 0 else None
    return dict(dr=dr, se=se, dB=dB, e=e, sig=e is not None and dr > z * se, x=0.5 * (math.log(hi['f']) + math.log(lo['f'])))

def _median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])

def reference(costs: dict, out: float=10.0, how: str='median') -> tuple:
    good = {g: math.log(e) for g, e in costs.items() if e}
    if not good:
        return (None, {g: '-' for g in costs})
    m0 = _median(list(good.values()))
    lo_, hi_ = (m0 - math.log(out), m0 + math.log(out))
    tag = {g: '-' for g in costs}
    inl = []
    for g, le in good.items():
        tag[g] = 'high' if le > hi_ else 'low' if le < lo_ else 'in'
        if tag[g] == 'in':
            inl.append(le)
    lam = _median(inl) if how != 'trim' else sum(inl) / len(inl)
    return (math.exp(lam), tag)

def target_x(up: dict, dn: dict, ce: dict, lam: float, K0: float=2.75, kmin: float=1.0, kmax: float=8.0) -> tuple:
    ll = math.log(lam)
    if up['sig'] and dn['sig'] and (up['x'] > dn['x']):
        lu, ld = (math.log(up['e']), math.log(dn['e']))
        k_raw = (lu - ld) / (up['x'] - dn['x'])
        if ld <= ll <= lu and k_raw > 0:
            return (dn['x'] + (ll - ld) / k_raw, k_raw, 'between')
        K = min(kmax, max(kmin, k_raw)) if k_raw > 0 else K0
        if ll > lu:
            return (up['x'] + (ll - lu) / K, K, 'coarser')
        return (dn['x'] + (ll - ld) / K, K, 'finer')
    if ce['sig']:
        return (ce['x'] + (ll - math.log(ce['e'])) / K0, K0, 'central')
    return (0.0, float('nan'), 'flat')

def plan_factors(base: dict, probes: list, lam_out: float=10.0, ref_how: str='median', K0: float=2.75, lo: float=0.6, hi: float=1.6, vlo: float=0.3, vhi: float=1.6, z: float=2.0) -> tuple:
    st = sum(base['rows']) / base['r']
    b0 = dict(rows=base['rows'], bytes=base['bytes'], f=1.0)
    tab = []
    for p in probes:
        up, dn = (chord(p['up'], b0, st, z), chord(b0, p['dn'], st, z))
        ce = chord(p['up'], p['dn'], st, z)
        tab.append(dict(group=p['group'], members=p['members'], up=up, dn=dn, ce=ce, f_dn=p['dn']['f'], f_up=p['up']['f']))
    lam, cls = reference({t['group']: t['ce']['e'] if t['ce']['sig'] else None for t in tab}, lam_out, ref_how)
    for t in tab:
        t['cls'] = cls[t['group']]
        lo_g, hi_g = (vlo, vhi) if t['group'] in VOCAB_GROUPS else (lo, hi)
        if lam is None:
            x, K, how = (0.0, float('nan'), 'flat')
        else:
            x, K, how = target_x(t['up'], t['dn'], t['ce'], lam, K0)
            if x < 0 and (not t['dn']['sig']):
                x = max(x, math.log(t['f_dn']))
        t['walk'] = bool(lam is not None and t['cls'] == 'high' and t['dn']['sig'] and (t['dn']['e'] > lam))
        if t['walk']:
            x = max(x, 2.0 * math.log(t['f_dn']))
        t.update(x=x, K=K, how=how, factor=min(hi_g, max(lo_g, math.exp(x))), lo=lo_g, hi=hi_g)
    return (lam, tab)

def walk_choice(xs: list, chords: list, lam: float) -> tuple:
    ll = math.log(lam)
    cx = [0.5 * (xs[i] + xs[i + 1]) for i in range(len(chords))]
    for i in range(1, len(chords)):
        e2, s2 = chords[i]
        if not s2 or e2 is None:
            return (xs[i], 'flat')
        if e2 <= lam:
            l1, l2 = (math.log(chords[i - 1][0]), math.log(e2))
            if l1 > l2:
                return (cx[i - 1] + (ll - l1) * (cx[i] - cx[i - 1]) / (l2 - l1), 'crossed')
            return (xs[i], 'crossed')
    return (xs[len(chords)], 'open')

def _fmt_e(e):
    return f'{e:.2e}' if e else '-'

def run(lev, pl, pts, best, measure, last_v, gm, research, t_end, t_ev, max_evals, T, secs, log=print):
    t0 = time.time()
    n_ev = [0]

    def M(alpha):
        n_ev[0] += 1
        return measure(alpha)
    iters = max(1, int(_env('SEP_L6_ROBUST_ITERS', '1')))
    f_up = float(lev.get('l6_f', 1.3))
    f_dn = float(_env('SEP_L6_ROBUST_FDN', str(1.0 / f_up)))
    out = float(_env('SEP_L6_ROBUST_OUT', '10'))
    ref_how = _env('SEP_L6_ROBUST_REF', 'median').strip().lower()
    lo, hi = (float(lev.get('l6_lo', 0.6)), float(_env('SEP_L6_ROBUST_HI', '1.6')))
    vlo, vhi = (float(_env('SEP_L6_ROBUST_VLO', '0.3')), float(_env('SEP_L6_ROBUST_VHI', '1.6')))
    walk_per, walk_max = (int(_env('SEP_L6_ROBUST_WALK', '3')), int(_env('SEP_L6_ROBUST_WALK_MAX', '4')))
    min_move = float(_env('SEP_L6_ROBUST_MIN', '0.02'))
    tol = float(_env('SEP_L6_ROBUST_TOL', '0.01'))
    need = (iters * (1 + 2 * len(gm)) + walk_max + max_evals) * t_ev
    if time.time() + need > t_end:
        log(f"sep L6 robust skipped: needs ~{need:.0f} s, {t_end - time.time():.0f} s in the levers' budget")
        return (pts, best)
    a_keep = {n: v.clone() for n, v in pl.a.items()}
    pts_keep, best_keep = (pts, best)
    alpha = best['alpha']
    try:
        fac_tot = {}
        walk_used = 0
        for it in range(iters):
            m0 = M(alpha)
            base = dict(rows=list(last_v[0]), bytes=m0['bytes'], r=m0['r'])
            st = sum(base['rows']) / base['r']
            probes = []
            for g_, ns in sorted(gm.items()):
                prev = {n: pl.a[n] for n in ns}
                rd = {}
                for tag, f in (('dn', f_dn), ('up', f_up)):
                    for n in ns:
                        pl.a[n] = prev[n] * f
                    mg = M(alpha)
                    rd[tag] = dict(rows=list(last_v[0]), bytes=mg['bytes'], f=f)
                pl.a.update(prev)
                probes.append(dict(group=g_, members=ns, **rd))
            lam, tab = plan_factors(base, probes, out, ref_how, lo=lo, hi=hi, vlo=vlo, vhi=vhi)
            by_g = {p['group']: p for p in probes}
            for t in tab:
                if not t['walk'] or walk_used >= walk_max:
                    continue
                ns, prev_pt, f = (t['members'], by_g[t['group']]['dn'], f_dn)
                prev = {n: pl.a[n] for n in ns}
                xs, chords, seen = ([0.0, math.log(f_dn)], [(t['dn']['e'], t['dn']['sig'])], [])
                for _ in range(walk_per):
                    f_next = max(t['lo'], f * f_dn)
                    if f_next > f * 0.999 or walk_used >= walk_max or time.time() + (1 + max_evals) * t_ev > t_end:
                        break
                    for n in ns:
                        pl.a[n] = prev[n] * f_next
                    mg = M(alpha)
                    pl.a.update(prev)
                    walk_used += 1
                    pt = dict(rows=list(last_v[0]), bytes=mg['bytes'], f=f_next)
                    c = chord(prev_pt, pt, st)
                    xs.append(math.log(f_next))
                    chords.append((c['e'], c['sig']))
                    seen.append(f"x{f_next:.3f}: dr {c['dr']:+.4f} (SE {c['se']:.4f}) / {c['dB'] / 1000000.0:.2f} MB e {_fmt_e(c['e'])}")
                    prev_pt, f = (pt, f_next)
                    if not c['sig'] or c['e'] <= lam:
                        break
                x, how = walk_choice(xs, chords, lam)
                t.update(x=x, how=f'walk {how}', factor=min(t['hi'], max(t['lo'], math.exp(x))), walk_log=seen)
            for t in tab:
                if abs(math.log(t['factor'])) < math.log1p(min_move):
                    t['factor'] = 1.0
                for n in t['members']:
                    pl.a[n] = pl.a[n] * t['factor']
                    fac_tot[n] = fac_tot.get(n, 1.0) * t['factor']
            log(f'sep L6 robust pass {it + 1} (x{f_dn:.2f} / x{f_up:.2f} at {alpha:.4e}; lambda {_fmt_e(lam)} by {ref_how} of the inliers within x{out:g}): ' + '; '.join((f"{t['group']} dn dr {t['dn']['dr']:+.4f} (SE {t['dn']['se']:.4f}) / {t['dn']['dB'] / 1000000.0:.2f} MB, up dr {t['up']['dr']:+.4f} (SE {t['up']['se']:.4f}) / {t['up']['dB'] / 1000000.0:.2f} MB, e {_fmt_e(t['ce']['e'])} [{t['cls']}]" + (f" K {t['K']:.1f}" if math.isfinite(t.get('K', math.nan)) else '') + f" {t['how']}" + (' (' + ', '.join(t['walk_log']) + ')' if t.get('walk_log') else '') + f" -> x{t['factor']:.3f}" for t in tab)) + f' ({n_ev[0]} evals, {time.time() - t0:.0f} s)')
            if all((t['factor'] == 1.0 for t in tab)):
                break
        if all((f_ == 1.0 for f_ in fac_tot.values())):
            pl.a.update({n: v.clone() for n, v in a_keep.items()})
            log(f'sep L6 robust: no group moved; the steps and the search points kept ({n_ev[0]} evals, {time.time() - t0:.0f} s)')
            secs['L6'] = time.time() - t0
            return (pts, best)
        n_pre = n_ev[0]
        pts, best = research('L6')
        verdict = ''
        if best['score'] > best_keep['score'] + math.log1p(tol):
            verdict = f"; worse than the pre-L6 {math.exp(best_keep['score']) / 1000000.0:.1f} MB by > {100 * tol:.1f} % -> put back"
        log(f"sep L6 robust R2: {len(pts)} evals; best alpha {best['alpha']:.5g}: r {best['r']:.4f}, {best['bytes'] / 1000000.0:.1f} MB, expected S {math.exp(best['score']) / 1000000.0:.1f} MB (stage {n_pre + len(pts)} evals, {time.time() - t0:.0f} s){verdict}")
        if verdict:
            pl.a.update({n: v.clone() for n, v in a_keep.items()})
            secs['L6'] = time.time() - t0
            return (pts_keep, best_keep)
    except Exception as e:
        pl.a.update({n: v.clone() for n, v in a_keep.items()})
        log(f'sep L6 robust failed ({type(e).__name__}: {e}); the earlier steps kept ({time.time() - t0:.0f} s)')
        secs['L6'] = time.time() - t0
        return (pts_keep, best_keep)
    secs['L6'] = time.time() - t0
    move = max((abs(math.log(f_)) for f_ in fac_tot.values()))
    if _env('SEP_L6_REGAMMA', '0').strip().lower() in ('1', 'on', 'true', 'yes'):
        if move < math.log(float(_env('SEP_L6_REGAMMA_MOVE', '1.3'))):
            log(f"sep L6 regamma: largest factor x{math.exp(move):.3f} under x{float(_env('SEP_L6_REGAMMA_MOVE', '1.3')):g}: skipped")
        else:
            pts, best = regamma(pl, pts, best, measure, research, t_end, t_ev, max_evals, T, secs, log)
    return (pts, best)

def regamma(pl, pts, best, measure, research, t_end, t_ev, max_evals, T, secs, log=print):
    from quantkit_r3.sep_freeform import _fit_bytes_at
    t0 = time.time()
    rel = sorted({float(x) for x in _env('SEP_L6_REGAMMA_REL', '0.8,1.25').split(',') if x.strip()} | {1.0})
    need = (5 * len(rel) + max_evals) * t_ev
    if time.time() + need > t_end:
        log(f"sep L6 regamma skipped: needs ~{need:.0f} s, {t_end - time.time():.0f} s in the levers' budget")
        return (pts, best)
    a_cur = {n: v.clone() for n, v in pl.a.items()}

    def set_rel(g):
        for n, v in a_cur.items():
            la = v.float().clamp_min(1e-30).log()
            pl.a[n] = (g * la + (1.0 - g) * la.mean()).exp().to(v.dtype) if g != 1.0 else v.clone()
    try:
        r_aim = best.get('aim', T.knee)
        res = []
        for g in rel:
            set_rel(g)
            ps_ = [measure(best['alpha'] * f_) for f_ in (0.8, 0.9, 1.0, 1.1, 1.2)]
            res.append((_fit_bytes_at(ps_, r_aim), g))
        mb, g_best = min(res, key=lambda t: (t[0], abs(math.log(t[1]))))
        mb1 = next((m_ for m_, g in res if g == 1.0))
        if not mb < mb1 * (1.0 - float(_env('SEP_L6_REGAMMA_MIN_GAIN', '0.002'))):
            mb, g_best = (mb1, 1.0)
        log('sep L6 regamma (relative row-step exponent): ' + ', '.join((f'{g:.2f}: {m_ / 1000000.0:.1f} MB at r {r_aim:.4f}' for m_, g in sorted(res, key=lambda x: x[1]))) + f' -> {g_best:.2f} ({5 * len(rel)} evals, {time.time() - t0:.0f} s)')
        if not math.isfinite(mb) or g_best == 1.0:
            set_rel(1.0)
        else:
            set_rel(g_best)
            pts_n, best_n = research('L6 regamma')
            if best_n['score'] <= best['score']:
                log(f"sep L6 regamma {g_best:.2f} R2: {len(pts_n)} evals; best alpha {best_n['alpha']:.5g}: r {best_n['r']:.4f}, {best_n['bytes'] / 1000000.0:.1f} MB, expected S {math.exp(best_n['score']) / 1000000.0:.1f} MB ({time.time() - t0:.0f} s)")
                pts, best = (pts_n, best_n)
            else:
                set_rel(1.0)
                log(f"sep L6 regamma {g_best:.2f}: R2 best expected S {math.exp(best_n['score']) / 1000000.0:.1f} MB, not better than {math.exp(best['score']) / 1000000.0:.1f} MB -> put back ({time.time() - t0:.0f} s)")
    except Exception as e:
        pl.a.update({n: v.clone() for n, v in a_cur.items()})
        log(f'sep L6 regamma failed ({type(e).__name__}: {e}); the L6 steps kept')
    secs['L6 regamma'] = time.time() - t0
    return (pts, best)
