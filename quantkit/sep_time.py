import math
import os

def _env(name, default):
    return os.environ.get(name, default)

def plateau_on() -> bool:
    return _env('SEP_PLATEAU', '0') == '1'

def reserve_mode() -> str:
    return _env('SEP_R4_RESERVE', 'fixed')

def flat(evs: list, n: int | None=None, spread_max: float | None=None, drop_max: float | None=None) -> dict:
    n = int(_env('SEP_PLATEAU_N', '3')) if n is None else n
    spread_max = float(_env('SEP_PLATEAU_SPREAD', '0.0005')) if spread_max is None else spread_max
    drop_max = float(_env('SEP_PLATEAU_DROP', '0.0005')) if drop_max is None else drop_max
    if n < 2 or len(evs) < n:
        return dict(ok=False, mean=float('nan'), spread=float('nan'), drop=float('nan'), n=len(evs))
    w = [float(x) for x in evs[-n:]]
    m = sum(w) / n
    sd = math.sqrt(sum(((x - m) ** 2 for x in w)) / (n - 1))
    xs = list(range(n))
    mx = sum(xs) / n
    sl = sum(((x - mx) * (y - m) for x, y in zip(xs, w))) / sum(((x - mx) ** 2 for x in xs))
    drop = -sl * (n - 1)
    return dict(ok=sd < spread_max and drop < drop_max, mean=m, spread=sd, drop=drop, n=n)

def room_trigger(evs: list, target_r: float, gap: float, n: int | None=None, room_min: float | None=None) -> dict:
    if _env('SEP_PLATEAU_TRIGGER', 'flat') != 'room':
        return dict(ok=False, mean=float('nan'), spread=float('nan'), drop=float('nan'), n=len(evs), room=float('nan'))
    n = int(_env('SEP_LAND_ROOM_N', '2')) if n is None else n
    room_min = float(_env('SEP_LAND_ROOM_MIN', '0.003')) if room_min is None else room_min
    n = max(2, n)
    if len(evs) < n:
        return dict(ok=False, mean=float('nan'), spread=float('nan'), drop=float('nan'), n=len(evs), room=float('nan'))
    w = [float(x) for x in evs[-n:]]
    m = sum(w) / n
    sd = math.sqrt(sum(((x - m) ** 2 for x in w)) / (n - 1))
    room = target_r - (m + sd + gap)
    return dict(ok=room >= room_min, mean=m, spread=sd, drop=w[0] - w[-1], n=n, room=room)

def slope_r(r: float, p: float) -> float:
    return max(1e-06, p * max(r - 1.0, 1e-06))

def choose_mult(r_now: float, target_r: float, gap: float, kappa: float, p: float, mmin: float | None=None, mmax: float | None=None, fixed: str | None=None) -> float:
    fixed = _env('SEP_PLATEAU_MULT', '') if fixed is None else fixed
    if fixed:
        return float(fixed)
    mmin = float(_env('SEP_PLATEAU_MULT_MIN', '1.02')) if mmin is None else mmin
    mmax = float(_env('SEP_PLATEAU_MULT_MAX', '1.15')) if mmax is None else mmax
    room = target_r - (r_now + gap)
    if room <= 0:
        return mmin
    x = room / (max(kappa, 0.001) * slope_r(r_now, p))
    if not math.isfinite(x) or x >= math.log(max(mmax, mmin)):
        return max(mmin, mmax)
    return min(mmax, max(mmin, math.exp(x)))

def predict(r_now: float, bytes_now: float, m: float, kappa: float, p: float, bytes_exp: float) -> tuple:
    return (r_now + kappa * slope_r(r_now, p) * math.log(m), bytes_now * m ** bytes_exp)

def kappa_seen(r_before: float, r_after: float, m: float, p: float, lo: float=0.1, hi: float=3.0) -> float:
    if m <= 1.0:
        return lo
    k = (r_after - r_before) / (slope_r(r_before, p) * math.log(m))
    return min(hi, max(lo, k))

def need_seconds(t_setup: float, eval_every: float, t_eval: float, reads: int | None=None) -> float:
    reads = int(_env('SEP_PLATEAU_READS', '2')) if reads is None else reads
    return t_setup + reads * (eval_every + t_eval)

def reserve_measured(r4_fg: float, r4_bg: float, t_eval: float, guess: float, safety: float | None=None, min_s: float | None=None) -> float:
    safety = float(_env('SEP_R4_MEAS_SAFETY', '1.5')) if safety is None else safety
    min_s = float(_env('SEP_R4_MEAS_MIN_S', '90')) if min_s is None else min_s
    meas = max(r4_fg, r4_bg)
    need = max(min_s, safety * (meas if meas > 0 else guess))
    return need + 2 * 1.2 * t_eval

def inflight_extra(r4_fg: float, r4_bg: float, guess: float, running_s: float | None) -> float:
    if running_s is None:
        return 0.0
    est = max(r4_fg, r4_bg) or guess
    return max(0.0, 1.2 * est - running_s)
