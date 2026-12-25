"""The "sep" freeform path in the container (quantkit_c72.pipeline.run_freeform), the flow of dev/sep_run.py:

  stats  sensitivities and Grams of the bf16 model, one forward + backward pass over SEP_TOKENS (2^20) train tokens
  plan   row / column steps for alpha = 1; L5 (V_VOCAB=mean, gate V_VOCAB_GATE 0.0001; tied embedding): rows of tokens
         absent from the train data are not coded and decode to their mean row (kind e8mx)
  R2     training-free alpha search (E8 + error feedback, quantkit_c72.sep.search_flow) on the task's calibration rows;
         then the levers (run_levers): gamma search (SEP_GEXP_SEARCH, the row-step exponent from 5-point curves per
         exponent) and L6 (SEP_L6, SEP_L6_ITERS passes of class x depth slopes -> allocation), each followed by R2 again;
         the best point encoded, decoded and checked bit for bit, then published (the safety net)
  R3     the codes fixed at a coarser alpha (SEP_R3_ALPHA_MULT x the best, default 1.175, or SEP_R3_AUTO=1: from the
         search's curves and a recovery probe), step multipliers trained by distillation for the rest of the window; an
         evaluation every SEP_EVAL_EVERY s publishes the state when its expected size beats the published one
         (SEP_R3_PUBLISH=1). Ladder (SEP_LADDER=1, default; not with SEP_R3_AUTO): the untrained r at SEP_LADDER_MULTS x the
         best is measured before training; at each evaluation, once the current alpha's state is the published one, a task
         that recovers fast restarts R3 from scratch at the coarser candidate with the best predicted score
         (sep.ladder_choose), at most SEP_LADDER_MAX times; a slow task never passes and keeps the start multiple
  R4     every publish: our coder, decode with decoder/q4.py, bit-exact check, then the payload replaces the published
         one through `publish_payload` (manifest last: the keeper always has the best valid output)
  R5 is dropped (R3 gets the whole window). Step checkpoints every SEP_CKPT_EVERY optimiser steps (default 500) in the
  work directory (SN56_SEP_WORK, default /tmp/sn56-sep-<task id>).
  p49 opt-ins (default off): SEP_LAND_FINAL=1 spends the r left under the aim after R3 with a one-shot latent shrink
  (land_search); SEP_PRICE_REAL=1 prices each coded matrix at its kind's measured coder ratio (PRICE_TABLE) in the
  size search; SEP_R3_RATE=<code units/step> keeps a floor under the latent pull for all of R3.

Levers (lever_defaults): gamma search, L6 and L5 on by default up to SEP_BIG_PARAMS and off above; the stage-3
multiplier lr SEP_LR_MULT is 2 (x 1e-4) for every size (5 before: a t26a8 study, 2 and 1 converge alike).

Time: every stage counts against the container deadline (task.deadline, from container start) minus SEP_END_MARGIN
(default 120 s); R4 time is learned from the first publish and kept in reserve.

8B (cand1-8b; routed here only with SN56_SEP_MAX_PARAMS above its size): models over SEP_BIG_PARAMS (3e9) keep the
Grams and their factors on the second GPU when there is one (SEP_AUX_GPU=auto|1|0: rounding runs there too, the model
passes on GPU 0), load the student after the stats pass, size the stats batch from the free memory, code an untied
head (with error feedback, its own Gram) and an untied embedding (plain rounding, per-token-id sensitivities) instead of
storing them raw, and first check the continuous-quant slack (SEP_SLACK_LEGACY=big|all|0): when the bf16 teacher gets
more than SN56_SLACK_SHARE (0.5 %) of the label positions > 8 nats wrong (the Qwen3 empty think block: te54d), sep
returns False before publishing and the legacy end-to-end path runs (te54d 1,556.9 MB there vs the king's 3,841 MB).

Returns True when sep published at least one artefact (the caller then keeps it), False when it gave up before that
(the caller may run the legacy path); exceptions propagate to the caller, whatever is published stays."""

import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

# model types the sep flow was run on (Qwen2.5 1.5B, the 11-23 tasks) or whose head is a plain Linear (the stats pass
# reads model.lm_head without softcap / logit scaling): gemma2 and granite stay on the legacy path. gemma3_text joined 12-04
# (its released configs carry final_logit_softcapping None): tuned gemma-3-1b legacy 858.5 MB (the 6.87-bit fallback, three
# cycles never under the 1.08 cap) vs sep 337.3 MB r 1.0342. A config that DOES set a final softcap stays legacy (below).

# Per-family prior keep fraction (SEP_LAND_K0 default), p40/p42 at official-equivalent time, 12-06 (official MB):
# llama+drift 0.25 (pA/pC land at r 1.035-1.037: no room; r1130 k20 302.2 vs 305.5, k17 MISSED -> R2 fallback 405);
# gemma3_text 0.58 (g3ft 295.6 r1.034 vs 0.65 307.9, 0.50 288.2 r1.0425 over knee); olmo2 0.50 (rholmo 534.4 r1.026 vs
# 560.7); qwen2 0.72 (pE: 0.65 MISSED -> fallback 611.5, 0.80 586.0; t26a8: 0.65 492.4, 0.80 509.6, 0.50 MISSED 524.1);
# everything else (SmolLM, qwen3, mistral, phi3, smollm3) keeps 0.65. SEP_K0_TABLE="type:k,..." overrides entries.
# p44 (clock reclaim) re-check 12-06: olmo2 0.40 (rholmo 507.5 r1.025 vs 0.50 522.5, 0.30 513.8); qwen2 stays 0.72 as the
# minimax (t26a8 0.65 492.2/488.7 vs 0.72 501.0/499.0; pE 0.65 612.0, 0.72 594.1, 0.80 582.3: each extreme costs the other ~4-5%).
# p46 12-07 (realistic teachers, p45 code): smollm 0.55 (pF k55 533.3/534.7/527.0 vs 0.65 x6 mean 547.6); minicpm 0.50 even
# with drift (mc: 0.25 default MISSED -> R2 fallback 413.3; 0.50 363.2 r1.018; 0.65 395.0; king 467.7); qwen2 0.76 between
# t26a8 (0.72 x4 mean 498.7, 0.80 506.5/509.6) and pE (0.72 x4 mean 598.6, 0.80 582.5/582.3/586.0).
# p47 12-07: qwen2 back to 0.72: v46_t26a8 (0.76) 507.9 vs p45 0.72 x4 490.1-503.0 (the real 11-23 R1 task decides; pE 0.72 mean
# 598.6 still clears the king's 3% bar 616).
K0_TABLE = {"gemma3_text": 0.58, "olmo2": 0.40, "qwen2": 0.72, "smollm": 0.55, "minicpm": 0.50}



# p56c: measured small-model landing per model_type (see the landing block); env SEP_SMALL_LAND_FAM overrides.
SMALL_LAND_FAM_DEFAULT = "qwen2:p55,gemma3_text:p55,olmo2:p55"
# p56d: version B per-family landing shift on the small path (model_type:shift, "*" = default). Filled from M3 runs.
# Measured 12-13 (B = shift −0.003 vs A, true S): llama pC −4.2 pA −1.6 pR −0.6 pF −1.1 r1130 +3.2 %; qwen2 pE −1.6
# t26a8 −0.5 vtQR −0.1 %; qwen3 fG +1.1, gemma3 g3ft +20.3 (overshot the knee), olmo2 rholmo +1.1 % -> off; unmeasured off.
SMALL_SHIFT_FAM_DEFAULT = "llama:-0.003,qwen2:-0.003,*:0"
R3_FIXED_START_K = float(os.environ.get("SEP_R3_FIXED_START_K", "0.25"))  # p57: b <= 0.01 starts R3 at the fixed multiple


def initial_multiplier(cfg, big, scale):
    """Trial for small Llama at zero loss budget. Preserve SmolLM and all other starts."""
    from quantkit_c72 import sep

    override = _env("SEP_R3_ALPHA_MULT", "")
    if override or big or scale > sep.B0_SCALE or cfg.get("model_type") != "llama":
        return override
    vocab = int(cfg.get("vocab_size") or 0)
    return "1.7" if vocab and not 49152 <= vocab <= 49280 else ""


def b0_guard_off(cfg, big, scale, n_params):
    """c77 (12-21): LR guard off for a non-big llama-type model of >= 2 B params on the b=0 explicit-multiplier start.

    MiniCPM5-2B (llama, 42 layers, 2.52 B) at b=0: the guard's threshold scales with the rule (0.004 x 0.125 = 0.0005),
    fired at 9 % on the usual first-reading rise, cut every lr x0.4 and R3 never got under the aim in its ~2100 steps
    (f76_mcp2z_s0: R2 fallback 1527.5 MB, official S 1926.4 vs boss 1755.0). Guard off (SEP_LR_GUARD=0, mfx_ng_mcp2z):
    R3 1168.5 MB published, official S 1530.4 (-12.8 % vs boss). Every other bed is outside this gate (R1 llamas are
    < 2 B, Llama-3.2-3B / Nanbeige are big, Qwen2 / gemma2 / qwen3 / granite / phi3 are not llama): bit-identical there.
    SEP_LR_GUARD set explicitly (0 or 1) always wins; SEP_B0_NOGUARD_PARAMS moves the size floor.
    """
    from quantkit_c72 import sep

    if "SEP_LR_GUARD" in os.environ or big or scale > sep.B0_SCALE or cfg.get("model_type") != "llama":
        return False
    if not initial_multiplier(cfg, big, scale):
        return False
    return n_params >= float(_env("SEP_B0_NOGUARD_PARAMS", "2e9"))


def r3_start_lo(big: bool, rscale: float) -> float:
    """Lowest anchored R3 start, as a multiple of the R2 best alpha (SEP_R3_START_LO overrides).

    p58d (12-14, 12-21 rule): at b = 0 (rule scale <= sep.B0_SCALE) a big model's R2 best already reads at or above the
    aim (P58c_vtQ4Rnz: best cal r 1.0010, aim 1.0004), and the anchored fit wanted a start FINER than 1.05 x the best,
    but the 1.05 floor clamped it: R3 started at r 1.0066, recovered 0.0016 in 2003 s (12192 steps), never beat the R2
    file, and the whole R3 window was lost (2212.9 MB at official r 1.00294, true S 2413.0). Below 1.0 x lets the fit start
    R3 where its recovery can reach the aim. b > 0 and small models keep 1.05 (bit-identical to p58c there).
    """
    from quantkit_c72 import sep

    if "SEP_R3_START_LO" in os.environ:
        return float(os.environ["SEP_R3_START_LO"])
    if big and rscale <= sep.B0_SCALE:
        return float(_env("SEP_B0_R3_START_LO", "0.90"))
    return 1.05

def _cfg_of(task) -> dict:
    try:
        return json.loads((Path(task.model_dir) / "config.json").read_text())
    except (OSError, ValueError):
        return {}


def _k0_default(cfg: dict, drift_on: bool) -> float:
    table = dict(K0_TABLE)
    for kv in os.environ.get("SEP_K0_TABLE", "").split(","):
        if ":" in kv:
            k, v = kv.split(":", 1)
            table[k.strip()] = float(v)
    mt = cfg.get("model_type")
    vocab = int(cfg.get("vocab_size") or 0)
    if mt == "llama" and 49152 <= vocab <= 49280:
        mt = "smollm"
    if mt == "llama" and 130000 <= vocab <= 131072:  # MiniCPM5 (llama layout, 130,560 vocab): recovers far less than Llama
        mt = "minicpm"
    if drift_on and mt != "minicpm":
        return 0.25
    if mt == "qwen2" and _qwen_lfk(cfg) and "qwen2" not in os.environ.get("SEP_K0_TABLE", ""):
        return 0.65
    return table.get(mt, 0.65)


# p50 qwen-LFK (12-11): Qwen2 only, R3 cosine LR floor 0.15 (not 0.02) AND prior keep 0.65 (not 0.72), as a PAIR: the higher
# floor keeps recovering late, so the lower prior no longer misses. t26a8 LFK 483.2/485.8 vs ship 496.6; pEn LFK 491.3 vs
# ship 519.2 (R2 fallback). Alone each half is model-specific (floor helps t26a8, hurts pE; 0.65 MISSED pE at floor 0.02).
# Small models only (<= SEP_BIG_PARAMS): untested on the big path. SEP_QWEN_LFK=0 restores p49 ship for the A/B.
# p51 (12-11): default OFF - PL100H (below) with LFK off beat LFK on qmathn (3 runs 420.9 vs QLFK 442.3/427.8); SEP_QWEN_LFK=1 = p50.

def _qwen_lfk(cfg: dict) -> bool:
    return cfg.get("model_type") == "qwen2" and os.environ.get("SEP_QWEN_LFK", "0") == "1"


def _lr_floor_default(cfg: dict) -> str:
    return "0.15" if _qwen_lfk(cfg) else "0.02"

# p56e (12-13): gemma2 joins (Boss 1.5-4B pool: gemma-2-2b 2.6B was the 11-30 Boss draw; legacy path then = 2,043.85 MB
# fallback). Every sep logits pass goes through heads.logits since p55 (final softcap applied), QAT uses heads.transform.
SEP_ARCHS = ("qwen2", "qwen3", "llama", "mistral", "phi3", "olmo2", "smollm3", "gemma3_text", "granite", "gemma2")


def supported(task, base, big_params: float) -> tuple[bool, str]:
    """(sep can run this task, why not)."""
    if task.calibration_path is None or not Path(task.calibration_path).exists():
        return False, "no calibration rows"
    lim = float(os.environ.get("SN56_SEP_MAX_PARAMS", "1e10"))  # 8B on sep by default: af6e validator S 2373.4 MB vs king 2436.6
    if base.n_params() > lim:
        return False, f"{base.n_params() / 1e9:.2f} B params > {lim / 1e9:.2f} B (SN56_SEP_MAX_PARAMS)"
    try:
        cfg = json.loads((Path(task.model_dir) / "config.json").read_text())
    except (OSError, ValueError):
        cfg = {}
    mt = cfg.get("model_type")
    archs = tuple(a for a in os.environ.get("SN56_SEP_ARCHS", ",".join(SEP_ARCHS)).split(",") if a)
    if mt not in archs:
        return False, f"model type {mt} not in {','.join(archs)} (SN56_SEP_ARCHS)"
    return True, ""


def _size_diag(recs, fin, log, label):
    """Actual payload bytes per tensor group (from the writer's refs) against sep.code_bits for the coded tensors."""
    from quantkit_c72 import sep
    import re as _re
    def grp(n):
        for k in ("embed", "lm_head", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            if k in n:
                return k
        return "other"
    act, est, kind = {}, {}, {}
    per = []
    for r in recs:
        b = sum(v[1] for k, v in r.items() if isinstance(v, list) and len(v) == 2 and k not in ("s", "rot"))
        g = grp(r["n"]) + ("" if r["k"] in ("e8x", "e8mx") else ":" + r["k"])
        act[g] = act.get(g, 0) + b
        if r["n"] in fin and r["k"] in ("e8x", "e8mx"):
            e = sep.code_bits(fin[r["n"]]["p2"]) / 8
            est[g] = est.get(g, 0) + e
            per.append((b / max(e, 1.0), r["n"], b, e))
    tot = sum(act.values())
    log(f"sep size diag {label}: total {tot / 1e6:.1f} MB; " + "; ".join(
        f"{g} {a / 1e6:.1f} MB" + (f" (est codes {est[g] / 1e6:.1f}, x{a / max(est[g], 1):.3f})" if g in est else "")
        for g, a in sorted(act.items(), key=lambda x: -x[1])))
    per.sort(reverse=True)
    log("sep size diag worst tensors: " + "; ".join(f"{n} {b / 1e6:.2f} MB vs est {e / 1e6:.2f} (x{q:.3f})" for q, n, b, e in per[:6]))


def publish_ok(bad: int, score: float, best: float, size: float, fallback_bytes: float, rscale: float) -> bool:
    """R4 keep rule: bit-exact, better than what sep published, and (only at rule scale >= 1, p58b) smaller than the
    fallback. SEP_FALLBACK_GUARD=1 forces the size guard at every scale."""
    fb_guard = rscale >= 1.0 or _env("SEP_FALLBACK_GUARD", "0") == "1"
    return bad == 0 and score < best and (size < fallback_bytes or not fb_guard)


def _env(name, default):
    return os.environ.get(name, default)


def lever_defaults(big: bool) -> dict:
    """The four levers of the dev flow (dev/sep_run.py, verified on the official test rows) as the container runs them;
    on by default; big models (over SEP_BIG_PARAMS) keep all but L5 vocab-mean. Each env, when set,
    wins (an empty value or 0 turns a lever off):
      SEP_GEXP_SEARCH  row-step exponents tried after R2 ("0.7,0.85,1.0", big too)
      SEP_L6           class x depth allocation from measured slopes, then R2 again ("1", big too), SEP_L6_ITERS ("2")
      V_VOCAB          "mean": embedding rows of tokens absent from the train data decode to their mean row ("mean"; big "")
      V_VOCAB_GATE     L5 only when at most this share of the calibration's label tokens is unseen ("0.0001")
      SEP_LR_MULT      stage-3 step-multiplier lr x 1e-4 ("2", big too; was 5)"""
    off = lambda v: v.strip().lower() in ("", "0", "off", "none", "false")  # noqa: E731
    g = _env("SEP_GEXP_SEARCH", "0.7,0.85,1.0")
    vv = _env("V_VOCAB", "")  # 12-03: every measured R1 run had L5 off; "mean" was untested with the unseen-row cap 4.0
    gate = _env("V_VOCAB_GATE", "0.0001")
    return dict(gexp=[] if off(g) else [float(x) for x in g.split(",") if x.strip()],
                l6=not off(_env("SEP_L6", "1")), l6_iters=max(1, int(_env("SEP_L6_ITERS", "2"))),
                l6_f=float(_env("SEP_L6_F", "1.3")), vocab=None if off(vv) else vv.strip(),
                vocab_gate=None if gate.strip().lower() in ("", "none") else float(gate),
                lr_mult=float(_env("SEP_LR_MULT", "2")))


def _fit_bytes_at(points: list, r_aim: float) -> float:
    """ln(bytes) against ln(r - 1) by least squares over `points`, read at r_aim (inf with fewer than 3 usable points)."""
    q = [(math.log(max(p["r"] - 1.0, 1e-4)), math.log(p["bytes"])) for p in points if math.isfinite(p["r"]) and math.isfinite(p["bytes"])]
    if len(q) < 3:
        return float("inf")
    mx, my = sum(x for x, _ in q) / len(q), sum(y for _, y in q) / len(q)
    sxx = sum((x - mx) ** 2 for x, _ in q) or 1e-9
    sl = sum((x - mx) * (y - my) for x, y in q) / sxx
    return math.exp(my + sl * (math.log(max(r_aim - 1.0, 1e-4)) - mx))


# SEP_PRICE_REAL=1 (p49, default off): measured range-coder bytes / order-0 estimate per tensor kind, from the 12-09 byte
# audit (sep size diag of S08_pRt Llama-3.2-1B and S08_t26a8t Qwen2-1.5B, mean of the two): the flat SEP_BYTES_RATIO 0.70
# overprices the embedding 1.3x and underprices v_proj 1.2x in every allocation decision. SEP_PRICE_TABLE="kind:x,..."
# overrides entries; a matrix of no listed kind keeps the flat ratio.
PRICE_TABLE = {"embed": 0.54, "gate_proj": 0.71, "up_proj": 0.72, "down_proj": 0.745, "o_proj": 0.75, "q_proj": 0.685,
               "k_proj": 0.77, "v_proj": 0.845}


def price_table(names, ratio: float, spec: str = "") -> dict:
    """name -> (that kind's coder ratio) / ratio, for sep.PRICE (round_all weighs each matrix's order-0 bits by it)."""
    tab = dict(PRICE_TABLE)
    for kv in spec.split(","):
        if ":" in kv:
            k, v = kv.split(":", 1)
            tab[k.strip()] = float(v)
    out = {}
    for n in names:
        for k, v in tab.items():
            if k in n:
                out[n] = v / ratio
                break
    return out


def land_search(probe, r0: float, aim: float, p0: float, pmax: float, max_probes: int, can_probe, tol: float = 0.001):
    """SEP_LAND_FINAL's search (p49): the largest latent shrink p in (0, pmax] whose calibration r stays <= aim.

    probe(p) -> (r, extra) measures the model with every latent shrunk by p code units toward zero (from the trained
    state, not cumulatively); r0 = r at p = 0. Growth (no probe over the aim yet): the next p extrapolates the line
    through (0, r0) and the last good probe to the aim, x1.5..x4 of it, at most pmax. Once bracketed: linear interpolation
    between the best good probe and the lowest bad one, kept inside the middle 80 % of the bracket. Stops after
    max_probes, when can_probe() says no time is left, when a good probe is within tol of the aim, or when the bracket is
    narrower than 5 %. Returns (best, trace): best = (p, r, extra) of the largest good p (None if no probe was <= aim);
    trace = [(p, r), ...] in probe order. Never returns a p whose measured r exceeded the aim."""
    trace, best = [], None
    ok_p, ok_r = 0.0, r0
    bad_p, bad_r = None, None
    p = min(p0, pmax)
    for _ in range(max(0, int(max_probes))):
        if p <= 0 or not can_probe():
            break
        r, extra = probe(p)
        trace.append((p, r))
        if math.isfinite(r) and r <= aim:
            if p > ok_p:
                ok_p, ok_r, best = p, r, (p, r, extra)
            if aim - r <= tol:
                break
        elif bad_p is None or p < bad_p:
            bad_p, bad_r = p, r
        if bad_p is None:
            if ok_p >= pmax:
                break
            rise = ok_r - r0
            grow = (aim - r0) / rise if ok_p > 0 and rise > 1e-9 else 4.0
            p = min(pmax, (ok_p if ok_p > 0 else p) * min(max(grow, 1.5), 4.0))
        else:
            if bad_p <= ok_p * 1.05:
                break
            if not math.isfinite(bad_r) or bad_r <= ok_r:
                p = 0.5 * (ok_p + bad_p) if ok_p > 0 else 0.25 * bad_p
            else:
                p = ok_p + (bad_p - ok_p) * (aim - tol / 2 - ok_r) / (bad_r - ok_r)
                p = min(max(p, ok_p + 0.1 * (bad_p - ok_p)), bad_p - 0.1 * (bad_p - ok_p))
            if ok_p <= 0 and p >= bad_p:
                p = 0.25 * bad_p
    return best, trace


def run_levers(lev, pl, pts, best, measure, last_v, T, remaining, r4_need, eval_times, secs, teacher, log):
    """Between the R2 search and the R2 publish (the dev/sep_run.py flow, lines ~208-290): the row-step exponent search
    (gamma, L6b) and the class x depth allocation (L6), each followed by a new R2 search at the changed steps. Returns
    (pts, best) of the last search. Time: both share SEP_LEVER_SHARE (0.25) of the time left before the R4 reserve; a
    lever whose estimated evaluations (seconds per R2 evaluation x count) do not fit is skipped, one that fails or runs out
    of time puts the steps and the search points back as they were."""
    from quantkit_c72 import sep, sep_variants

    if not lev["gexp"] and not lev["l6"]:
        return pts, best
    if not math.isfinite(best["score"]):
        log("sep levers skipped: no R2 point passes the cap")
        return pts, best
    ts = sorted(eval_times[1:] or eval_times)
    t_ev = ts[len(ts) // 2] if ts else 10.0
    max_evals = int(_env("SEP_EVALS", "10"))
    t_end = time.time() + float(_env("SEP_LEVER_SHARE", "0.25")) * max(0.0, remaining() - r4_need[0])
    min_pts = min(4, max_evals)

    def research(tag):
        p_ = []
        sep.search_flow(measure, best["alpha"], T, t_end, log=log, max_evals=max_evals, pts=p_, label="R2")
        ok = len(p_) >= min_pts and any(math.isfinite(q["score"]) for q in p_)
        if not ok:
            raise RuntimeError(f"{tag} search: {len(p_)} points (time or cap)")
        return p_, min(p_, key=lambda q: q["score"])

    if lev["gexp"]:
        t_g = time.time()
        need = (5 * len(lev["gexp"]) + max_evals) * t_ev
        if time.time() + need > t_end:
            log(f"sep gamma search skipped: needs ~{need:.0f} s, {t_end - time.time():.0f} s in the levers' budget")
        else:
            a_keep = {n: v.clone() for n, v in pl.a.items()}

            def set_gamma(gam):
                for n, v in a_keep.items():
                    la = v.float().clamp_min(1e-30).log()
                    pl.a[n] = (gam * la + (1.0 - gam) * la.mean()).exp().to(v.dtype)

            try:
                r_aim = best.get("aim", T.knee)
                res_g = []
                for gam in lev["gexp"]:
                    set_gamma(gam)
                    ps_ = [measure(best["alpha"] * f_) for f_ in (0.8, 0.9, 1.0, 1.1, 1.2)]  # r is rough in alpha: 5 points
                    res_g.append((_fit_bytes_at(ps_, r_aim), gam))
                mb, g_best = min(res_g)
                log("sep gamma search (row-step exponent): " + ", ".join(f"{g:.2f}: {m_ / 1e6:.1f} MB at r {r_aim:.4f}" for m_, g in sorted(res_g, key=lambda x: x[1]))
                    + f" -> {g_best:.2f} ({time.time() - t_g:.0f} s)")
                if not math.isfinite(mb) or g_best == 1.0:
                    pl.a.update({n: v.clone() for n, v in a_keep.items()})  # exactly the R2 steps
                else:
                    set_gamma(g_best)
                    pts, best = research("gamma")
                    log(f"sep gamma {g_best:.2f} R2: {len(pts)} evals; best alpha {best['alpha']:.5g}: r {best['r']:.4f}, {best['bytes'] / 1e6:.1f} MB, "
                        f"expected S {math.exp(best['score']) / 1e6:.1f} MB")
            except Exception as e:  # never lose the run to a lever: the R2 steps and points stay
                pl.a.update({n: v.clone() for n, v in a_keep.items()})
                log(f"sep gamma search failed ({type(e).__name__}: {e}); the R2 steps kept")
            secs["gamma"] = time.time() - t_g

    if lev["l6"]:
        t_l6 = time.time()
        n_lay = len(teacher.model.layers)
        gm = {}
        for n in pl.a:
            gm.setdefault(sep_variants.l6_group(n, n_lay), []).append(n)
        need = (lev["l6_iters"] * (1 + len(gm)) + max_evals) * t_ev
        if time.time() + need > t_end:
            log(f"sep L6 skipped: needs ~{need:.0f} s, {t_end - time.time():.0f} s in the levers' budget")
        else:
            a_keep = {n: v.clone() for n, v in pl.a.items()}
            pts_keep, best_keep = pts, best
            try:
                fac_tot = {}
                for it in range(lev["l6_iters"]):  # each pass: slopes at the current allocation
                    m0 = measure(best["alpha"])
                    base_pt = dict(rows=list(last_v[0]), bytes=m0["bytes"], r=m0["r"])
                    gpts = []
                    for g_, ns in sorted(gm.items()):
                        prev = {n: pl.a[n] for n in ns}
                        for n in ns:
                            pl.a[n] = pl.a[n] * lev["l6_f"]
                        mg = measure(best["alpha"])
                        gpts.append(dict(group=g_, members=ns, rows=list(last_v[0]), bytes=mg["bytes"]))
                        pl.a.update(prev)
                    fac, tab = sep_variants.alloc_from_slopes(base_pt, gpts, lo=float(_env("SEP_L6_LO", "0.45")))  # 12-03: real SmolLM pF 602.8 -> 551.1 MB at 0.45 (embed was pinned at 0.6)
                    for n, f_ in fac.items():
                        pl.a[n] = pl.a[n] * f_
                        fac_tot[n] = fac_tot.get(n, 1.0) * f_
                    log(f"sep L6 slopes pass {it + 1} (x{lev['l6_f']:.2f} at {best['alpha']:.4e}): " + "; ".join(
                        f"{x['group']} dr {x['dr']:+.4f} (SE {x['se']:.4f}) / {x['dB'] / 1e6:.2f} MB -> x{x['factor']:.3f}" for x in tab)
                        + f" ({time.time() - t_l6:.0f} s)")
                    if all(x["factor"] == 1.0 for x in tab):
                        break
                if all(f_ == 1.0 for f_ in fac_tot.values()):
                    pl.a.update({n: v.clone() for n, v in a_keep.items()})
                    log("sep L6: no group moved; the steps and the search points kept")
                else:
                    pts, best = research("L6")
                    log(f"sep L6 R2: {len(pts)} evals; best alpha {best['alpha']:.5g}: r {best['r']:.4f}, {best['bytes'] / 1e6:.1f} MB, "
                        f"expected S {math.exp(best['score']) / 1e6:.1f} MB ({time.time() - t_l6:.0f} s)")
            except Exception as e:
                pl.a.update({n: v.clone() for n, v in a_keep.items()})
                pts, best = pts_keep, best_keep
                log(f"sep L6 failed ({type(e).__name__}: {e}); the earlier steps kept")
            secs["L6"] = time.time() - t_l6
    return pts, best


def run_sep_freeform(task, base, log, publish_payload, fallback_bytes: float = float("inf")) -> bool:
    """publish_payload(path) -> bytes: moves a checked payload file into the output directory and publishes it."""
    from quantkit_c72 import sep

    sep.PLAIN_FILL.clear()  # module-level lever state (L5) is per run
    try:
        return _run_sep_freeform(task, base, log, publish_payload, fallback_bytes)
    finally:
        sep.PLAIN_FILL.clear()
        second, _SECOND[0] = _SECOND[0], None
        if second is not None and second.proc.is_alive():  # SEP_R3_DDP: never leave rank 1 holding GPU 1
            try:
                second.give_up("the sep run ended")
            except Exception:  # noqa: BLE001
                pass


_SECOND = [None]  # SEP_R3_DDP: the rank-1 process while R3 is set up and trained


def _run_sep_freeform(task, base, log, publish_payload, fallback_bytes: float = float("inf")) -> bool:
    from quantkit_c72 import sep
    from quantkit_c72.calib import load_calibration
    from quantkit_c72.data import supervised_examples
    from quantkit_c72.e2e_run import host_gb_available
    from quantkit_c72.qat import QATConfig, TeacherCache, batches, collate, train
    from quantkit_c72.qat_run import score_rows
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("SN56_E8", "1")
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda", 0) if cuda else torch.device("cpu")
    big = base.n_params() > float(_env("SEP_BIG_PARAMS", "3e9"))
    aux = _env("SEP_AUX_GPU", "auto")
    udev = torch.device("cuda", 1) if cuda and torch.cuda.device_count() >= 2 and (aux == "1" or (aux == "auto" and big)) else dev
    end_margin = float(_env("SEP_END_MARGIN", "60"))
    deadline = task.deadline - end_margin

    def remaining():
        return deadline - time.time()

    if remaining() < float(_env("SEP_MIN_S", "900")):
        log(f"sep: only {remaining():.0f} s before the deadline margin; not starting")
        return False
    work = Path(_env("SN56_SEP_WORK", f"/tmp/sn56-sep-{task.task_id}"))
    work.mkdir(parents=True, exist_ok=True)
    secs = {}
    t0 = time.time()

    def empty_cache():
        if cuda:
            torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    # Huge train sets (12-06: "sometimes we can't even run 1 epoch"): R3 consumes ~45-55 M tokens per hour of H100, and
    # tokenising costs ~2.5 s per M tokens (t26a8: 60.7 M -> 152 s of a 2448 s budget). Tokenise a seeded random subset of at
    # most SEP_TOKENIZE_CAP tokens (rows are shuffled first, so the subset is uniform); sets under the cap are unchanged.
    _cap = float(_env("SEP_TOKENIZE_CAP", "80e6"))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=int(_cap) if _cap > 0 else None, max_len=2048,
                                   seed=int(_env("SN56_SEED", "0")), exclude=task.calibration_path, log=log)
    if len(examples) < int(_env("SEP_MIN_EXAMPLES", "100")):
        log(f"sep: {len(examples)} train examples, too few")
        return False

    def load():
        m = AutoModelForCausalLM.from_pretrained(str(task.model_dir), dtype=torch.bfloat16,
                                                 device_map={"": 0} if cuda else None).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        if not cuda:
            m._no_layer_compile = True  # CPU (tests): no torch.compile
        return m

    teacher = load()
    # Think-block census (12-03): the slack the check below looks for comes from the Qwen3 template's empty thinking
    # block ("<think>\n\n</think>\n\n") that the teacher never learnt. Count the scored rows that carry it, before
    # trusting the >8-nat share, which an untuned teacher also trips without one (sG 1.7B: 1.85 %, zero think rows).
    # Freeform R1 rows had none on every real task measured (t26a8, tR1: no chat-template tokens at all).
    think_rows = 0
    try:
        blk = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
        if len(blk) >= 2 and task.calibration_path and Path(task.calibration_path).is_file():
            cal = load_calibration(task.calibration_path)
            think_rows = sum(1 for e in cal if any(e["input_ids"][i:i + len(blk)] == blk
                                                     for i in range(len(e["input_ids"]) - len(blk) + 1)))
            log(f"sep think census: {think_rows} of {len(cal)} calibration rows carry the empty think block")
    except Exception as e:  # a census must never stop the run
        log(f"sep think census failed ({type(e).__name__}: {e})")
    slack_mode = _env("SEP_SLACK_LEGACY", "big")
    if not big and think_rows and slack_mode == "big":
        # Small model with think rows: the legacy path is untested at 1-2B, so measure and log only (sep keeps the run).
        from quantkit_c72.qat import label_nll_share

        log(f"sep: small model with think rows: teacher share > {_env('SN56_CE_TEACHER_NLL', '8')} nats "
            f"{label_nll_share(teacher, examples, float(_env('SN56_CE_TEACHER_NLL', '8'))):.2%} (logged only, sep keeps the run)")
    if slack_mode == "all" or (slack_mode == "big" and big):
        from quantkit_c72.qat import label_nll_share

        t_s = time.time()
        share = label_nll_share(teacher, examples, float(_env("SN56_CE_TEACHER_NLL", "8")))
        lim = float(_env("SN56_SLACK_SHARE", "0.005"))
        log(f"sep slack check: the teacher gets {share:.2%} of the label positions > {_env('SN56_CE_TEACHER_NLL', '8')} nats wrong "
            f"(limit {lim:.2%}, {time.time() - t_s:.0f} s)")
        if share >= lim and not think_rows and slack_mode != "all":  # 12-20: Granite 3.7B (no think rows) went to legacy and shipped over the cap
            log("sep: teacher share over the limit but no empty think block in the calibration rows: sep keeps the run")
        elif share >= lim:
            log("sep: slack task (the label-CE path lowers r far below the teacher's): the legacy path instead")
            del teacher
            return False
    defer = big and _env("SEP_DEFER_STUDENT", "1") == "1"  # 8B: the stats pass gets the student's 16 GB
    student = None if defer else load()
    from quantkit_c72.heads import check

    rows = load_calibration(task.calibration_path)
    # SEP_CAL_TRAIN (12-03): the input model memorises its train rows (t26a8 teacher loss: train 0.60, calibration 1.06,
    # test 1.07), so R3's KD on train rows copies memorised behaviour the scorer never sees. A share of the calibration rows
    # (unseen by the teacher, like the test rows) moves into the training set; r is measured on the rest only.
    ct = float(_env("SEP_CAL_TRAIN", "0"))
    if ct > 0 and len(rows) >= 40:
        idx = list(range(len(rows)))
        random.Random(int(_env("SN56_SEED", "0")) + 17).shuffle(idx)
        k = min(int(len(rows) * ct), len(rows) - 20)
        tr_rows, rows = [rows[i] for i in idx[:k]], [rows[i] for i in sorted(idx[k:])]
        add = [(list(r_["input_ids"]), list(r_["labels"])) for r_ in tr_rows if len(r_["input_ids"]) <= 2048]  # R3's max_len
        t_ex, t_add = sum(len(e[0]) for e in examples), max(1, sum(len(e[0]) for e in add))
        share = float(_env("SEP_CAL_TRAIN_SHARE", "0"))
        rep = max(1, round(share * t_ex / ((1 - share) * t_add))) if 0 < share < 1 else int(_env("SEP_CAL_TRAIN_REP", "4"))
        examples = list(examples) + add * rep
        random.Random(int(_env("SN56_SEED", "0")) + 18).shuffle(examples)
        log(f"sep calibration training: {k} calibration rows x {rep} into train ({t_add * rep / (t_ex + t_add * rep):.1%} of the train tokens), "
            f"r measured on the other {len(rows)}")
    check(teacher, torch.tensor([rows[0]["input_ids"][:256]], device=dev))  # our scores must equal the model's own
    from quantkit_c72.task import rule_of

    # SEP_OUT_SCALE=1: both copies get the scaled final norm; r stays measured against the model as given (t_unscaled)
    from quantkit_c72 import outscale

    out_s, t_unscaled = 1.0, None
    if outscale.enabled(rule_of(task.target, lambda *_: None)[3]):
        try:
            t_os = time.time()
            out_s, t_unscaled = outscale.pick(teacher, sep.CalibBatches(rows, dev).losses, log=log)
            if out_s != 1.0:
                for m_ in (teacher, student):
                    if m_ is not None:
                        outscale.apply(m_, out_s)
            log(f"sep output scale: {out_s:g} ({time.time() - t_os:.0f} s)")
        except Exception as e:  # before any weight is changed, or the run's own error
            if out_s != 1.0:
                raise
            t_unscaled = None
            log(f"sep output scale failed ({type(e).__name__}: {e}); off")
    from quantkit_c72.task import rule_of

    knee, cap, curv, rscale = rule_of(task.target, log)
    T = sep.Target(knee - rscale * float(_env("SEP_TEST_MARGIN", "0")), cap - rscale * float(_env("SEP_TEST_MARGIN", "0")), curv)
    secs["load"] = time.time() - t0
    log(f"sep: loaded in {secs['load']:.0f} s; {len(examples)} train rows, {len(rows)} calibration rows; knee {T.knee} cap {T.cap}; "
        f"{remaining():.0f} s to the deadline margin ({end_margin:.0f} s)")

    # ---- stats -----------------------------------------------------------------------------------------------------
    t0 = time.time()
    names = [n for n, p in teacher.named_parameters() if n.startswith("model.layers.") and p.dim() == 2]
    ntok = int(_env("SEP_TOKENS", "1048576"))
    tied = bool(getattr(teacher.config, "tie_word_embeddings", False))
    code_untied = not tied and _env("SEP_CODE_UNTIED", "1") == "1"  # head and embedding coded (else stored raw)
    # SEP_TIED_EF=1: the tied table (embedding = head) coded with error feedback on the head's input Gram (the final hidden
    # state at the label positions), as an untied head, instead of plain rounding; one stored matrix, format unchanged
    tied_ef = tied and _env("SEP_TIED_EF", "0") == "1"
    if _env("SEP_STATS_BATCH", ""):
        sb = int(_env("SEP_STATS_BATCH", "4096"))
    elif big and cuda:
        free = torch.cuda.mem_get_info(dev)[0]
        sb = sep.onepass_batch(teacher.config, free, grams_here=udev == dev)
        log(f"sep stats batch {sb} tokens ({free / 2**30:.1f} GiB free on {dev}; Grams on {udev}, "
            f"{sep.gram_bytes(teacher.config, code_untied or tied_ef) / 2**30:.1f} GiB planned there)")
    else:
        sb = 4096
    bs, got = [], 0
    for b in batches(examples, sb, random.Random(1)):
        if got >= ntok:
            break
        bs.append(collate(examples, b, dev))
        got += int(bs[-1][2].sum())
    emb_name = next(n for n, p in teacher.named_parameters() if p is teacher.get_input_embeddings().weight)
    groups, G, x_head, g_tok = sep.collect_onepass(teacher, bs, names, log=log, gram_device=udev, head_gram=code_untied or tied_ef,
                                                   embed_stats=emb_name if code_untied else None)
    if tied_ef:
        sep.tie_head_group(groups, "model.embed_tokens.weight")
        log(f"sep SEP_TIED_EF: the tied table gets error feedback on the head's Gram ({groups['lm_head'].tokens} label rows)" if "lm_head" in groups
            else "sep SEP_TIED_EF: no head Gram collected; the tied table stays on plain rounding")
    del bs
    empty_cache()
    if student is None:
        student = load()
        if out_s != 1.0:
            outscale.apply(student, out_s)
    secs["stats"] = time.time() - t0
    log(f"sep stats: {secs['stats']:.0f} s for {g_tok} tokens")

    # ---- plan ------------------------------------------------------------------------------------------------------
    embed = "model.embed_tokens.weight" if tied else None
    pl = sep.make_plan(teacher, groups, G, g_tok, x_head, embed, log=log, untied_embed=emb_name if code_untied else None)
    del G
    # Untied input embedding: a row whose token never occurs as an input in the train rows is read only when the test
    # set brings a token train never had (taf6e: 0.61% of the test input tokens, 0.75% of the calibration ones). Such rows
    # are NOT dropped (40% of the test rows hold one), but coded with a coarser cap: SEP_EMB_UNSEEN_TAU x row rms instead
    # of ROW_TAU 0.75 (~2.3 bits per weight on 64% of the table). The seen set is train only, so the calibration r the
    # search lands on carries the cost of these rows.
    tau_u = float(_env("SEP_EMB_UNSEEN_TAU", "4.0"))
    # Tied table too (R1 11-30, Llama-3.2-1B: the whole table sat at the 0.75 cap, 79.9 MB at 2.43 bits; the round's
    # 2nd file spends 59.2 MB at 1.80 on it, the winner 1.6 bits on its unseen half): the rows of tokens the train rows
    # never hold. A tied row is also a head row, so its noise reaches every softmax: the calibration r pays for it.
    n_cap = emb_name if code_untied else embed
    if n_cap is not None and n_cap in pl.cap and tau_u > sep.ROW_TAU:
        seen_in = torch.zeros(pl.cap[n_cap].shape[0], dtype=torch.bool)
        for e in examples:
            seen_in[torch.as_tensor(e[0], dtype=torch.long)] = True
        cap_e = pl.cap[n_cap]
        cap_e[~seen_in.to(cap_e.device)] *= tau_u / sep.ROW_TAU
        log(f"sep {'untied' if code_untied else 'tied'} embedding: {int((~seen_in).sum())} of {seen_in.numel()} rows are never in train: cap {tau_u:g} x row rms there (others {sep.ROW_TAU:g})")
    tp = {n: p.detach() for n, p in teacher.named_parameters()}
    lev = lever_defaults(big)
    # Two-GPU class (over 4e9 parameters; the validator gives these two H100s). Defaults = what taf6e run A4 was scored
    # with (11-30: no backward drift in R3, calibration r = test r within 0.0006 on three scored runs): multiplier lr x1,
    # no label CE, R3 on both GPUs. With calibration unbiased the aim needs less head-room: 0.001 instead of 0.003.
    # Small models (R1): the margin every measured 12-03 run landed with = calibration r + 0.003, aim 0.001 under the knee
    # (43 runs: official - calibration r gap mean +0.001, sd 0.003; 0.001 of r costs ~0.4 % bytes, the penalty is asymmetric).
    # p49 ship (12-11, nats rule): small models aim AT the published knee - offset 0, aim bias 0, sigma x1.15 - the
    # setting scored on pR/pC/pF/t26a8/pA rehearsals (S115 rows). Env still overrides each knob.
    if not big and "SEP_AIM_BIAS" not in os.environ:
        sep.AIM_BIAS = 0.0
    # p52 (12-12): sigma x1.0 for small models - qmathn repeats 424.18/421.82/420.28/422.28 MB (sd 1.6) vs x1.15
    # 408.98-451.29 (sd 16); sep.SIGMA_SCALE already defaults to 1.0, so the x1.15 override is gone.
    # p56 (12-12): small models landed AT the knee and lost on steep-penalty tasks: pC (curv 5041) p55 published at
    # calibration r 1.0294 > knee 1.0282, official 1.0390 -> S 477.5 vs base75 314.2 (+52 %). Measured official -
    # calibration gap over 11 runs: sd ~0.008, not the ~0.002 the landing assumed. SEP_SMALL_LAND picks the small-model
    # landing: "s" = base75 margin (r offset 0.003, aim bias 0.001), "g" = sigma x2 (gap noise in the landing),
    # "p55" = no margin. Explicit SEP_R_OFFSET / SEP_AIM_BIAS / SEP_SIGMA_SCALE still win.
    # p56c (12-13, measured official true S, g vs none): llama g wins pC -7.0 / pA -4.0 / pR -7.8 / pF -5.4 % vs base75
    # (none: pC +52 %); qwen2/gemma3/olmo2 none wins (qmathn boss none -3.7 % vs g -0.8 %, g3ft -2.6 vs +0.2, rholmo
    # -0.7 vs +1.6). Unmeasured families get g: its worst seen cost is ~+3 % vs none, none's worst is +52 %.
    small_land = _env("SEP_SMALL_LAND", "g")
    # p56b: per-family override, SEP_SMALL_LAND_FAM="llama:g,qwen2:p55" (model_type:mode); a listed family wins over
    # SEP_SMALL_LAND, unlisted ones keep it. Default table = p56c measurements.
    fam_tab = dict(kv.split(":", 1) for kv in _env("SEP_SMALL_LAND_FAM", SMALL_LAND_FAM_DEFAULT).split(",") if ":" in kv)
    small_land = fam_tab.get(str(_cfg_of(task).get("model_type")), small_land)
    r_off_default = "0"
    if not big and small_land == "s":
        r_off_default = "0.003"
        if "SEP_AIM_BIAS" not in os.environ:
            sep.AIM_BIAS = 0.001
    if not big and small_land == "g" and "SEP_SIGMA_SCALE" not in os.environ:
        sep.SIGMA_SCALE = 1.5  # 12-20: 2.0 rejected good R3 files at the cap check (r1bn2: 485.7 MB shipped instead of 339.3)
    # p56d (version B, 12-13): small models land closer to the knee by a per-family shift (bytes saved ~1.3 MB per
    # 0.001 r on qmathn); families not listed keep version A's landing. SEP_SMALL_SHIFT_FAM overrides the table.
    if not big:
        sh_tab = dict(kv.split(":", 1) for kv in _env("SEP_SMALL_SHIFT_FAM", SMALL_SHIFT_FAM_DEFAULT).split(",") if ":" in kv)
        shift = float(sh_tab.get(str(_cfg_of(task).get("model_type")), sh_tab.get("*", "0")))
        if shift:
            r_off_default = f"{float(r_off_default) + shift:g}"
            log(f"sep small-model landing shift (p56d): {shift:g}")
    r_offset = float(_env("SEP_R_OFFSET", r_off_default))
    if not big:
        log(f"sep small-model landing (p56): {small_land}")
    log(f"sep aim knobs: r offset {r_offset:g}, aim bias {sep.AIM_BIAS:g}, sigma scale {sep.SIGMA_SCALE:g}")
    huge = base.n_params() > float(_env("SEP_HUGE_PARAMS", "4e9"))
    if huge:
        if "SEP_LR_MULT" not in os.environ:
            lev["lr_mult"] = 1.0
        if "SEP_AIM_BIAS" not in os.environ:
            sep.AIM_BIAS = 0.001
        log(f"sep two-GPU class defaults: multiplier lr x {lev['lr_mult']:g}, label CE {_env('SEP_CE', '0')}, aim bias {sep.AIM_BIAS:g}, R3 on both GPUs {_env('SEP_R3_DDP', '1')}")
    sep.set_rule_scale(rscale)
    r_offset *= rscale
    if rscale <= sep.B0_SCALE and "SEP_AIM_BIAS" not in os.environ and sep.AIM_BIAS < sep.B0_GAP:
        sep.AIM_BIAS = sep.B0_GAP  # p58c: the b = 0 calibration -> official gap (see sep.B0_GAP)
        log(f"sep b=0 aim bias (p58c): {sep.AIM_BIAS:g} (measured calibration -> official gap at b = 0)")
    log(f"sep rule scale (p53): k {rscale:g} -> model noise {sep.MODEL_NOISE:g}, aim bias {sep.AIM_BIAS:g}, slope range "
        f"{sep.SLOPE_RANGE[0]:g}-{sep.SLOPE_RANGE[1]:g}, aim floor r {sep.aim_floor(T):.5f} (p58)")
    log(f"sep levers ({'big' if big else 'small'} model): gamma search {lev['gexp'] or 'off'}, L6 "
        f"{('x%d passes' % lev['l6_iters']) if lev['l6'] else 'off'}, L5 vocab {lev['vocab'] or 'off'} (gate {lev['vocab_gate']}), "
        f"stage-3 multiplier lr x {lev['lr_mult']:g}")
    if lev["vocab"] == "mean" and embed is not None:  # L5: tied embedding only (as the dev flow)
        t_v = time.time()
        try:
            from quantkit_c72 import sep_variants

            info = sep_variants.vocab_mean(tp, embed, examples, rows, lev["vocab_gate"], log=log)
            log(f"sep L5 vocab ({time.time() - t_v:.1f} s): {info.get('seen_train')} of {info.get('vocab')} tokens in the train data"
                + (f"; {100 * info['unseen_label_share']:.4f}% of calibration label tokens unseen (gate {100 * info['gate']:.4f}%)" if "gate" in info else "")
                + (f" -> on: {info['left_out']} rows decode to their mean ({info['kept']} coded, kind e8mx)" if info.get("on") else " -> off"))
        except Exception as e:  # never lose the run to a lever
            sep.PLAIN_FILL.clear()
            log(f"sep L5 vocab failed ({type(e).__name__}: {e}); off")
    elif lev["vocab"] not in (None, "mean"):
        log(f"sep L5 vocab: V_VOCAB={lev['vocab']} is not supported in the container path (only mean); off")
    # Vocab not a multiple of 8 (fine-tunes add a pad token: 49153, 128257, ...): E8 codes stripes of 8 rows, so the last
    # rows % 8 rows are left out -- tokens absent from the train data first, smallest norm first. Embedding: they decode to
    # the mean of the left-out rows (PLAIN_FILL, kind e8m); untied head: zero rows (ROW_KEEP, logit 0).
    odd = [n for n in dict.fromkeys((embed, emb_name if code_untied else None, None if tied or not code_untied else "lm_head.weight"))
           if n is not None and n in tp and tp[n].dim() == 2 and tp[n].shape[0] % 8 and n in pl.a]
    for n in odd:
        if n in sep.PLAIN_FILL:  # L5 already pads its kept rows to a multiple of 8
            continue
        W = tp[n]
        v, k = W.shape[0], W.shape[0] % 8
        seen = torch.zeros(v, dtype=torch.bool)
        for e in examples:
            ids = torch.as_tensor(e[0], dtype=torch.long)
            seen[ids[(ids >= 0) & (ids < v)]] = True
        score = W.float().pow(2).sum(1).cpu() + seen.float() * 1e30
        keep = torch.ones(v, dtype=torch.bool)
        keep[score.topk(k, largest=False).indices] = False
        if n == "lm_head.weight":
            sep.ROW_KEEP[n] = keep.to(W.device)
        else:
            sep.PLAIN_FILL[n] = sep.fill_rows(n, keep.to(W.device), W)
        log(f"sep odd rows: {n} has {v} rows (not a multiple of 8): {k} left out ({int((~keep & seen).sum())} of them seen in train)")
    rms = sorted(float((tp[n].float() / (pl.a[n][:, None].to(tp[n].device) * pl.b[n][None, :].to(tp[n].device))).pow(2).mean().sqrt())
                 for n in names[:: max(1, len(names) // 32)])
    alpha0 = rms[len(rms) // 2] / float(_env("SEP_CODE_RMS", "2.0"))
    cb = sep.CalibBatches(rows, dev)
    t_rows = cb.losses(teacher)
    if out_s != 1.0:
        log(f"sep output scale: uncompressed model at calibration r {sum(t_rows) / sum(t_unscaled):.5f}")
        t_rows = t_unscaled  # r is against the model as given, as the validator's
    pv_on = _env("SEP_PV", "0") == "1"  # R3 moves the codes too, in gated discrete steps (sep.SepPV)
    if pv_on:  # the gate: train rows (never the calibration rows, which decide the landing)
        import random as _rnd

        _g = _rnd.Random(int(_env("SN56_SEED", "0")) + 17)
        _gi = _g.sample(range(len(examples)), min(len(examples), int(_env("SEP_PV_GATE_ROWS", "192"))))
        gcb = sep.CalibBatches([dict(input_ids=list(examples[j][0]), labels=list(examples[j][1])) for j in _gi], dev)
        t_gate = gcb.losses(teacher)
    if cuda and _env("SEP_COMPILE_EVAL", "1") == "1":
        from quantkit_c72.qat import compile_layers

        compile_layers(student)
    ratio = float(_env("SEP_BYTES_RATIO", "0.70"))  # our coder / the order-0 estimate
    sep.PRICE.clear()
    if _env("SEP_PRICE_REAL", "0") == "1":  # p49: each coded matrix at its kind's measured coder ratio (price_table)
        sep.PRICE.update(price_table(list(pl.a), ratio, _env("SEP_PRICE_TABLE", "")))
        _kinds = sorted({f"{n_.rsplit('.', 2)[-2]} {w_ * ratio:.3f}" for n_, w_ in sep.PRICE.items()})
        log(f"sep price real: {len(sep.PRICE)} of {len(pl.a)} coded matrices priced per kind ({', '.join(_kinds)}), "
            f"the rest at the flat {ratio:g}")
    raw_bytes = 2 * sum(p.numel() for n, p in teacher.named_parameters() if n not in pl.a and not (tied and n == "lm_head.weight"))
    last_v = [None]

    seen_pts = []  # c75: every measured (alpha, r, sigma, bytes), for the pooled sigma

    def r_sigma(model):
        # Round every latent layer here, outside the compiled layers: a compiled forward that meets an empty cache traces
        # the rounding as its own variant ("cached is None"), and those per-layer variants used up dynamo's recompile
        # limit in every latent R3 (gemma3: the layers then ran eager, GPU busy 43 %).
        for m_ in model.modules():
            if isinstance(m_, sep.SepLatent) and m_.cached is None:
                m_.quantised_weight()
        with sep.phase("calibration eval"):
            v = cb.losses(model)
        st = sum(t_rows)
        # SEP_R_OFFSET: added to every calibration r (alpha search, anchoring, landing, publish). Tuned stand-ins read the
        # validator's r higher than ours on 10 of 10 runs (+0.0009..+0.0076, mean ~+0.004: selection over noisy readings)
        r = sum(v) / st + r_offset
        last_v[0] = [float(x) for x in v]
        return r, math.sqrt(sum((a - r * b) ** 2 for a, b in zip(v, t_rows))) / st

    eval_times = []

    def measure(alpha):
        t_m = time.time()
        with sep.phase("sep round"):
            bits, _ = sep.round_all(student, tp, pl, alpha)
        r, sig = r_sigma(student)
        eval_times.append(time.time() - t_m)
        seen_pts.append(dict(alpha=alpha, r=r, sigma=sig, bytes=ratio * bits / 8 + raw_bytes))
        return dict(seen_pts[-1])

    # ---- R4: encode, decode, check, publish --------------------------------------------------------------------------
    from quantkit_c72.ffq import FFWriter, tied_src
    from quantkit_c72.modelio import LM_HEAD
    from quantkit_c72.rc import SRC

    # R4 reserve: the slowest R4 seen so far x SEP_R4_SAFETY, never under SEP_R4_MIN_S. A final R4 on the 1.5B R1 rehearsal
    # took 104 s (encode 65 s) after earlier ones of ~30 s, against a 1.2 x last-measured reserve of 35 s.
    r4_min = float(_env("SEP_R4_MIN_S", "100"))
    r4_safety = float(_env("SEP_R4_SAFETY", "1.6"))
    r4_need = [max(r4_min, float(_env("SEP_R4_GUESS_S", "90")))]
    r4_max = [0.0]
    published = dict(score=math.inf)
    gen = [0]
    so = work / "q.so"
    decode_py = Path(__file__).resolve().parents[1] / "decoder" / "q4.py"

    def publish(point, fin, label):
        t1 = time.time()
        gen[0] += 1
        art = work / f"art{gen[0]}"
        dec = work / f"decoded{gen[0]}"
        shutil.rmtree(art, ignore_errors=True)
        art.mkdir(parents=True)
        try:
            with sep.phase("publish"):
                w = FFWriter(art / "payload-0000.qkf")
                sd = {n: p.detach() for n, p in student.state_dict().items()}
                for name in base.names:
                    if name == LM_HEAD and base.tied:
                        w.add_tie(name, base.shape(name), tied_src(base))  # a copy of the decoded embedding (see ffq.write)
                    elif name in fin:
                        w.add_e8(name, None, fin[name]["row"], fin[name]["col"], D=fin[name]["p2"], keep=fin[name].get("keep"),
                                 fill=fin[name].get("fill"), rot=fin[name].get("rot"))
                    else:
                        w.add_raw(name, sd.get(name, base.get(name)).to(torch.bfloat16).cpu())
                size = w.close()  # no manifest here: write_manifest would overwrite the keeper's ledger stage
            try:  # SEP_SIZE_DIAG (default on): actual bytes per tensor group vs the zeroth-order estimate (logging only)
                if _env("SEP_SIZE_DIAG", "1") == "1":
                    _size_diag(w.rec, fin, log, label)
            except Exception as e:  # noqa: BLE001
                log(f"sep size diag failed: {e!r}")
            t_enc = time.time() - t1
            t2 = time.time()
            with sep.phase("decode check"):
                if not so.exists():
                    subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", str(so), str(SRC)], check=True)
                dec.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, str(decode_py), str(art), str(dec)],
                               env=dict(os.environ, QSO=str(so), OMP_NUM_THREADS=_env("SEP_DECODE_THREADS", "8")), check=True)
                from safetensors.torch import load_file

                bad, seen = 0, set()
                got_head, got_src = None, None
                for fn in os.listdir(dec):
                    for name, tt in load_file(str(dec / fn)).items():
                        seen.add(name)
                        if name == LM_HEAD and base.tied:
                            got_head = tt
                            continue
                        if base.tied and LM_HEAD in base.names and name == tied_src(base):
                            got_src = tt
                        want = (sep.decoded_of(fin[name]).float() if name in fin  # L5 rows left out = the fill row
                                else sd.get(name, base.get(name)).cpu().float())
                        bad += int(not torch.equal(tt, want.to(torch.bfloat16).cpu()))
                bad += sum(1 for n in base.names if n not in seen)  # every base name, a tied base's stored head included
                if base.tied and LM_HEAD in base.names:
                    bad += int(got_head is None or got_src is None or not torch.equal(got_head, got_src))
            t_dec = time.time() - t2
        finally:
            shutil.rmtree(dec, ignore_errors=True)
        r4_max[0] = max(r4_max[0], t_enc + t_dec)
        r4_need[0] = max(r4_min, r4_safety * r4_max[0])
        sc = sep.score(size, point["r"], point["sigma"], T)
        # p58b (12-14): the fallback-size guard assumes the 5-6 bit fallback is under the knee. At b = 0 it is not
        # (P57c_vtMRnz: fallback 1176.4 MB at official r 1.132, over the cap 1.015) while sep needs more bytes than it
        # (1183-1241 MB at r ~1.000): every sep candidate was refused and the over-cap fallback was scored. The guard
        # now applies only at rule scale >= 1 (b >= 0.04 and every ratio task), where nothing changes.
        keep = publish_ok(bad, sc, published["score"], size, fallback_bytes, sep.RSCALE)
        secs[f"R4 {label}"] = t_enc + t_dec
        log(f"sep R4 {label}: {size} B ({size / 1e6:.1f} MB) at r {point['r']:.4f} (sigma {point['sigma']:.4f}), expected S "
            f"{math.exp(sc) / 1e6 if math.isfinite(sc) else float('inf'):.1f} MB; encode {t_enc:.0f} s, decode + check {t_dec:.0f} s, "
            f"{bad} tensors differ -> {'publishing' if keep else 'not better, kept the earlier one'}")
        if keep:
            publish_payload(art / "payload-0000.qkf")
            published.update(score=sc, bytes=size, r=point["r"], sigma=point["sigma"], label=label, alpha=point["alpha"],
                             stage=point.get("stage"), est=point.get("bytes"))
        shutil.rmtree(art, ignore_errors=True)
        return keep

    def state_at(alpha):
        _, kept = sep.round_all(student, tp, pl, alpha, keep=True)
        return sep.attach_fill({n: dict(p2=kept[n].cpu(), row=sep.row_steps(pl, n, alpha).cpu(), col=pl.b[n].cpu()) for n in kept})

    # ---- R2 ----------------------------------------------------------------------------------------------------------
    t0 = time.time()
    pts = []
    win = float(_env("SEP_R2_SHARE", "0.4")) * max(0.0, remaining() - r4_need[0])
    sep.search_flow(measure, float(_env("SEP_FIRST_FACTOR", "0.5")) * alpha0, T, time.time() + win, log=log,
                    max_evals=int(_env("SEP_EVALS", "10")), pts=pts, label="R2")
    secs["R2"] = time.time() - t0
    n_r2 = len(pts)
    best = min(pts, key=lambda p: p["score"])
    log(f"sep R2: {len(pts)} evals in {secs['R2']:.0f} s; best alpha {best['alpha']:.5g}: r {best['r']:.4f}, {best['bytes'] / 1e6:.1f} MB, "
        f"expected S {math.exp(best['score']) / 1e6 if math.isfinite(best['score']) else float('inf'):.1f} MB")
    pts, best = run_levers(lev, pl, pts, best, measure, last_v, T, remaining, r4_need, eval_times, secs, teacher, log)
    if _env("SEP_DRIFT_PROBE", "") and math.isfinite(best["r"]):  # WaterSIC pieces, measured at the best alpha
        from quantkit_c72 import drift as _drift

        a_ = best["alpha"]
        _, kept0 = sep.round_all(student, tp, pl, a_, keep=True)
        r_0, _ = r_sigma(student)
        fb_names = [n for n in kept0 if pl.owner.get(n)]
        bits_0 = sum(sep.code_bits(kept0[n]) for n in fb_names)
        budget, smp = int(_env("SEP_DRIFT_TOKENS", "262144")), []
        for j in random.Random(5).sample(range(len(examples)), len(examples)):
            if sum(int(x.numel()) for x in smp) >= budget:
                break
            smp.append(torch.as_tensor(examples[j][0], dtype=torch.long)[None])
        log(f"sep drift probe at {a_:.5g}: stock r {r_0:.4f}, feedback codes {bits_0 / 8e6:.1f} MB; {len(smp)} samples")
        for v in [x.strip() for x in _env("SEP_DRIFT_PROBE", "").split(",") if x.strip()]:
            try:
                sep.round_all(student, tp, pl, a_)
                o_ = _drift.drift_reround(student, teacher, tp, pl, a_, smp, residual="r" in v, drift=v[0] == "d", rescale="s" in v,
                                          actorder="a" in v, damp=float(_env("SEP_DRIFT_DAMP", "0.01")), log=log)
                r_v, _ = r_sigma(student)
                bits_v = sum(sep.code_bits(o_[n]["p2"]) if n in o_ else sep.code_bits(kept0[n]) for n in fb_names)
                log(f"sep drift probe {v}: r {r_v:.4f} (stock {r_0:.4f}, (r-1) x {(r_v - 1) / max(r_0 - 1, 1e-9):.3f}), "
                    f"feedback codes {bits_v / 8e6:.1f} MB ({100 * (bits_v / bits_0 - 1):+.2f}%)")
                del o_
            except Exception as e:
                log(f"sep drift probe {v} failed ({type(e).__name__}: {e})")
            empty_cache()
        sep.round_all(student, tp, pl, a_)
        del kept0
    if _env("SEP_EF_PROBE", "0") == "1" and math.isfinite(best["r"]):  # how much of the quality is the error feedback?
        for m_ in (1.0, 0.7, 0.5):
            on = measure(best["alpha"] * m_)
            sep.EF_OFF[0] = True
            try:
                off = measure(best["alpha"] * m_)
            finally:
                sep.EF_OFF[0] = False
            log(f"sep EF probe at {m_:.2f} x best alpha: with feedback r {on['r']:.4f} ({on['bytes'] / 1e6:.1f} MB), plain nearest r {off['r']:.4f} "
                f"({off['bytes'] / 1e6:.1f} MB); (r-1) ratio {(off['r'] - 1) / max(on['r'] - 1, 1e-9):.2f}")
    if math.isfinite(best["score"]) and remaining() > r4_need[0]:
        fin = state_at(best["alpha"])
        publish(best, fin, "R2")
        del fin
    else:
        log("sep R2: no point passes the cap (or no time to publish); nothing published from R2")

    # ---- R3 ----------------------------------------------------------------------------------------------------------
    t0 = time.time()
    target_r = best.get("aim", T.knee)
    if not big and sep.RSCALE > R3_FIXED_START_K and _env("SEP_POOL_AIM", "1") == "1":  # c74, see sep.pooled_sigma
        t_old = target_r
        target_r, s_pool = sep.stage3_aim(pts, T, t_old, seen_pts)
        log(f"sep R3 aim (c74): {t_old:.4f} -> {target_r:.4f} (pooled sigma {s_pool if s_pool is not None else float('nan'):.4f}, {len(seen_pts)} points)")
    t_eval = max(1.0, secs["R2"] / max(1, n_r2))  # seconds per evaluation (the first R2 search: the levers' time is their own)
    reserve = r4_need[0] + 6 * 1.2 * t_eval
    sec = max(0.0, remaining() - reserve)
    if _env("SEP_R3_SECONDS", ""):
        sec = min(sec, float(_env("SEP_R3_SECONDS", "0")))
    if sec <= float(_env("SEP_R3_MIN_S", "60")) or not math.isfinite(best["score"]):
        log(f"sep R3 skipped ({sec:.0f} s window)")
        return bool(published.get("label"))
    # SEP_R3_DDP=1 (opt-in, quantkit_c72.sep_ddp): R3 trains on two GPUs. The factors leave GPU 1 for host memory (R3 does
    # not use them; rounding moves them per batch), and rank 1 starts loading now, while the start is measured.
    from quantkit_c72 import sep_ddp

    u_home = [udev]
    if sep_ddp.wanted(cuda, default="1" if huge else "0"):
        for g_ in pl.groups.values():
            g_.U = g_.U.cpu()
        empty_cache()
        if cuda:
            log(f"sep R3 DDP: factors in host memory; GPU 1 holds {torch.cuda.memory_allocated(1) / 2**30:.1f} GiB of this process")
        _SECOND[0] = sep_ddp.start(task, int(_env("SN56_SEED", "0")), str(work / "ddp"), not cuda, log)
        if _SECOND[0] is not None:
            u_home[0] = torch.device("cpu")
    a3 = sep.coarse_alpha(pts, best, target_r)
    mult = initial_multiplier(_cfg_of(task), big, rscale)
    if mult:
        log(f"sep R3 explicit start multiplier {mult}")
    # p57 (12-13, 12-21 rule): at small budgets (rule scale k <= R3_FIXED_START_K, i.e. b <= 0.01) start R3 at the fixed
    # 1.175 x multiple instead of the anchored start. At b=0 the anchored aim sits ~0.001 from the knee, so the start was
    # either the R2 best itself (B0a qmathz 1.000x: R3 gained nothing, 925 MB) or far too coarse (P56c vtQRz 1.976x: R3 sigma
    # 0.009, never publishable, R2 fallback 884 MB -> true S 998). The old fixed 1.175x landed 873 MB at r 1.0010 (true 928).
    # k = 1 (b = 0.04, every ratio task) never enters this branch: bit-identical to p56g.
    if not mult and not big and sep.RSCALE <= R3_FIXED_START_K:
        mult = "1.175"
        log(f"sep R3 start (p57): rule scale k {sep.RSCALE:g} <= {R3_FIXED_START_K:g} -> fixed {mult} x the best (no anchoring)")
    auto = _env("SEP_R3_AUTO", "0") == "1" and not mult
    if not auto:  # 1.175 x the best searched alpha: R1 (H100, exact inputs) validator S 509.9 MB at r 1.0411 vs 1.10 x 522.4 MB at r 1.0345
        a3 = best["alpha"] * float(mult or "1.175")
    # Anchored start (SEP_R3_START_D, 1.5B default 0.014; off for big models and with an explicit multiple): the R2 best
    # alpha is noisy (boss 9ba1: best r 1.0238 one run, 1.0296 another), so a fixed multiple of it starts R3 at a noisy r
    # (1.0353 vs 1.0531; S 456.2 vs 445.9 MB). Instead the untrained r is measured at a few multiples, ln(r - 1) is fitted
    # against ln(alpha) over those and the R2 points, and R3 starts where the fit puts r at the aim + D (the step training
    # recovers ~0.009-0.017 on the 1.5B rehearsals), within SEP_R3_START_LO..HI x the best.
    anchored = False
    fit_p = [float(_env("SEP_LAND_P", "2.0"))]  # d ln(r - 1) / d ln(alpha): the anchored fit's slope when it runs
    # R3 starts from the sequential drift + residual re-rounding (quantkit_c72.drift). Default "auto" = on for model_type llama
    # (12-03: Llama-3.2-1B tR1 -12.8 %, fR 373.9 -> 355.4 MB, TinyLlama fA 282.8 MB); off elsewhere (Qwen2.5 t26a8 491.8 vs 479.8).
    _dm = _env("SEP_DRIFT", "auto")
    if _dm == "auto":
        try:
            _cf = json.loads((Path(task.model_dir) / "config.json").read_text())
        except (OSError, ValueError):
            _cf = {}
        # SmolLM/SmolLM2 (llama type, vocab 49152) is excluded (vocab 49152, fF 49153): fF 611.0 MB off vs 656.9 MB on (12-03).
        # SEP_DRIFT_TYPES: model_types with drift on (12-05: the latent-R3 retest of non-llama types decides this list)
        _dt = {x.strip() for x in _env("SEP_DRIFT_TYPES", "llama").split(",") if x.strip()}
        _smol = _cf.get("model_type") == "llama" and 49152 <= int(_cf.get("vocab_size") or 0) <= 49280
        _dm = "1" if _cf.get("model_type") in _dt and not _smol else "0"
    drift_on = _dm == "1"
    # Latent R3 (SEP_LATENT=1) recovers far more than the step-only R3 (11-30 R1 winner, all weights as latents, KL only:
    # GPTQ r 1.149 -> 1.042 in 31M tokens, i.e. kept ~0.28 of the excess): start where the prior keep fraction
    # SEP_LAND_K0 lands on the aim, and let the landing (land_check) correct the prior with the measured recovery.
    # default ON below SEP_BIG_PARAMS (land2_r1130 12-04: latent 5e-3, no landing, 322.2 MB at r 1.0302 vs step-only
    # 355.4 MB; 11-30 R1 #1 339.8 MB). Off for big models (8B latent OOM'd on 80 GB).
    _lat_default = _env("SEP_LATENT", "0" if big else "1") == "1"
    if _lat_default and not _env("SEP_R3_START_D", ""):
        # the prior keep 0.30 aims the start at r ~1.124 BEFORE the drift re-round, which takes ~0.75 of the excess off
        # (r1130: 1.0996 -> 1.0743; 4 runs from ~1.07-1.075 landed at cal 1.033-1.043, 320.5-322.7 MB). Without drift
        # (Qwen, SmolLM, ...) nothing takes that off: p21_t26a8 started at 1.1097 and crawled (1.0958 at step 170), so
        # with drift 0.25 (k25_r1130 12-05: 1.767x, post-drift start 1.0918 -> cal 1.0354, 303.0 MB vs 0.30's 321.1 MB).
        # aim finer there: p21_t26a8 (Qwen2.5 real 11-23) kept 0.69 of the excess (1.1097 -> 1.0761 at step 1174 of ~1200)
        # vs ~0.46 on Llama r1130, so keep prior 0.65 (start ~1.06 -> end ~1.041 cal; cal reads ~0.007 high on r1130).
        _k0 = float(_env("SEP_LAND_K0", str(_k0_default(_cfg_of(task), drift_on))))
        os.environ["SEP_R3_START_D"] = f"{max(0.0, (target_r - 1.0) * (1.0 / _k0 - 1.0)):.5f}"
        os.environ.setdefault("SEP_R3_START_HI", "3.0")
        # land1_r1130: the default grid (1.10-1.325x) put the fit 2.3x out of its range, and drift then moved the start
        # x1.25 more (2.88x, r 1.266): measure the coarse range itself, and keep the drift start (its move assumes the
        # step-only R3's small recovery)
        os.environ.setdefault("SEP_R3_START_GRID", "1.3,1.6,2.0,2.5")
        os.environ.setdefault("SEP_DRIFT_KAP_HI", "0")  # 0.3 < kap < 0: the start move never runs (no wasted re-round)
    d_start = _env("SEP_R3_START_D", repr((0.008 if big else 0.014) * sep.RSCALE))
    if not auto and not mult and d_start and math.isfinite(best["r"]):
        try:
            for g_ in pl.groups.values():
                g_.U = g_.U.to(u_home[0])
            student.eval()
            t_g = time.time()
            grid = [float(x) for x in _env("SEP_R3_START_GRID", "1.10,1.175,1.25,1.325").split(",") if x.strip()]
            got = [measure(best["alpha"] * m_) for m_ in grid]
            fit_pts = [(math.log(q["alpha"]), math.log(q["r"] - 1.0)) for q in got + [p for p in pts if p.get("stage") == "R2"]
                       if math.isfinite(q["r"]) and q["r"] > 1.0 + 0.0005 * sep.RSCALE]
            n_f = len(fit_pts)
            mx = sum(x for x, _ in fit_pts) / n_f
            my = sum(y for _, y in fit_pts) / n_f
            sxx = sum((x - mx) ** 2 for x, _ in fit_pts)
            p_f = sum((x - mx) * (y - my) for x, y in fit_pts) / sxx if sxx > 0 else float("nan")
            r_s = target_r + float(d_start)
            if r_s <= 1.0 + 1e-9:  # p58e: b=0 aims under the knee have no log(r - 1) anchor (was "math domain error")
                raise ValueError(f"aim + D {r_s:.5f} <= 1: no anchored start at this rule")
            # Start cap (latent): every R3 that started at r <= 1.092 after the drift landed (11 runs: Llama r1130 x6, pR, pA,
            # pC, pF, t26a8 1.047); every start >= 1.110 missed (t26a8 1.1097, land1 1.266, fD MiniCPM 1.124, which also
            # trains at half the tok/s). The drift takes ~0.63-0.74 of the excess off, so the pre-drift aim is capped at
            # SEP_R3_START_RMAX (1.09 without drift). With drift it is OFF by default: every Llama aim is 1.135-1.158, so a
            # 1.125 cap binds the best measured setting (k25_r1130 303 MB), and on fD (keeps 0.61 of the excess) it moved the
            # post-drift start only 1.124 -> 1.095, still too coarse to land: a cap cannot separate the two families.
            if _lat_default:
                r_cap = float(_env("SEP_R3_START_RMAX", "9" if drift_on else repr(1.0 + 0.09 * sep.RSCALE)))
                if r_s > r_cap:
                    log(f"sep R3 start: aim {r_s:.4f} capped at {r_cap:.4f}")
                    r_s = r_cap
            lo, hi = r3_start_lo(big, sep.RSCALE), float(_env("SEP_R3_START_HI", "1.40"))  # p58d: < 1 at b = 0 (big)
            if math.isfinite(p_f) and p_f > 0:
                fit_p[0] = p_f
                a_f = math.exp(mx + (math.log(r_s - 1.0) - my) / p_f)
                a3 = min(max(a_f, lo * best["alpha"]), hi * best["alpha"])
                anchored = True
            log(f"sep R3 anchored start ({time.time() - t_g:.0f} s): "
                + ", ".join(f"{q['alpha'] / best['alpha']:.3f}x r {q['r']:.4f}" for q in got)
                + f"; fit p {p_f:.2f} over {n_f} points; aim {target_r:.4f} + {float(d_start):.4f} -> {a3 / best['alpha']:.3f} x the best")
        except Exception as e:  # never lose the run to the anchoring: keep the fixed multiple
            log(f"sep R3 anchored start failed ({type(e).__name__}: {e}); {a3 / best['alpha']:.3f} x the best")
        sec = max(0.0, min(sec, remaining() - reserve))  # the measurements came out of the window
    curves = sep.r3_curves([p for p in pts if p.get("stage") == "R2"], best["alpha"])
    corr = published["bytes"] / best["bytes"] if published.get("bytes") and published.get("alpha") == best["alpha"] else 1.0
    if auto:
        g = sep.r3_choose(curves[0], curves[1], curves[2], sep.r3_share(sep.R3_PRIOR_SHARE, sep.R3_PRIOR_T, sec), T,
                          0.7 * best["alpha"], 2.5 * best["alpha"], bytes_corr=corr)
        if g:
            a3 = g[0]
        log(f"sep R3 auto: first guess {a3:.4e} ({a3 / best['alpha']:.3f} x the best)"
            + (f", predicted r {g[1]:.4f} at {g[2] / 1e6:.1f} MB" if g else ", nothing passes with the prior: the flow's alpha"))

    v_start = [None]
    latent = _lat_default  # R3 trains the codes too (sep.SepLatent)
    lat_lr = float(_env("SEP_LAT_LR", "5e-3"))  # in code units per step (land2_r1130: 5e-3 reached r 1.034 from 1.074)

    drift_smp, drift_moved = [], [None]
    if drift_on:
        _b = int(_env("SEP_DRIFT_TOKENS", "262144"))
        for j in random.Random(5).sample(range(len(examples)), len(examples)):
            if sum(int(x.numel()) for x in drift_smp) >= _b:
                break
            drift_smp.append(torch.as_tensor(examples[j][0], dtype=torch.long)[None])

    def drift_codes(alpha, kept_):
        from quantkit_c72 import drift as _drift

        o_ = _drift.drift_reround(student, teacher, tp, pl, alpha, drift_smp, residual=_env("SEP_DRIFT_RES", "1") == "1", drift=True,
                                  rescale=False, damp=float(_env("SEP_DRIFT_DAMP", "0.01")), log=log)
        for n_, v_ in o_.items():
            kept_[n_] = v_["p2"]
        del o_
        empty_cache()

    def setup_codes(alpha):
        for g_ in pl.groups.values():
            g_.U = g_.U.to(u_home[0])
        _, kept_ = sep.round_all(student, tp, pl, alpha, keep=True)
        if drift_on:
            try:
                r_0, _ = r_sigma(student)
                drift_codes(alpha, kept_)
                r_1, _ = r_sigma(student)
                kap = (r_1 - 1.0) / max(r_0 - 1.0, 1e-9)
                log(f"sep drift at {alpha:.5g}: r {r_0:.4f} -> {r_1:.4f} ((r-1) x {kap:.3f})")
                # the start was placed on the stock curve: move it coarser by the measured gain (ln(r-1) ~ p ln alpha)
                if _env("SEP_DRIFT_ADJUST", "1") == "1" and 0.3 < kap < float(_env("SEP_DRIFT_KAP_HI", "0.97")):  # KAP_HI: tests only
                    a_new = alpha * min(float(_env("SEP_DRIFT_ADJ_MAX", "1.25")), kap ** (-1.0 / float(_env("SEP_DRIFT_P", "1.8"))))
                    _, kept_ = sep.round_all(student, tp, pl, a_new, keep=True)
                    drift_codes(a_new, kept_)
                    log(f"sep drift: start moved {alpha:.5g} -> {a_new:.5g} (x{a_new / alpha:.3f})")
                    # SEP_DRIFT_BACKOFF (default on): the move aims to keep the pre-drift r (r_0); when the drifted codes at
                    # a_new land above r_0 + tol, R3 cannot recover (p10_pR: r_0 1.0552, moved start 1.0632, R3 never got
                    # under the R2 file -> 375.8 MB vs p6_pR 311.2 MB, same code). Retry once at the geometric midpoint.
                    if _env("SEP_DRIFT_BACKOFF", "1") == "1":
                        r_2, _ = r_sigma(student)
                        tol = float(_env("SEP_DRIFT_BACKOFF_TOL", "0.003")) * sep.RSCALE
                        if r_2 > r_0 + tol:
                            a_mid = alpha * math.sqrt(a_new / alpha)
                            _, kept_ = sep.round_all(student, tp, pl, a_mid, keep=True)
                            drift_codes(a_mid, kept_)
                            log(f"sep drift backoff: r {r_2:.4f} at {a_new:.5g} > {r_0:.4f} + {tol:g}; start {a_new:.5g} -> {a_mid:.5g} "
                                f"(x{a_mid / alpha:.3f} of the drift alpha)")
                            a_new = a_mid
                        else:
                            log(f"sep drift backoff: r {r_2:.4f} at {a_new:.5g} within {r_0:.4f} + {tol:g}: keep the move")
                    alpha = a_new
                    drift_moved[0] = a_new  # the caller's a3 follows (fin_now, the embedding steps, the ladder use it)
            except Exception as e:  # never lose R3 to the re-rounding: the stock codes
                log(f"sep drift failed ({type(e).__name__}: {e}); stock codes")
                _, kept_ = sep.round_all(student, tp, pl, alpha, keep=True)
        r_s, s_s = r_sigma(student)
        v_start[0] = last_v[0]
        b_s = ratio * (sum(sep.priced_bits(n, sep.code_bits(kept_[n])) for n in kept_) + sum(8 * 2 * (pl.a[n].numel() + pl.b[n].numel()) for n in pl.a)) / 8 + raw_bytes
        ql_ = (sep.wrap_latent(student, kept_, pl, alpha, tp) if latent else sep.wrap_pv(student, kept_, pl, alpha, tp) if pv_on
               else sep.wrap_steps(student, kept_, pl, alpha))
        if udev == dev:  # one GPU: the factors wait in host memory while the steps train (a second GPU keeps them)
            for g_ in pl.groups.values():
                g_.U = g_.U.cpu()
        empty_cache()
        return kept_, r_s, s_s, b_s, ql_

    def pick_start(a_c, share, tag):
        k = int(_env("SEP_R3_TRIES", "5"))
        spread = float(_env("SEP_R3_SPREAD", "0.03"))
        if k <= 1:
            return a_c
        for g_ in pl.groups.values():
            g_.U = g_.U.to(u_home[0])
        student.eval()
        res = []
        for j in range(k):
            a = a_c * (1.0 + spread * (2.0 * j / (k - 1) - 1.0))
            m_ = measure(a)
            rp = 1.0 + (m_["r"] - 1.0) * (1.0 - share)
            res.append((sep.score(m_["bytes"] * corr, rp, math.hypot(m_["sigma"], sep.R3_PRED_ERR), T), a, m_["r"]))
        best_ = min(res)
        log(f"sep R3 start tries ({tag}): " + ", ".join(f"{a / best['alpha']:.3f}x r {r:.4f}" for _, a, r in sorted(res, key=lambda x: x[1]))
            + (f" -> {best_[1]:.4e}" if math.isfinite(best_[0]) else " -> none passes: the centre"))
        return best_[1] if math.isfinite(best_[0]) else a_c

    if auto:
        a3 = pick_start(a3, sep.r3_share(sep.R3_PRIOR_SHARE, sep.R3_PRIOR_T, sec), "prior")
    # latent R3 lands in place (land_check) instead of the ladder's restarts
    ladder = dict(on=_env("SEP_LADDER", "0" if latent else "1") == "1" and not auto, cands=[], evs=[], steps=0, max=int(_env("SEP_LADDER_MAX", "2")),
                  force=_env("SEP_LADDER_FORCE", "0") == "1")
    if ladder["on"]:  # the untrained points of the restart candidates, measured once while the student is plain
        for g_ in pl.groups.values():
            g_.U = g_.U.to(dev if _SECOND[0] is None else u_home[0])
        student.eval()
        t_c = time.time()
        # Candidates: the fixed grid (x the best alpha) above the start, plus SEP_LADDER_REL x the START alpha, so a start
        # near the grid's top still has coarser restarts (tR1 12-03: start 1.48x, grid top 1.50x, R3 took r 1.048 -> 0.932
        # and the 0.09 of r was never spent: best candidate 1.013x the current).
        alphas = {round(best["alpha"] * float(x), 12) for x in _env("SEP_LADDER_MULTS", "1.25,1.325,1.40,1.50").split(",") if x.strip()}
        alphas |= {round(a3 * float(x), 12) for x in _env("SEP_LADDER_REL", "1.15,1.35").split(",") if x.strip()}
        for a_ in sorted(alphas):
            if a_ > a3 * 1.01:
                ladder["cands"].append(measure(a_))
        # finer restart points for the rescue (sep.rescue_choose): real inputs recover little in R3
        if _env("SEP_RESCUE", "1") == "1":
            ladder["fine"] = [measure(a3 * float(x)) for x in _env("SEP_RESCUE_MULTS", "0.90,0.95").split(",") if x.strip()]
        log(f"sep R3 ladder candidates ({time.time() - t_c:.0f} s): "
            + (", ".join(f"{c['alpha'] / best['alpha']:.3f}x r {c['r']:.4f} {c['bytes'] * corr / 1e6:.1f} MB" for c in ladder["cands"]) or "none"))
        log("sep R3 rescue candidates: " + (", ".join(f"{c['alpha'] / best['alpha']:.3f}x r {c['r']:.4f} {c['bytes'] * corr / 1e6:.1f} MB" for c in ladder.get("fine", [])) or "none"))
        ladder["on"] = bool(ladder["cands"]) or bool(ladder.get("fine"))
    kept, r_start, s_start, bytes3, ql = setup_codes(a3)
    if drift_moved[0]:
        a3, drift_moved[0] = drift_moved[0], None
    r3_ours = _env("SEP_R3_MODE", "ours") == "ours"
    train_tok = sum(len(e[0]) for e in examples)
    if r3_ours:
        # Latent R3: 8192-token micro-batches x 4 (the same 32k tokens per step as 4096 x 8, half the launches per token).
        # 12-05 benches: gemma3 1B 147 vs 116 steps in the same window (host-bound), Llama 1B equal (GPU-bound).
        bt = int(_env("SEP_BATCH", "0")) or (8192 if latent else 2048)
        max_steps = 10**9
        sep.MULT_LIMIT = (0.8, 1.25)
        os.environ.setdefault("SN56_CE_TEACHER_NLL", "8")
    else:
        cfg_m = student.config
        free = torch.cuda.mem_get_info(dev)[0] if cuda else 8 * 2**30
        per_tok = 16 * cfg_m.vocab_size + 48 * cfg_m.hidden_size * cfg_m.num_hidden_layers
        bt = int(_env("SEP_BATCH", "0")) or int(min(16384, max(1024, 0.4 * free / per_tok)))
        max_steps = max(1, int(4 * train_tok / bt))
    if _env("SEP_R3_MAX_STEPS", ""):
        max_steps = int(_env("SEP_R3_MAX_STEPS", "0"))

    # Early-rise LR guard (SEP_LR_GUARD): on the families whose latent R3 recovers least (pE Qwen2 published winner: start
    # 1.0339 -> 1.048 in 100 steps, ended 1.042 and fell back to R2; t26a8, pF SmolLM, fD MiniCPM likewise) calibration r
    # RISES over the first readings, while on every family that lands well (Llama r1130/pR/pA, Sheared pC, OLMo, Qwen3
    # fG, gemma3 g3ft) it falls from the first reading. When the mean of the last two readings in the first
    # SEP_LR_GUARD_UNTIL of the window exceeds the start r + SEP_LR_GUARD_D, every lr is scaled by SEP_LR_GUARD_GAIN, once.
    lr_gain = [1.0]
    lrg = dict(on=latent and _env("SEP_LR_GUARD", "1") == "1", fired=False, d=float(_env("SEP_LR_GUARD_D", "0.004")) * sep.RSCALE,
               gain=float(_env("SEP_LR_GUARD_GAIN", "0.4")), until=float(_env("SEP_LR_GUARD_UNTIL", "0.35")))
    if lrg["on"] and b0_guard_off(_cfg_of(task), big, rscale, base.n_params()):
        lrg["on"] = False
        log(f"sep lr guard off (c77): llama {base.n_params() / 1e9:.2f} B params at b=0 on the explicit start")

    def lr_guard(r):
        f = (time.time() - t_r3[0]) / max(sec, 1.0)
        if f > lrg["until"]:
            lrg["on"] = False
            return
        pts = [v for _, v in curve[1:]]
        if len(pts) >= 2 and (pts[-1] + pts[-2]) / 2 > r_start + lrg["d"]:
            lr_gain[0] = lrg["gain"]
            lrg["fired"], lrg["on"] = True, False
            log(f"sep lr guard: r {pts[-2]:.4f}, {pts[-1]:.4f} above the start {r_start:.4f} + {lrg['d']:g} at {f:.0%} of the window: lr x {lrg['gain']:g}")

    def r3_cfg(seconds, steps=10**9):
        common = dict(lr_gain=lr_gain, seconds=seconds, max_steps=steps, lr=lat_lr if latent else 1e-4, lr_scale_mult=lev["lr_mult"] * (1e-4 / lat_lr if latent else 1.0),
                      compile_layers=cuda, fused=not latent,
                      batch_tokens=bt, accum=int(_env("SEP_ACCUM", str(max(1, 32768 // bt)) if latent else "1")), train_vocab=False,
                      # latent: KL only (the 11-30 R1 winner: ce_weight 0; its R2 run with CE 0.5 overfit: best calibration, worst test)
                      train_bias=_env("SEP_TRAIN_RAW", "0") == "1", ce_weight=float(_env("SEP_CE", "0" if huge or latent else "0.2")))
        if r3_ours:
            return QATConfig(**common, lr_rest=float(_env("SEP_LR_REST", "0")), warmup=0.02, floor=float(_env("SEP_LR_FLOOR", ("0.02" if big else _lr_floor_default(_cfg_of(task))))), betas=(0.9, 0.98), clip=1.0,  # > 0: the norm gains train too (stored raw anyway: zero bytes)
                             prompt_kl=float(_env("SN56_PKL", "0.3")))
        return QATConfig(**common, lr_rest=float(_env("SEP_LR_REST", "0")), warmup=0.0, floor=1.0, betas=(0.9, 0.999), clip=1e9,
                         prompt_kl=float(_env("SN56_PKL", "0")))

    log(f"sep R3 lr: cosine floor {float(_env('SEP_LR_FLOOR', ("0.02" if big else _lr_floor_default(_cfg_of(task))))):g} x peak (qwen LFK {'on' if _qwen_lfk(_cfg_of(task)) and not big else 'off'}) (SEP_LR_FLOOR; 12-04 fixed track: 0.10-0.25 beat 0.02)" if r3_ours else "sep R3 lr: flow settings (flat)")
    log(f"sep R3: alpha {a3:.5g} ({a3 / best['alpha']:.3f} x the best, {'auto' if auto else 'anchored' if anchored else 'fixed multiple'}), start r {r_start:.4f}, "
        f"about {bytes3 / 1e6:.1f} MB; {len(ql)} matrices, {sec:.0f} s window, batches of {bt} tokens, "
        f"{'ours' if r3_ours else 'the flow'} settings")
    curve = [(0.0, r_start)]
    sdir = work / (f"steps_{a3:.6e}" + ("_ours" if r3_ours else ""))
    probe = dict(on=auto, t=min(450.0, max(120.0, 0.125 * sec)), done=False, switch=None, pts=[])
    t_train0 = [time.time()]
    t_r3 = [time.time()]  # the start of the first R3 training (the window counts from here across restarts)
    ck_every = int(_env("SEP_CKPT_EVERY", "500"))
    eval_every = float(_env("SEP_EVAL_EVERY", "300" if big else "120"))
    mid_publish = _env("SEP_R3_PUBLISH", "1") == "1"
    nxt = [time.time() + eval_every]
    n_step = [0]

    def lat_bytes():
        """Latent mode: the size estimate of the CURRENT codes (they move), as setup_codes computes it at the start."""
        with torch.no_grad():
            bits = (sum(sep.priced_bits(n, sep.code_bits(q.p2)) for n, q in ql.items())
                    + sum(sep.priced_bits(n, sep.code_bits(kept[n])) for n in kept if n not in ql))
        return ratio * (bits + sum(8 * 2 * (pl.a[n].numel() + pl.b[n].numel()) for n in pl.a)) / 8 + raw_bytes

    def fin_now():
        with torch.no_grad():
            f = {n: dict(p2=q.p2.cpu(), row=q.steps()[0].cpu(), col=q.steps()[1].cpu()) for n, q in ql.items()}
            for n in kept:  # the coded matrices not step-trained (embedding, untied head) at their rounding steps
                if n not in f:
                    f[n] = dict(p2=kept[n].cpu(), row=sep.row_steps(pl, n, a3).cpu(), col=pl.b[n].cpu())
        return sep.attach_fill(f)

    def paired_se():
        """SE of r_start - r over the calibration rows (paired: the same rows at the start and now)."""
        st_ = sum(t_rows)
        if v_start[0] is None or last_v[0] is None:
            return 0.0
        dd = [a - b for a, b in zip(v_start[0], last_v[0])]
        dr = sum(dd) / st_
        return math.sqrt(sum((d - dr * t) ** 2 for d, t in zip(dd, t_rows))) / st_

    def ladder_check(r, sg):
        """After an evaluation (and its publish): restart at a coarser candidate? Sets probe["switch"]. Noise-aware: the
        trained r is the mean of the last SEP_LADDER_AVG evaluations at this alpha (t9ba1 H100 at 1.10 x read 1.0266,
        1.0253, 1.0324, 1.0386, ..., 1.0276: eval-to-eval jumps of ~0.006 on its 309 rows) and their spread joins the
        prediction error; no decision before SEP_LADDER_MIN_EVALS evaluations."""
        ladder["evs"].append(r)
        if not ladder["on"] or ladder["steps"] >= ladder["max"]:
            return False
        evs = ladder["evs"][-int(_env("SEP_LADDER_AVG", "3")):]
        if len(ladder["evs"]) < int(_env("SEP_LADDER_MIN_EVALS", "2")) and not ladder["force"]:
            return False
        r = sum(evs) / len(evs)
        spread = math.sqrt(sum((x - r) ** 2 for x in evs) / (len(evs) - 1)) if len(evs) > 1 else 0.0
        el = time.time() - t_train0[0]
        t_left = min(sec - (time.time() - t_r3[0]), remaining() - reserve) - 3.0 * t_eval  # the restart's setup
        banked = published.get("label", "").startswith("R3") and published.get("alpha") == a3
        if ladder["force"]:  # tests / GPU smoke: the coarsest candidate once the state is banked
            cs = [c for c in ladder["cands"] if c["alpha"] > a3 * 1.01]
            a_new, why = (cs[-1]["alpha"] if cs and banked and t_left > 0 else None), "forced"
        else:
            a_new, r_p, sc_p, why = sep.ladder_choose(r_start, r, paired_se(), el, t_left, ladder["cands"], banked, published["score"],
                                                      bytes3, sg, a3, T, corr=corr, safety=float(_env("SEP_LADDER_SAFETY", str(sep.LADDER_SAFETY))),
                                                      exp=float(_env("SEP_LADDER_EXP", str(sep.LADDER_EXP))),
                                                      min_gain=float(_env("SEP_LADDER_MIN_GAIN", "0.01")),
                                                      min_left=float(_env("SEP_LADDER_MIN_LEFT", "900")),
                                                      pred_err=math.hypot(sep.R3_PRED_ERR, spread))
        if a_new is None and not banked and not ladder["force"] and ladder.get("fine"):
            a_r, _, _, why_r = sep.rescue_choose(r_start, r, el, t_left, ladder["fine"], published["score"], bytes3, sg, a3, T, corr=corr,
                                                 safety=float(_env("SEP_LADDER_SAFETY", str(sep.LADDER_SAFETY))),
                                                 exp=float(_env("SEP_LADDER_EXP", str(sep.LADDER_EXP))),
                                                 min_gain=float(_env("SEP_LADDER_MIN_GAIN", "0.01")),
                                                 min_left=float(_env("SEP_LADDER_MIN_LEFT", "900")),
                                                 pred_err=math.hypot(sep.R3_PRED_ERR, spread))
            why = f"{why}; {why_r}"
            if a_r:
                a_new = a_r
                ladder["fine"] = [c for c in ladder["fine"] if c["alpha"] < a_r * 0.99]
        log(f"sep R3 ladder at {el:.0f} s of {a3 / best['alpha']:.3f}x: mean r {r:.4f} of {len(evs)} evals (spread {spread:.4f}); {why}"
            + (f" -> restart at {a_new / best['alpha']:.3f}x" if a_new else " -> stay"))
        if a_new:
            ladder["steps"] += 1
            ladder["evs"] = []
            probe["switch"], probe["share"] = a_new, None
            return True
        return False

    def probe_check():
        probe["done"] = True
        student.eval()
        r_p, sg_p = r_sigma(student)
        student.train()
        el = time.time() - t_train0[0]
        sh_p = max(0.0, (r_start - r_p) / max(r_start - 1.0, 1e-6))
        se = paired_se()
        if r_start - r_p < 2.0 * se or sh_p <= 0:
            log(f"sep R3 probe at {el:.0f} s: r {r_start:.4f} -> {r_p:.4f}, drop < 2 x paired SE {se:.4f}")
            if 2 * el <= 0.55 * sec:
                probe["t"], probe["done"] = 2 * el, False
            return False
        probe["pts"].append((el, sh_p))
        f_sh, f_t, f_e = sep.r3_share_fit(list(probe["pts"]))
        if len(probe["pts"]) < 2 and 2 * el <= 0.55 * sec:
            log(f"sep R3 probe at {el:.0f} s: r {r_start:.4f} -> {r_p:.4f}, share {sh_p:.3f}; a second point at {2 * el:.0f} s")
            probe["t"], probe["done"] = 2 * el, False
            return False
        sgm = sg_p / max(curves[2](a3), 1e-6)
        err = sep.R3_PRED_ERR * max(1.0, math.sqrt(sec / max(el, 1.0) / 4.0))
        b_fit = corr * bytes3 / max(curves[1](a3), 1.0)
        sh_keep = sep.r3_share(f_sh, f_t, sec, f_e)
        r_keep = 1.0 + (r_start - 1.0) * (1.0 - sh_keep)
        sc_keep = sep.score(bytes3 * corr, r_keep, math.hypot(sg_p, err), T)
        rem = sec - el - 90.0
        sw = sep.r3_choose(curves[0], curves[1], curves[2], sep.r3_share(f_sh, f_t, rem, f_e), T, 0.7 * best["alpha"], 2.5 * best["alpha"],
                           sigma_mult=sgm, bytes_corr=b_fit, pred_err=err) if rem > 0.25 * sec else None
        fmt = lambda x: f"{math.exp(x) / 1e6:.1f} MB" if math.isfinite(x) else "fails"  # noqa: E731
        log(f"sep R3 probe at {el:.0f} s: r {r_start:.4f} -> {r_p:.4f}, share {sh_p:.3f}; keep: predicted r {r_keep:.4f}, S {fmt(sc_keep)}"
            + (f"; best restart {sw[0]:.4e} ({sw[0] / best['alpha']:.3f} x): r {sw[1]:.4f}, S {fmt(sw[3])}" if sw else "; no restart fits"))
        if sw and sw[3] < sc_keep - 0.005 and abs(math.log(sw[0] / a3)) > 0.03:
            probe["switch"], probe["share"] = sw[0], sep.r3_share(f_sh, f_t, rem, f_e)
            log(f"sep R3 probe: switching to {sw[0]:.4e}")
            return True
        return False

    publish_avg = max(1, int(_env("SEP_PUBLISH_AVG", "3")))

    def smooth_r():
        """Mean calibration r of the last publish_avg readings at the current alpha (curve[0] is the untrained start)."""
        rs = [v for _, v in curve[1:]][-publish_avg:]
        return sum(rs) / len(rs) if rs else curve[0][1]

    pv = dict(every=int(_env("SEP_PV_EVERY", "100")), kappa=float(_env("SEP_PV_KAPPA", "0.5")), rho=float(_env("SEP_PV_RHO", "0.002")),
              lam=float(_env("SEP_PV_LAM", "0")), sparse=float(_env("SEP_PV_SPARSE", "0")), acc=0, rej=0, moved=0)

    def gate_r():
        v = gcb.losses(student)
        return sum(v) / sum(t_gate)

    def pv_round():
        student.eval()
        t_p = time.time()
        with torch.no_grad():
            r0 = gate_r()
            rer = _env("SEP_PV_MODE", "reround") == "reround"
            if rer:
                k = sep.pv_reround(ql, pl, pv["kappa"], sparse=pv["sparse"], max_move=float(_env("SEP_PV_MAX_MOVE", "1")))
            else:
                k = sep.pv_propose(ql, pv["kappa"], pv["rho"], pv["lam"])
            r1 = gate_r() if k else r0
            ok = k > 0 and r1 < r0
            if ok:
                pv["acc"] += 1
                pv["moved"] += k if rer else k / (sum(q.p2.numel() for q in ql.values()) / 8)
                if rer and pv["sparse"] > 0:
                    pv["sparse"] = min(pv["sparse"] * 1.25, 0.05)
                elif rer:
                    pv["kappa"] = min(pv["kappa"] * 1.2, float(_env("SEP_PV_KAPPA_MAX", "2.0")))
                else:
                    pv["rho"] = min(pv["rho"] * 1.25, float(_env("SEP_PV_RHO_MAX", "0.02")))
            else:
                for q in ql.values():
                    q.revert()
                pv["rej"] += 1
                if rer and pv["sparse"] > 0:
                    pv["sparse"] = max(pv["sparse"] * 0.5, 1e-6)
                elif rer:
                    pv["kappa"] = max(pv["kappa"] * 0.7, 0.02)
                else:
                    pv["rho"] = max(pv["rho"] * 0.5, 1e-5)
            for q in ql.values():
                q.reset_grads()
        log(f"sep PV round {pv['acc'] + pv['rej']} at step {n_step[0]}: changed {k:.4g}, gate r {r0:.5f} -> {r1:.5f} "
            f"{'kept' if ok else 'reverted'}; kappa {pv['kappa']:.3g} rho {pv['rho']:.3g} sparse {pv['sparse']:.3g}; {pv['acc']} kept / {pv['rej']} reverted, "
            f"cumulative {pv['moved']:.2%} ({time.time() - t_p:.1f} s); largest move {sep.PV_STATS['dmax']:.1f} cells, most changed "
            f"{sep.PV_STATS['worst'][0]} ({sep.PV_STATS['worst'][1]} codes, up to {sep.PV_STATS['worst'][2]:.1f})")
        student.train()

    # Landing (SEP_LAND, latent R3 only; the 11-30 lesson: the R1 winner predicted its recovery once and was right on 1B,
    # then kept 0.80 of the excess on 7B where it recovered to r 1.004 and finished last; the R2/R3 winner re-aimed
    # after every block-AP round). At SEP_LAND_MARKS of the window: fit ln(r - 1) against ln(step) over the readings
    # so far, extrapolate to the window's last step, and move every latent matrix to row steps x m IN PLACE (rescale_rows:
    # the training is kept) with m = (aim excess / predicted excess)^(1 / p), p = the anchored fit's slope; |ln m| capped.
    land = dict(on=latent and _env("SEP_LAND", "0") == "1", k=0, m=1.0,
                marks=[float(x) for x in _env("SEP_LAND_MARKS", "0.30,0.55,0.75").split(",") if x.strip()],
                lo=float(_env("SEP_LAND_LO", "0.80")), hi=float(_env("SEP_LAND_HI", "1.40")), aim=float(_env("SEP_LAND_AIM", "0.0")))

    def land_check(r, sg):
        nonlocal bytes3
        if land["k"] >= len(land["marks"]):
            return r, sg
        el = time.time() - t_r3[0]
        f = el / max(sec, 1.0)
        if f < land["marks"][land["k"]]:
            return r, sg
        pts_ = [(s_, v_) for s_, v_ in curve[1:] if s_ > 0 and v_ > 1.0 + 0.0005 * sep.RSCALE]
        if len(pts_) < 3:
            return r, sg
        land["k"] += 1
        use = pts_[-6:]
        xs, ys = [math.log(s_) for s_, _ in use], [math.log(v_ - 1.0) for _, v_ in use]
        mx_, my_ = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx_ = sum((x - mx_) ** 2 for x in xs)
        slope = sum((x - mx_) * (y - my_) for x, y in zip(xs, ys)) / sxx_ if sxx_ > 0 else 0.0
        beta = min(max(-slope, 0.0), 1.5)
        e_now = sum(v_ for _, v_ in use[-2:]) / len(use[-2:]) - 1.0
        left = max(0.0, min(sec - el, remaining() - reserve))
        s_now = n_step[0]
        s_end = s_now * (1.0 + left / max(el - land.get("t_skip", 0.0), 1.0))
        e_pred = e_now * (s_end / max(s_now, 1)) ** (-beta)
        e_aim = target_r + land["aim"] - 1.0
        m = (e_aim / max(e_pred, 1e-6)) ** (1.0 / max(fit_p[0], 0.5))
        m = min(max(m, land["lo"]), land["hi"])
        head = (f"sep land {land['k']} at {el:.0f} s ({f:.0%} of the window, step {s_now}): r {e_now + 1:.4f}, decay beta {beta:.2f} "
                f"over {len(use)} readings, predicted end r {e_pred + 1:.4f} at step {s_end:.0f}, aim {e_aim + 1:.4f}")
        if abs(math.log(m)) < 0.02 or left < 0.15 * sec:
            log(head + f" -> stay (m {m:.3f}, {left:.0f} s left)")
            return r, sg
        am = land["m"] * m
        b_old = bytes3
        old_a = {n_: q_.a.clone() for n_, q_ in ql.items()}
        old_v = {n_: q_.weight.data.clone() for n_, q_ in ql.items()}
        t_rr = time.time()
        n_rr, n_pl = sep.reround_latent(ql, pl, a3 * am)
        # land1_r1130 12-04: a finer move (x0.80) read r 1.1182 -> 2.3534 at once, then trained back to 1.12 in ~100 steps:
        # the moved model as SERVED was wrong. Measure it with the decoder layers EAGER as well (compiled graphs may hold
        # stale state, as the drift hooks did), drop every compiled graph, and undo the move unless r behaves like the
        # R2 curve says it should (r - 1 ~ m^p).
        layers_ = list(student.model.layers)
        saved_ = [getattr(L_, "_compiled_call_impl", None) for L_ in layers_]
        for L_ in layers_:
            L_._compiled_call_impl = None
        try:
            r_e, _ = r_sigma(student)
        finally:
            for L_, c_ in zip(layers_, saved_):
                L_._compiled_call_impl = c_
        torch._dynamo.reset()
        r2_, sg2_ = r_sigma(student)
        e_exp = (r - 1.0) * m ** fit_p[0]
        ok = min(r_e, r2_) - 1.0 <= 1.5 * e_exp + 0.01 * sep.RSCALE
        if not ok:
            for n_, q_ in ql.items():
                q_.a.copy_(old_a[n_])
                q_.weight.data.copy_(old_v[n_])
                q_.cached = None
                q_._wq = None
            torch._dynamo.reset()
            r2_, sg2_ = r_sigma(student)
            log(head + f" -> steps x {m:.3f} REVERTED: moved r {r2_:.4f} (eager {r_e:.4f}) vs expected {1 + e_exp:.4f}; landing off")
            land["on"] = False
            return r2_, sg2_
        if r_e < r2_ - 0.01 * sep.RSCALE:
            log(f"sep land: compiled r {r2_:.4f} vs eager {r_e:.4f} after the move: the compiled layers stay off")
            for L_ in layers_:
                L_._compiled_call_impl = None
            r2_ = r_e
        land["m"] = am
        bytes3 = lat_bytes()
        curve.clear()
        curve.append((n_step[0], r2_))
        log(head + f" -> steps x {m:.3f} (total x {am:.3f} of the start): r {r:.4f} -> {r2_:.4f} (eager {r_e:.4f}, expected "
            f"{1 + e_exp:.4f}), about {b_old * corr / 1e6:.1f} -> {bytes3 * corr / 1e6:.1f} MB; {n_rr} groups re-rounded with error "
            f"feedback, {n_pl} matrices rescaled ({time.time() - t_rr:.0f} s)")
        del old_v
        return r2_, sg2_

    # Rate controller (latent R3): the start is a prior, and the recovery it assumes varies 4x between tasks (keep of the
    # excess 0.21 on a 1.4M-token train set, 0.38 r1130, 0.54 TinyLlama, 0.71 SmolLM, 0.85 Qwen2.5 t26a8): p24_pR ended at
    # calibration r 1.013 (official 1.009) with the aim at ~1.037 = bytes left unused. A re-round costs a full rounding's
    # noise (land2: r 1.054 -> 1.117), so the size moves SMOOTHLY instead: the latents' decoupled L1 pull toward zero
    # (SepLatent.pull, code units per step) shrinks codes while the KL training keeps what matters. From SEP_PULL_FROM of
    # the window on, at every reading: fit ln(r - 1) against ln(step) over the last readings and extrapolate to the end;
    # predicted end excess < SEP_PULL_LOW x the aim's excess -> pull x SEP_PULL_UP (at least SEP_PULL_P0, at most SEP_PULL_MAX), predicted > the aim or the
    # smoothed r over the aim -> pull x0.25 (0 below P0 / 4). The last SEP_PULL_STOP of the window trains with no pull so r
    # settles before the final file; every file still has to beat the published one (R2 or an earlier R3) to replace it.
    # p51 PL100H (12-11, small models only; big path untested -> p50 values): pull whenever the predicted end is under the
    # aim (LOW 1.0, not 0.85), may rise until 75 % (HOLD) and runs until 85 % (STOP). Nats replays vs p49 ship/base75:
    # qmathn 408.98/424.57/429.08 (avg 420.9 vs 439.2), t26a8n -4.5 %, vtQFn -8.0 %, pCn -8.3 %, pFn -6.4 % (all under the knee).
    _pl = ("0.85", "0.65", "0.80") if big else ("1.0", "0.75", "0.85")
    pctl = dict(on=latent and _env("SEP_PULL_CTL", "1") == "1", pull=0.0, p0=float(_env("SEP_PULL_P0", "2e-4")),
                pmax=float(_env("SEP_PULL_MAX", "3e-4")), hold=float(_env("SEP_PULL_HOLD", _pl[1])), active=False, up=float(_env("SEP_PULL_UP", "1.5")), prev=None, frm=float(_env("SEP_PULL_FROM", "0.25")),
                stop=float(_env("SEP_PULL_STOP", _pl[2])), low=float(_env("SEP_PULL_LOW", _pl[0])), n=0)
    if pctl["on"]:
        log(f"sep pull ctl ({'big' if big else 'small'}): low {pctl['low']:g} hold {pctl['hold']:g} stop {pctl['stop']:g} "
            f"p0 {pctl['p0']:g} max {pctl['pmax']:g} (p51 PL100H small default)")

    # SEP_R3_RATE (p49, default 0 = off): a floor under every latent's pull for the whole R3 (code units per step), so the
    # codes cannot walk outward while the controller's pull is 0 (12-09 audit: t26a8/pE/pF/r1130 R3 grew the coded size
    # 3-9 % with the pull never on; pR's pull shrank it 18 % at the same r). The controller's own state is unchanged.
    r3_rate = float(_env("SEP_R3_RATE", "0")) if latent else 0.0

    def set_pull(v):
        pctl["pull"] = v
        for q_ in ql.values():
            q_.pull = max(v, r3_rate) if r3_rate > 0 else v

    def rate_floor():
        if r3_rate > 0:
            for q_ in ql.values():
                q_.pull = max(q_.pull, r3_rate)
            log(f"sep R3 rate: latent pull floor {r3_rate:.2e} code units/step on {len(ql)} matrices (SEP_R3_RATE)")

    def pull_check(r):
        el = time.time() - t_r3[0]
        f = el / max(sec, 1.0)
        if f < pctl["frm"]:
            return
        if f >= pctl["stop"]:
            if pctl["pull"] > 0:
                set_pull(0.0)
                log(f"sep pull: {f:.0%} of the window: pull off for the last stretch (r {r:.4f})")
            return
        pts_ = [(s_, v_) for s_, v_ in curve[1:] if s_ > 0 and v_ > 1.0 + 0.0005 * sep.RSCALE]
        if len(pts_) < 3:
            return
        use = pts_[-6:]
        xs, ys = [math.log(s_) for s_, _ in use], [math.log(v_ - 1.0) for _, v_ in use]
        mx_, my_ = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx_ = sum((x - mx_) ** 2 for x in xs)
        slope = sum((x - mx_) * (y - my_) for x, y in zip(xs, ys)) / sxx_ if sxx_ > 0 else 0.0
        beta = min(max(-slope, 0.0), 1.5)
        e_now = sum(v_ for _, v_ in use[-2:]) / len(use[-2:]) - 1.0
        stop_t = pctl["stop"] * sec
        s_now = max(n_step[0], 1)
        s_end = s_now * (1.0 + max(0.0, sec - el) / max(el, 1.0))
        e_pred = e_now * (s_end / s_now) ** (-beta)
        e_aim = target_r - 1.0
        old = pctl["pull"]
        # p25_pR 12-05: 2e-4 and 4e-4 shrank the codes while r kept FALLING (317.2 -> 312.1 MB, r 1.0341 -> 1.0281); 8e-4
        # moved 36 % of the codes in one interval (312.1 -> 292.8 MB) and r jumped to 1.0536: the response is a threshold,
        # not linear. So steps x1.5, the cap 4e-4, and a rising excess (> 1.15 x the reading before) cuts at once.
        rising = pctl["prev"] is not None and old > 0 and e_now > 1.15 * pctl["prev"]
        pctl["prev"] = e_now
        if rising:
            new = old * 0.25 if old * 0.25 >= pctl["p0"] / 4 else 0.0
        elif e_pred < pctl["low"] * e_aim and e_now + 1.0 < target_r and f < pctl["hold"]:
            # p25_pR: 4e-4 was harmless at 35 % and blew r to 1.151 at 75 % (more latents sit near a cell edge later):
            # no raise after SEP_PULL_HOLD, so a late jump keeps a recovery stretch
            new = min(max(old * pctl["up"], pctl["p0"]), pctl["pmax"])
        elif e_pred > e_aim or smooth_r() > target_r:
            new = old * 0.25 if old * 0.25 >= pctl["p0"] / 4 else 0.0
        else:
            new = old
        pctl["n"] += 1
        if new != old:
            set_pull(new)
        if new > 0:
            pctl["active"] = True
        log(f"sep pull {pctl['n']} at {el:.0f} s ({f:.0%}): r {e_now + 1:.4f}, beta {beta:.2f}, predicted end r {e_pred + 1:.4f}, aim "
            f"{e_aim + 1:.4f} -> pull {old:.2e} -> {new:.2e} code units/step (stops at {stop_t:.0f} s)")

    def every(frac):
        nonlocal bytes3
        if probe["on"] and not probe["done"] and time.time() - t_train0[0] >= probe["t"] and probe_check():
            return True
        n_step[0] += 1
        if pv_on and pv.get("ok", True) and n_step[0] % pv["every"] == 0:
            try:
                pv_round()
            except Exception as e:  # never lose R3 to the code moves: undo and train the steps only
                for q in ql.values():
                    q.revert()
                    q.reset_grads()
                pv["ok"] = False
                student.train()
                log(f"sep PV failed ({type(e).__name__}: {e}); code moves off, steps train on")
        if ck_every and n_step[0] % ck_every == 0:
            sep.save_steps(str(sdir / f"step_{n_step[0]}.pt"), ql, n_step[0], curve, dict(alpha=a3, t=time.time() - t0))
        if time.time() >= nxt[0]:
            student.eval()
            r, sg = r_sigma(student)
            curve.append((n_step[0], r))
            if lrg["on"]:
                try:
                    lr_guard(r)
                except Exception as e:  # never lose R3 to the guard
                    lrg["on"] = False
                    log(f"sep lr guard failed ({type(e).__name__}: {e}); off")
            if pctl["on"]:
                try:
                    pull_check(r)
                except Exception as e:  # never lose R3 to the controller: train on with no pull
                    pctl["on"] = False
                    set_pull(0.0)
                    log(f"sep pull failed ({type(e).__name__}: {e}); pull off")
            if land["on"]:
                try:
                    r, sg = land_check(r, sg)
                except Exception as e:  # never lose R3 to the landing: keep training where it is
                    land["on"] = False
                    log(f"sep land failed ({type(e).__name__}: {e}); landing off")
            if pv_on:
                b_old, bytes3 = bytes3, lat_bytes()
                log(f"sep R3 PV: size estimate {b_old * corr / 1e6:.1f} -> {bytes3 * corr / 1e6:.1f} MB")
            if latent:
                b_old, bytes3 = bytes3, lat_bytes()
                with torch.no_grad():
                    moved = sum(float((q.p2 != kept[n].to(q.p2.device)).sum()) for n, q in ql.items()) / sum(q.weight.numel() for q in ql.values())
                log(f"sep R3 latent: codes moved {moved:.2%} from the rounding; size estimate {b_old * corr / 1e6:.1f} -> {bytes3 * corr / 1e6:.1f} MB")
            with torch.no_grad():  # as dev/sep_run.py logs it
                mv = torch.stack([(q.scale.detach().float() - 1).abs().mean() for q in ql.values()]).mean().item()
            log(f"sep R3 at {time.time() - t0:.0f} s (step {n_step[0]}): calibration r {r:.4f} (sigma {sg:.4f}); multipliers moved mean {mv:.4f}")
            # a mid-window publish when the estimate beats the published file by > 0.5 % and an R4 fits before the end.
            # The decision uses r_smooth (the mean of the last SEP_PUBLISH_AVG readings at this alpha, at least this one), not the
            # single reading: publishing on the lowest of many noisy readings picks lucky ones (boss rehearsal: published at
            # calibration r 1.0266, validator 1.0354).
            r_s = smooth_r()
            if pctl["active"]:  # the pull changes the model between readings: an average over them is not this model's r
                r_s = max(r_s, r)  # (p25_pR published 264.7 MB on smoothed 1.0341 while the last reading was 1.0418)
            # The size estimate drifts during R3 (u4dr_fR 12-03: estimate 314 -> 329 MB while every written file was 314.3 MB),
            # so after an R3 publish the estimate is re-anchored on that file: actual / estimate at the publish.
            b_now = bytes3 * corr
            if _env("SEP_PUBLISH_REANCHOR", "1") == "1" and published.get("stage") == "R3" and published.get("est"):
                b_now = bytes3 * published["bytes"] / published["est"]
            if mid_publish and len(curve) - 1 >= int(_env("SEP_PUBLISH_MIN_READS", "2")) and sep.score(b_now, r_s, sg, T) < published["score"] - 0.005 and remaining() > reserve + r4_need[0]:
                publish(dict(alpha=a3, r=r_s, sigma=sg, bytes=bytes3, stage="R3"), fin_now(), f"R3 at {time.time() - t0:.0f} s (r {r:.4f}, smoothed {r_s:.4f})")
            if ladder_check(r, sg):
                return True
            student.train()
            nxt[0] = time.time() + eval_every
        if remaining() < reserve:  # the deadline wins over the window
            return True
        return False

    def unwrap():
        mods_ = dict(student.named_modules())
        for n, q in ql.items():
            parent, leaf = n[: -len(".weight")].rsplit(".", 1)
            lin = torch.nn.Linear(q.in_features, q.out_features, bias=q.bias is not None, device=q.p2.device, dtype=torch.bfloat16)
            if q.bias is not None:
                lin.bias = q.bias
            lin.weight.requires_grad_(False)
            setattr(mods_[parent], leaf, lin)

    cache = TeacherCache(max(QATConfig.cache_teacher_gb, min(48.0, host_gb_available() - 30)))
    # The window was sized before the drift re-round, the wrap and the teacher cache: p27_pC (Sheared-LLaMA) spent ~500 s
    # there, so training was cut by the deadline at ~77 % of a 2140 s cosine schedule (the lr never decayed) and the pull
    # controller's 65 % / 80 % marks fell after the real end. Size the schedule on the time actually left.
    sec_set = sec
    if _env("SEP_LAND_FINAL", "0") == "1":
        # LAND_pRn (12-09): R3 ran to the deadline reserve and the landing logged "no time (-1 s left)": end R3 this much
        # earlier so the probes (~2 s each on 1B) and the final apply fit before R4.
        land_res = float(_env("SEP_LAND_FINAL_RESERVE", "45"))
        reserve += land_res
        log(f"sep land final: R3 ends {land_res:.0f} s early for the landing (reserve now {reserve:.0f} s)")
    sec = max(0.0, min(sec, remaining() - reserve))
    if sec < sec_set - 5:
        log(f"sep R3 window: {sec_set:.0f} -> {sec:.0f} s (time spent between sizing it and the first step)")
    t_train0[0] = time.time()
    t_r3[0] = time.time()
    rate_floor()
    if _SECOND[0] is not None:
        second, _SECOND[0] = _SECOND[0], None
        same = _env("SEP_R3_DDP_SAME_DATA", "0") == "1"  # tests: both ranks on every row with the same seed
        gb_dd = max(2.0, min(48.0, (host_gb_available() - 30) / 2))
        cfg0 = r3_cfg(sec, max_steps)
        pr = sep_ddp.join(second, student, teacher, ql, examples, cfg0, gb_dd, log, ready_s=float(_env("SEP_R3_DDP_READY_S", "600")),
                          timeout_s=float(_env("SEP_R3_DDP_TIMEOUT", "3600")), same_data=same, dump=_env("SEP_R3_DDP_DUMP", ""))
        ex0 = examples if same or pr is None else sep_ddp.split(examples, 0)
        cache0 = cache if pr is None else TeacherCache(gb_dd)  # indexed by ex0's rows: never shared with `cache`
        stopped = [False]

        def every_dd(frac):
            # With two ranks the stop arrives one step late (the lagged progress broadcast): once rank 0 decided to stop,
            # the extra step must neither evaluate nor decide again, and trains in train mode.
            if stopped[0]:
                return True
            if every(frac):
                stopped[0] = True
                student.train()
                return True
            return False

        if pr is not None:
            log(f"sep R3 DDP: TWO GPUs, rank 0 + rank-1 process {second.proc.pid}, {len(ex0)} rows each side, one gradient "
                f"all-reduce per step ({torch.distributed.get_backend()}), teacher cache {gb_dd:.0f} GiB per rank")
        sep_ddp.train_two(second, pr, lambda c, pair: train(student, teacher, ql, ex0, c, log=log, cache=cache0, after_step=every_dd, pair=pair),
                          cfg0, ql, log, lambda: 0.0 if stopped[0] else min(sec - (time.time() - t_r3[0]), remaining() - reserve))
        del cache0
        u_home[0] = udev
        if _env("SEP_R3_DDP_DUMP", ""):  # tests: rank 0's final multipliers
            torch.save({n: q.scale.detach().cpu() for n, q in ql.items()}, _env("SEP_R3_DDP_DUMP", "") + ".rank0")
    else:
        train(student, teacher, ql, examples, r3_cfg(sec, max_steps), log=log, cache=cache, after_step=every)
    while probe["switch"]:  # the auto probe's restart (once) or a ladder step (at most SEP_LADDER_MAX)
        a_new, probe["switch"] = probe["switch"], None
        el = time.time() - t_train0[0]
        student.eval()
        unwrap()
        del ql
        empty_cache()
        a3 = pick_start(a_new, probe["share"], "restart") if auto else a_new
        kept, r_start, s_start, bytes3, ql = setup_codes(a3)
        if drift_moved[0]:
            a3, drift_moved[0] = drift_moved[0], None
        curve = [(0.0, r_start)]
        sdir = work / (f"steps_{a3:.6e}" + ("_ours" if r3_ours else ""))
        n_step[0] = 0
        sec2 = min(sec - (time.time() - t_r3[0]), remaining() - reserve)
        log(f"sep R3 restart: alpha {a3:.4e} ({a3 / best['alpha']:.3f} x the best), start r {r_start:.4f}, about {bytes3 * corr / 1e6:.1f} MB, "
            f"{sec2:.0f} s left (the previous alpha trained {el:.0f} s)")
        if sec2 < float(_env("SEP_R3_MIN_S", "60")):
            break
        student.train()
        nxt[0] = time.time() + eval_every
        t_train0[0] = time.time()
        rate_floor()
        train(student, teacher, ql, examples, r3_cfg(sec2, max_steps), log=log, cache=cache, after_step=every)
    # Final landing (SEP_LAND_FINAL=1, p49, default off; latent R3 only). The pull controller predicts the end r from a
    # log-log fit that goes blind in the cosine tail (beta 0 from ~60 %) and stops at SEP_PULL_STOP, while r keeps falling:
    # S08_pRt smoothed 1.027 -> 1.016 after the pull stopped (official 1.0118, knee 1.030), every pR run -0.008..-0.014.
    # After the last training step, when the smoothed r is under the pull's aim (target_r: the search's aim, sigma hedge
    # and AIM_BIAS included), every latent is shrunk toward zero by p code units AT ONCE (the pull's own move: codes near a
    # cell edge step inward, fewer bytes; a re-round or a step rescale would cost a full rounding's noise, land1/land2),
    # p from land_search over a few calibration evaluations; the landed r + (smoothed - last) must stay <= aim - margin.
    # Time: only while remaining() - R4's reserve - SEP_LAND_FINAL_SLACK covers two probes (R3's reserve holds ~6 evals).
    land_saved = {}

    def land_apply(p):
        with torch.no_grad():
            for n_, q_ in ql.items():
                w_ = q_.weight.data
                w_.copy_(land_saved[n_])
                if p > 0:
                    w_.sub_(w_.clamp(-p, p))
                q_.cached = None
                q_._wq = None

    def land_score(b_, r_, s_):  # as the R3 publish decision below prices bytes3
        k_ = corr
        if _env("SEP_PUBLISH_REANCHOR", "1") == "1" and published.get("stage") == "R3" and published.get("est"):
            k_ = published["bytes"] / published["est"]
        return sep.score(b_ * k_, r_, s_, T)

    def land_final(r3, s3, r3_s, b3_):
        margin = float(_env("SEP_LAND_FINAL_MARGIN", "0")) * sep.RSCALE
        hedge = max(0.0, r3_s - r3)  # the smoothing's excess over the last reading is kept on every probe
        aim_raw = target_r - margin - hedge
        slack = float(_env("SEP_LAND_FINAL_SLACK", "10"))
        head = f"sep land final: smoothed r {r3_s:.4f} (last {r3:.4f}), aim {target_r:.4f} - margin {margin:g}"
        if r3_s >= target_r - margin - 0.0005 * sep.RSCALE:
            log(head + f" -> nothing to spend, about {b3_ * corr / 1e6:.1f} MB kept")
            return r3, s3, r3_s, b3_
        t_c = time.time()
        nb_ = sum(q_.weight.numel() * 4 for q_ in ql.values())
        gpu_ok = cuda and torch.cuda.mem_get_info(dev)[0] > 1.5 * nb_
        for n_, q_ in ql.items():
            land_saved[n_] = q_.weight.data.clone() if gpu_ok else q_.weight.data.to("cpu", copy=True)
        t_probe = [max(1.2 * t_eval, 2.0 * (time.time() - t_c))]
        left = lambda: remaining() - r4_need[0] - slack  # noqa: E731

        def can_probe():
            return left() > 2.0 * t_probe[0]  # this probe + the final apply and size

        def probe(p):
            t_p = time.time()
            land_apply(p)
            r_, s_ = r_sigma(student)
            t_probe[0] = max(t_probe[0], time.time() - t_p)
            log(f"sep land final: probe shrink {p:.4g}: r {r_:.4f} (+ hedge {hedge:.4f} = {r_ + hedge:.4f} vs aim {target_r - margin:.4f}) "
                f"-> {'ok' if r_ <= aim_raw else 'over'} ({time.time() - t_p:.1f} s, {left():.0f} s left)")
            return r_, s_

        if not can_probe():
            log(head + f" -> no time ({left():.0f} s left, a probe ~{t_probe[0]:.0f} s)")
            return r3, s3, r3_s, b3_
        log(head + f": r room {target_r - margin - r3_s:.4f}; shrink search (copy in {'GPU' if gpu_ok else 'host'} memory, "
            f"{nb_ / 2**30:.1f} GiB, {left():.0f} s left)")
        best_, trace = land_search(probe, r3, aim_raw, float(_env("SEP_LAND_FINAL_P0", "0.02")), float(_env("SEP_LAND_FINAL_PMAX", "0.3")),
                                   int(_env("SEP_LAND_FINAL_EVALS", "5")), can_probe, tol=float(_env("SEP_LAND_FINAL_TOL", "0.001")) * sep.RSCALE)
        sc_old = land_score(b3_, r3_s, s3)
        if best_ is not None:
            p_, r_, s_ = best_[0], best_[1], best_[2]
            land_apply(p_)
            b_new = lat_bytes()
            sc_new = land_score(b_new, r_ + hedge, s_)
            if sc_new < sc_old:
                log(f"sep land final: shrink {p_:.4g} -> r {r3:.4f} -> {r_:.4f} (smoothed {r3_s:.4f} -> {r_ + hedge:.4f}), about "
                    f"{b3_ * corr / 1e6:.1f} -> {b_new * corr / 1e6:.1f} MB, expected S {math.exp(sc_old) / 1e6 if math.isfinite(sc_old) else float('inf'):.1f} "
                    f"-> {math.exp(sc_new) / 1e6:.1f} MB; {len(trace)} probes, {time.time() - t_c:.0f} s")
                curve.append((n_step[0], r_))
                return r_, s_, r_ + hedge, b_new
            log(f"sep land final: shrink {p_:.4g} (r {r_:.4f}, about {b_new * corr / 1e6:.1f} MB) does not beat the trained state; restored")
        else:
            log(f"sep land final: no probe under the aim ({', '.join(f'{p:.3g}:{r:.4f}' for p, r in trace) or 'none run'}); restored")
        land_apply(0.0)
        return r3, s3, r3_s, b3_

    student.eval()
    r3, s3 = r_sigma(student)
    if latent:
        bytes3 = lat_bytes()
    if ck_every:
        curve.append((n_step[0], r3))
        sep.save_steps(str(sdir / f"step_{n_step[0]}.pt"), ql, n_step[0], curve, dict(alpha=a3, t=time.time() - t0))
    secs["R3"] = time.time() - t0
    if not ck_every:  # the final reading joins the curve, so the end-of-window decision is smoothed like the mid-window ones
        curve.append((n_step[0], r3))
    r3_s = smooth_r()
    if pctl["active"]:  # readings under a changing pull are other models: never let them flatter the last one
        r3_s = max(r3_s, r3)
    if _env("SEP_LAND_FINAL", "0") == "1":
        if not latent:
            log("sep land final: skipped (codes not latent: nothing to shrink)")
        else:
            try:
                r3, s3, r3_s, bytes3 = land_final(r3, s3, r3_s, bytes3)
            except Exception as e:  # never lose the R3 result to the landing: back to the trained latents
                log(f"sep land final failed ({type(e).__name__}: {e}); restoring the trained codes")
                if land_saved and len(land_saved) == len(ql):  # a partial copy = the latents were never touched
                    land_apply(0.0)
                    r3, s3 = r_sigma(student)
                    bytes3 = lat_bytes()
            finally:
                land_saved.clear()
    p3 = dict(alpha=a3, r=r3_s, sigma=s3, bytes=bytes3, stage="R3")
    b3 = bytes3 * corr
    if _env("SEP_PUBLISH_REANCHOR", "1") == "1" and published.get("stage") == "R3" and published.get("est"):
        b3 = bytes3 * published["bytes"] / published["est"]  # see the mid-window publish
    p3["score"] = sep.score(b3, r3_s, s3, T)
    log(f"sep R3 done: r {r_start:.4f} -> {r3:.4f}, about {bytes3 * corr / 1e6:.1f} MB, expected S "
        f"{math.exp(p3['score']) / 1e6 if math.isfinite(p3['score']) else float('inf'):.1f} MB ({secs['R3']:.0f} s, {n_step[0]} steps); "
        f"{remaining():.0f} s left for R4 (needs about {r4_need[0]:.0f} s)")
    if p3["score"] < published["score"]:
        publish(p3, fin_now(), "R3")
    log(f"sep final: {published.get('label')} {published.get('bytes', 0) / 1e6:.1f} MB at calibration r {published.get('r', float('nan')):.4f}; "
        "stage seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in secs.items()))
    try:
        json.dump(dict(points=pts, published=published, curve=curve, seconds=secs), open(work / "sep_points.json", "w"), indent=1, default=float)
    except (OSError, TypeError):
        pass
    return bool(published.get("label"))
