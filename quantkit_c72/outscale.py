"""SEP_OUT_SCALE (12-14, default off): scale the model's output logits by s through the final norm's gain. No extra bytes.

At budget 0 the score is loss against the uncompressed model's, so anything that lowers the model's own loss buys size.
An overconfident fine-tune has its best s below 1 (r1a: s 0.95, test r 0.99794); others have none (bossA, bossB), and a
weak calibration gain can reverse on the test set (r1b: 2 standard errors on calibration, +0.00096 r on test). So s is
taken only when the paired calibration gain is at least SEP_OUT_SCALE_Z (4) standard errors AND SEP_OUT_SCALE_MIN (5e-4) of r.
"""
import math
import os

import torch

# 0.70-0.86 added 12-15: both Qwen3-8B boss tasks (9403dcf2, 40e4151f) were still falling at 0.88 (test r 0.933 there)
GRID = (0.70, 0.76, 0.82, 0.86, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 1.02, 1.04)


def enabled(rule_scale: float = 1.0) -> bool:
    """SEP_OUT_SCALE: 1 on, 0 off, auto (default) = on only at budget 0 (rule scale <= 0.13). At b = 0.04 (r1an4, 1 run)
    the lower r was not turned into bytes (237.1 vs 231.4 MB, both under the knee): the landing, not r, binds there."""
    v = os.environ.get("SEP_OUT_SCALE", "auto")
    return v == "1" or (v == "auto" and rule_scale <= 0.13)


def final_norm(model):
    n = getattr(getattr(model, "model", None), "norm", None)
    w = getattr(n, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 1 or getattr(n, "bias", None) is not None:
        raise ValueError(f"no plain final norm gain on {type(model).__name__}")
    return n


@torch.no_grad()
def _gain_offset(norm) -> float:
    """0 for norms that multiply by weight, 1 for those that multiply by (1 + weight) (Gemma). Measured, not looked up."""
    w = norm.weight
    x = torch.randn(4, w.shape[0], device=w.device, dtype=torch.float32, generator=torch.Generator(device=w.device).manual_seed(0))
    keep = w.detach().clone()
    try:
        w.zero_()
        z = norm(x.to(w.dtype)).float().abs().max().item()
        w.fill_(1.0)
        o = norm(x.to(w.dtype)).float().abs().max().item()
    finally:
        w.copy_(keep)
    off = z / (o - z) if o > z else -1.0
    for k in (0.0, 1.0):
        if abs(off - k) < 0.05:
            return k
    raise ValueError(f"final norm gain is neither weight nor 1 + weight (offset {off:.3f})")


@torch.no_grad()
def apply(model, s: float) -> None:
    n = final_norm(model)
    k = _gain_offset(n)
    n.weight.copy_((s * (k + n.weight.double()) - k).to(n.weight.dtype))


@torch.no_grad()
def pick(model, losses, log=print):
    """(s, per-row losses of the UNSCALED model). losses(model) -> per-row calibration losses. The model is left unscaled."""
    base = losses(model)
    n, ref = len(base), sum(base) / len(base)
    norm = final_norm(model)
    keep = norm.weight.detach().clone()
    best = (1.0, 0.0, 0.0)
    seen = []
    try:
        for s in GRID:
            norm.weight.copy_(keep)
            apply(model, s)
            d = [a - b for a, b in zip(losses(model), base)]
            m = sum(d) / n
            se = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, n - 1) / n)
            seen.append(f"{s:g}:{1 + m / ref:.4f}")
            if m < best[1]:
                best = (s, m, se)
    finally:
        norm.weight.copy_(keep)
    s, m, se = best
    z, floor = float(os.environ.get("SEP_OUT_SCALE_Z", "4")), float(os.environ.get("SEP_OUT_SCALE_MIN", "5e-4"))
    ok = s != 1.0 and -m >= z * se and -m / ref >= floor
    if ok and s == GRID[0]:
        log(f"sep output scale: best s {s:g} is the grid's lowest point (the optimum may lie lower)")
    log(f"sep output scale: calibration r by s {' '.join(seen)}; best {s:g}: {m:+.5f} nats ({-m / se if se else 0:.1f} se), "
        f"needs {z:g} se and {floor:g} r -> {'s ' + format(s, 'g') if ok else 'off'}")
    return (s if ok else 1.0), base
