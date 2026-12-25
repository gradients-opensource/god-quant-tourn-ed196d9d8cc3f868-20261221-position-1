"""Model FLOPs utilisation (MFU) of every training stage, one fixed definition for all model sizes and tasks.

MFU = model FLOPs of the work the method needs / (wall time of the stage x dense bf16 peak of the GPU).

Model FLOPs counted:
- every matmul weight (all Linear layers of the decoder; lm_head only at the vocabulary width it is actually computed
  at): 2 FLOPs per weight per token forward, 4 backward, so 6 for a trained pass and 2 for a forward-only pass
  (teacher states, the block-wise stage's targets and its propagation to the next block);
- causal attention: 2 x seq^2 x heads x head_dim per layer forward (QK^T and AV, halved by the mask), x3 when trained;
- only real tokens (padding is waste and does not count); embedding lookups, norms and activations count 0.
NOT counted: activation-checkpointing re-forwards (they show up only in HFU, logged next to MFU), and the
fake-quantisation / dither arithmetic. Mixture-of-experts weights count at top_k / num_experts.
Wall time is the whole stage from its start, including data collation, logging and evaluation pauses.
Peak: dense bf16 tensor-core TFLOPS of the GPU (table below; SN56_PEAK_TFLOPS overrides). Two GPUs: each replica
reports its own MFU against one GPU's peak, which equals the pair's MFU when both run the same work."""

import os
import time

import torch

# Dense (no sparsity) bf16 tensor-core peak with fp32 accumulation, TFLOPS. First match on the device name wins.
PEAKS = (("H100 PCIe", 756.0), ("H100 NVL", 835.0), ("H100", 989.0), ("H200", 989.0), ("H800", 989.0), ("GH200", 989.0),
         ("B200", 2250.0), ("A100", 312.0), ("A800", 312.0), ("L40S", 362.0), ("L40", 181.0), ("RTX 6000 Ada", 364.0),
         ("A6000", 155.0), ("RTX 4090", 165.0), ("RTX 3090", 71.0), ("A10", 125.0), ("L4", 121.0))


def peak_tflops(dev) -> float | None:
    env = os.environ.get("SN56_PEAK_TFLOPS")
    if env:
        return float(env)
    dev = torch.device(dev)
    if dev.type != "cuda":
        return None
    name = torch.cuda.get_device_name(dev)
    return next((p for k, p in PEAKS if k in name), None)


def matmul_weights(module, config=None) -> int:
    """Weights that take part in a matmul per token: every Linear-like module (in_features x out_features), counted once
    even when a wrapper holds the original Linear as a child; experts scaled to the active share."""
    share = 1.0
    if config is not None:
        n_exp = getattr(config, "num_local_experts", None) or getattr(config, "num_experts", None)
        top = getattr(config, "num_experts_per_tok", None) or getattr(config, "moe_topk", None)
        if n_exp and top:
            share = top / n_exp
    total, done = 0.0, []
    for name, m in module.named_modules():
        if any(name.startswith(d + ".") for d in done):
            continue
        i, o = getattr(m, "in_features", None), getattr(m, "out_features", None)
        if isinstance(i, int) and isinstance(o, int):
            total += i * o * (share if ".experts." in f".{name}." else 1.0)
            done.append(name)
    return int(total)


def attn_width(config) -> int:
    """heads x head_dim of one attention layer (the width QK^T and AV run at)."""
    h = config.num_attention_heads
    hd = getattr(config, "head_dim", None) or config.hidden_size // h
    return h * hd


_REGISTRY: list = []  # every Meter of this process, for the budget report


class Meter:
    """Accumulates model FLOPs (and extra recompute FLOPs for HFU) of one stage on one GPU."""

    def __init__(self, stage: str, dev):
        self.stage, self.peak = stage, peak_tflops(dev)
        self.t0, self.flops, self.extra = time.time(), 0.0, 0.0
        self.t1 = self.t0  # time of the last add(): the stage's metered span is [t0, t1]
        self._last = (self.t0, 0.0)  # (time, flops) at the previous text(): the "now" MFU since then
        _REGISTRY.append(self)
        from quantkit_c72 import timeline

        timeline.set_phase(stage)

    def add(self, flops: float, recompute: float = 0.0):
        self.flops += flops
        self.extra += recompute
        self.t1 = time.time()

    def mfu(self) -> float | None:
        el = time.time() - self.t0
        return None if not self.peak or el <= 0 else self.flops / el / (self.peak * 1e12)

    def text(self) -> str:
        """Whole-stage MFU (compile and warm-up included) and the MFU since the previous call ("now": steady state)."""
        now = time.time()
        el = max(now - self.t0, 1e-9)
        tf = self.flops / el / 1e12
        t1, f1 = self._last
        tf_now = (self.flops - f1) / max(now - t1, 1e-9) / 1e12
        self._last = (now, self.flops)
        if not self.peak:
            return f"MFU ? ({tf:.0f} TFLOPS, peak unknown)"
        hfu = (self.flops + self.extra) / el / (self.peak * 1e12)
        return f"MFU {tf / self.peak:.1%} (now {tf_now / self.peak:.1%}; {tf:.0f} of {self.peak:.0f} TFLOPS, HFU {hfu:.1%})"

    def done(self, log):
        m = self.mfu()
        flag = "" if m is None or m >= 0.5 else " BELOW 50%"
        log(f"{self.stage} {self.text()}{flag}")


def trained_tokens(n_weights: int, width: int, layers: int, lens) -> tuple[float, float]:
    """(forward FLOPs, causal attention forward FLOPs) of a pass over sequences of these lengths: a trained pass is 3x."""
    toks = sum(lens)
    return 2.0 * n_weights * toks, 2.0 * layers * width * sum(s * s for s in lens)


# ---- Budget MFU: model FLOPs of every stage and rank over (GPUs x peak x the task's whole budget, container start to
# deadline). Stage MFU hides start-up, load, idle ranks, evaluations, publishes and the margin left at the deadline.

def meter_rows() -> list[dict]:
    """This process's metered stages: name, span, FLOPs, peak (merged by name: train() and block-wise open several)."""
    out: dict = {}
    for m in _REGISTRY:
        r = out.setdefault(m.stage, {"stage": m.stage, "t0": m.t0, "t1": m.t1, "flops": 0.0, "busy": 0.0, "peak": m.peak})
        r["t0"], r["t1"] = min(r["t0"], m.t0), max(r["t1"], m.t1)
        r["flops"] += m.flops
        r["busy"] += max(0.0, m.t1 - m.t0)
    return list(out.values())


def write_rows(path: str) -> None:
    """Rank 1: its stages for rank 0's budget report."""
    import json

    try:
        with open(path + ".tmp", "w") as f:
            json.dump(meter_rows(), f)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


def _union(spans) -> float:
    tot, end = 0.0, None
    for a, b in sorted(spans):
        if end is None or a > end:
            tot, end = tot + (b - a), b
        elif b > end:
            tot, end = tot + (b - end), b
    return tot


def budget_report(started: float, deadline: float, log, peer_path: str | None = None, now: float | None = None, n_gpus: int | None = None) -> dict:
    """Log the per-rank phase table and budget MFU (per rank and combined over the task's n_gpus, the GPUs the
    validator gives: a rank that never ran or never reported counts as 0, so a dead rank 1 halves the combined figure
    instead of hiding); returns the numbers."""
    import json

    now = time.time() if now is None else now
    B = max(deadline - started, 1e-9)
    ranks = [("rank 0", meter_rows())]
    if peer_path and os.path.exists(peer_path):
        try:
            ranks.append(("rank 1", json.load(open(peer_path))))
        except (OSError, ValueError):
            pass
    res, tot_f, peak = {}, 0.0, None
    for name, rows in ranks:
        for r in sorted(rows, key=lambda r: r["t0"]):
            el = max(r["t1"] - r["t0"], 1e-9)
            pk = r.get("peak") or 0
            sm = f"{r['flops'] / el / (pk * 1e12):.1%}" if pk else "?"
            log(f"budget {name}: {r['stage']:<26s} {r['t0'] - started:7.0f} -> {r['t1'] - started:7.0f} s, {r['flops'] / 1e15:9.1f} PFLOP, stage MFU {sm}")
        f = sum(r["flops"] for r in rows)
        busy = _union([(max(r["t0"], started), min(r["t1"], now)) for r in rows if r["t1"] > r["t0"]])
        pk = next((r["peak"] for r in rows if r.get("peak")), None)
        peak = peak or pk
        m = f / (pk * 1e12 * B) if pk else float("nan")
        res[name] = {"flops": f, "busy_s": busy, "budget_mfu": m}
        log(f"budget MFU {name}: {m:.1%} ({f / 1e15:.1f} PFLOP over {B:.0f} s budget); metered {busy:.0f} s, "
            f"unmetered {max(0.0, now - started - busy):.0f} s, left at the deadline {max(0.0, deadline - now):.0f} s")
        tot_f += f
    for k in range(len(ranks), n_gpus or 0):
        log(f"budget MFU rank {k}: 0.0% (no report: GPU {k} idle for the whole {B:.0f} s budget as far as the ranks know)")
        res[f"rank {k}"] = {"flops": 0.0, "busy_s": 0.0, "budget_mfu": 0.0}
    if peak:
        n = max(n_gpus or len(ranks), len(ranks))
        res["combined"] = tot_f / (n * peak * 1e12 * B)
        log(f"budget MFU combined ({n} GPU{'s' if n > 1 else ''} given, {len(ranks)} reported): {res['combined']:.1%}")
    return res
