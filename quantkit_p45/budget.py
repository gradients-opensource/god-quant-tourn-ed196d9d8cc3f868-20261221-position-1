"""What the validator assumed about this run: the baseline stats file the trainer passes (BASELINE_STATS_PATH, written
by G.O.D trainer/runtime.py from the task's prep). The task's hours were priced from its measured fwd+bwd tokens/s on
the prep device (device.train_tokens_per_sec, else throughput.tokens_per_sec) per GPU, the dataset's size and the
number of GPUs (validator/tasks/synthetics/scheduler.py quant_hours_breakdown). Reading it lets a run log how its own
training speed compares with the speed the budget assumed, and how big the train split really is.

Information only for now: no stage sizing depends on it until GPU runs show which decision it should drive."""

import json
import os
from dataclasses import dataclass


@dataclass
class Priced:
    tokens_per_sec: float | None  # the prep probe's fwd+bwd tokens/s (per GPU as measured on the prep device)
    gpu_name: str | None
    cpu_quota: float | None
    ram_gb: float | None
    total_tokens: int | None  # the train split
    num_records: int | None
    mean_seq: float | None

    def line(self) -> str:
        parts = []
        if self.tokens_per_sec:
            parts.append(f"priced {self.tokens_per_sec:.0f} tok/s fwd+bwd on {self.gpu_name or '?'}")
        if self.total_tokens:
            parts.append(f"train split {self.total_tokens / 1e6:.2f} M tokens in {self.num_records or '?'} rows (mean {self.mean_seq or 0:.0f})")
        if self.cpu_quota or self.ram_gb:
            parts.append(f"prep container {self.cpu_quota or '-'} CPUs, {self.ram_gb or '-'} GB")
        return "; ".join(parts) or "no usable fields"


def read(path: str | None = None) -> Priced | None:
    """The baseline stats as Priced, or None when there is no readable file (local runs, older validators)."""
    path = path or os.environ.get("BASELINE_STATS_PATH")
    if not path:
        return None
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    dev = d.get("device") or {}
    thr = d.get("throughput") or {}
    ds = d.get("dataset") or {}
    seq = ds.get("seq_length_distribution") or {}
    tps = dev.get("train_tokens_per_sec") or thr.get("tokens_per_sec")
    num = lambda x: float(x) if isinstance(x, (int, float)) else None  # noqa: E731
    return Priced(tokens_per_sec=num(tps), gpu_name=dev.get("gpu_name") or thr.get("gpu_name"), cpu_quota=num(dev.get("cpu_quota")),
                  ram_gb=num(dev.get("ram_gb")), total_tokens=int(ds["total_tokens"]) if isinstance(ds.get("total_tokens"), int) else None,
                  num_records=ds.get("num_records") if isinstance(ds.get("num_records"), int) else None, mean_seq=num(seq.get("mean")))


def compare(ours_tok_s: float, priced: Priced | None) -> str | None:
    """'ours x.xx of priced' for a log line (our training tokens/s against the probe's), or None."""
    if priced is None or not priced.tokens_per_sec:
        return None
    return f"{ours_tok_s / priced.tokens_per_sec:.2f}x the priced {priced.tokens_per_sec:.0f} tok/s"
