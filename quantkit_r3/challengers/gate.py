"""Optional end-of-run competition between the current file and new payloads."""

import gc
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from quantkit_r3.manifest import read_manifest, valid_output, write_manifest


@dataclass(frozen=True)
class Rule:
    ref: float
    budget: float
    cap: float
    curvature: float

    @classmethod
    def parse(cls, raw):
        r = cls(
            *(
                float(raw[k])
                for k in (
                    "reference_loss",
                    "budget_nats",
                    "cap_nats",
                    "penalty_curvature_nats",
                )
            )
        )
        if not (
            0 < r.ref < math.inf
            and 0 <= r.budget < r.cap < math.inf
            and 0 < r.curvature < math.inf
        ):
            raise ValueError("invalid nats target")
        return r

    def score(self, size, delta):
        if size <= 0 or not math.isfinite(delta) or delta > self.cap:
            return math.inf
        return size * math.exp(self.curvature * max(0.0, delta - self.budget) ** 2)

    def assess(self, size, reference, losses):
        if len(reference) != len(losses) or len(losses) < 32:
            raise ValueError("incomplete calibration")
        # Same relative calibration as SEP. Estimate uncertainty on paired rows.
        ratio = statistics.fmean(losses) / statistics.fmean(reference)
        delta = self.ref * (ratio - 1)
        residual = [x - ratio * y for x, y in zip(losses, reference)]
        se = (
            statistics.stdev(residual)
            * self.ref
            / statistics.fmean(reference)
            / math.sqrt(len(losses))
        )
        return {
            "size": size,
            "delta": delta,
            "se": se,
            "score": self.score(size, delta),
            "upper": self.score(size, delta + 0.002 + 1.645 * se),
        }


def improves(current, new):
    return math.isfinite(new["upper"]) and new["upper"] < 0.995 * current["score"]


def publish(task, work, old):
    decision = work / "decision.json"
    if not decision.is_file():
        return
    result = json.loads(decision.read_text())
    name = result["name"]
    if name not in ("weights.l241", "compact.qkf") or not improves(
        result["old"], result["new"]
    ):
        return
    src = work / name
    if not src.is_file() or src.is_symlink() or src.stat().st_size != result["bytes"]:
        return
    dest = task.output_dir / name
    if dest.exists() or read_manifest(task.output_dir) != old:
        return
    src.replace(dest)
    write_manifest(task.output_dir, task.task_id, "freeform", [name])
    (task.output_dir / old["files"][0]["name"]).unlink(missing_ok=True)


def run_with_challengers(task, base, run_freeform, log):
    if (
        os.getenv("SN56_R3_CHALLENGERS") != "1"
        or task.seconds_left() < 2400
        or not task.calibration_path
        or not task.target
        or os.getenv("SN56_QAT", "1") != "1"
        or os.getenv("SN56_ATTEMPT", "0") != "0"
    ):
        return run_freeform(task, base)
    try:
        rule = Rule.parse(task.target.raw)
    except (KeyError, ValueError, TypeError):
        return run_freeform(task, base)
    reserve = min(390.0, task.seconds_left() * 0.1)
    log(f"R3 reserving {reserve:.0f}s for comparison using {rule}")
    run_freeform(replace(task, deadline=task.deadline - reserve), base)
    if not valid_output(task.output_dir) or task.seconds_left() < 60:
        return
    old = read_manifest(task.output_dir)
    if len(old["files"]) != 1 or not old["files"][0]["name"].endswith(".qkf"):
        return
    try:
        import torch

        gc.collect()
        torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory(dir=task.output_dir) as tmp:
            work = Path(tmp)
            config = {
                k: getattr(task, k)
                for k in (
                    "task_id",
                    "model",
                    "model_dir",
                    "dataset_type",
                    "dataset_path",
                    "calibration_path",
                    "output_dir",
                )
            }
            (work / "job.json").write_text(
                json.dumps(
                    dict(**config, rule=vars(rule), incumbent=old["files"][0]["name"]),
                    default=str,
                )
            )
            env = dict(
                os.environ,
                SEP_COMPILE_HEAD="0",
                SEP_COMPILE_STEP="0",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="2",
                HF_HUB_OFFLINE="1",
            )
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", "quantkit_r3.challengers.worker", tmp],
                    check=True,
                    env=env,
                    timeout=max(1, task.seconds_left() - 18),
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                log(
                    f"R3 stopped challenger worker, checking completed decisions only: {exc}"
                )
            publish(task, work, old)
            log(f"R3 final manifest {read_manifest(task.output_dir)}")
    except Exception as exc:  # noqa: BLE001 - optional comparison cannot invalidate an incumbent
        log(f"R3 comparison error, retaining published manifest: {exc}")
