"""Everything a compression task hands the container: CLI arguments, environment, paths and the deadline.

Paths follow docs/miner.md ("Paths"): the model is at /cache/models/{model with / -> --}, the train split at
/cache/datasets/{task_id}_train_data.json and the output at /app/checkpoints/{task_id}/{expected_repo_name}.
SN56_CACHE_ROOT and SN56_CHECKPOINTS_ROOT override the two roots for local runs only; the trainer never sets them.
"""

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

FIXED = "QuantFixedTask"
FREEFORM = "QuantFreeformTask"


@dataclass
class QuantSpec:
    weight_bits: int
    activation: str
    group_size: int
    symmetric: bool


@dataclass
class Target:
    reference_loss: float
    knee: float | None
    cap: float | None
    curvature: float | None
    raw: dict


@dataclass
class Task:
    task_id: str
    task_type: str
    model: str
    model_dir: Path
    dataset_path: Path
    dataset_type: dict
    output_dir: Path
    deadline: float  # unix time the container is killed
    spec: QuantSpec | None
    target: Target | None
    calibration_path: Path | None

    @property
    def is_fixed(self) -> bool:
        return self.task_type == FIXED

    def seconds_left(self) -> float:
        return self.deadline - time.time()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", default="")
    p.add_argument("--dataset-type", default="{}")
    p.add_argument("--task-type", required=True)
    p.add_argument("--file-format", default="s3")
    p.add_argument("--expected-repo-name", required=True)
    p.add_argument("--hours-to-complete", type=float, required=True)
    p.add_argument("--quant-spec", default=None)
    # Unknown flags are tolerated: the trainer may add arguments in future and a strict parser would fail the job.
    args, _unknown = p.parse_known_args(argv)
    return args


def _spec(raw: str | None) -> QuantSpec | None:
    raw = raw or os.environ.get("QUANT_SPEC")
    if not raw:
        return None
    d = json.loads(raw)
    return QuantSpec(
        weight_bits=int(d["weight_bits"]),
        activation=str(d.get("activation", "bf16")),
        group_size=int(d["group_size"]),
        symmetric=bool(d["symmetric"]),
    )


def _target() -> Target | None:
    raw = os.environ.get("QUANT_TARGET")
    if not raw:
        return None
    d = json.loads(raw)
    return Target(
        reference_loss=float(d["reference_loss"]),
        knee=d.get("knee"),
        cap=d.get("cap"),
        curvature=d.get("penalty_curvature"),
        raw=d,
    )


def container_started_at(now: float | None = None, max_lag_s: float = 900.0) -> float:
    """Unix time PID 1 started: the trainer's deadline counts from container start, not from our main().
    Inside the container PID 1 is this entrypoint. Outside one (local runs) PID 1 is the init process started long
    ago, so a start time more than max_lag_s in the past is ignored."""
    now = time.time() if now is None else now
    try:
        stat = Path("/proc/1/stat").read_text()
        start_ticks = int(stat.rsplit(")", 1)[1].split()[19])
        btime = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines() if line.startswith("btime"))
        t = btime + start_ticks / os.sysconf("SC_CLK_TCK")
    except Exception:
        return now
    return t if 0 <= now - t <= max_lag_s else now


def load_task(argv: list[str] | None = None, started_at: float | None = None) -> Task:
    args = parse_args(argv)
    started_at = time.time() if started_at is None else started_at
    started_at = min(started_at, container_started_at(started_at))
    cache_root = Path(os.environ.get("SN56_CACHE_ROOT", "/cache"))
    ckpt_root = Path(os.environ.get("SN56_CHECKPOINTS_ROOT", "/app/checkpoints"))
    calib = os.environ.get("QUANT_CALIBRATION_PATH")
    if calib and "SN56_CACHE_ROOT" in os.environ and calib.startswith("/cache/"):
        calib = str(cache_root / calib[len("/cache/") :])
    return Task(
        task_id=args.task_id,
        task_type=args.task_type,
        model=args.model,
        model_dir=cache_root / "models" / args.model.replace("/", "--"),
        dataset_path=cache_root / "datasets" / f"{args.task_id}_train_data.json",
        dataset_type=json.loads(args.dataset_type or "{}"),
        output_dir=ckpt_root / args.task_id / args.expected_repo_name,
        deadline=started_at + args.hours_to_complete * 3600.0,
        spec=_spec(args.quant_spec),
        target=_target(),
        calibration_path=Path(calib) if calib else None,
    )

def rule_of(target, log=print):
    """p53: (knee, cap, curvature, k) in ratio units from the published QUANT_TARGET. The validator publishes the ratio
    fields for every unit (knee = 1 + b/ref, cap = 1 + cap_nats/ref, curvature = curvature_nats ref^2, orchestrator.py);
    when they are missing they are rebuilt from the nats fields. k = cap_nats / 0.08 for a nats task (1.0 at b=0.04 and on
    every ratio task). Missing everything = local run: the 0.04/0.08 ratio defaults, said loudly."""
    raw = dict(getattr(target, "raw", None) or {}) if target else {}
    ref = raw.get("reference_loss")
    knee, cap, curv = raw.get("knee"), raw.get("cap"), raw.get("penalty_curvature")
    bn, cn, kn = raw.get("budget_nats"), raw.get("cap_nats"), raw.get("penalty_curvature_nats")
    nats = raw.get("penalty_unit") == "nats" or cn is not None
    if ref and nats and None not in (bn, cn, kn):
        if knee is None:
            knee = 1.0 + bn / ref
        if cap is None:
            cap = 1.0 + cn / ref
        if curv is None:
            curv = kn * ref * ref
    if knee is None or cap is None or curv is None:
        log(f"sep rule: TARGET INCOMPLETE (knee {knee}, cap {cap}, curvature {curv}) -> 0.04/0.08 ratio defaults")
        knee = 1.04 if knee is None else knee
        cap = 1.08 if cap is None else cap
        curv = 2500.0 if curv is None else curv
    k = 1.0
    if nats and cn is not None and cn > 0:
        k = min(2.0, max(0.05, cn / 0.08))
    elif nats and ref and cap > 1.0:
        k = min(2.0, max(0.05, (cap - 1.0) * ref / 0.08))
    if abs(k - 1.0) < 1e-9:
        k = 1.0
    log(f"sep rule: unit {'nats' if nats else 'ratio'} budget {bn} cap_nats {cn} -> knee r {knee:.5f} cap r {cap:.5f} "
        f"curvature {curv:.0f} rule scale k {k:g}")
    return float(knee), float(cap), float(curv), k
