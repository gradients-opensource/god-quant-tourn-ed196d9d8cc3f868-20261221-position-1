import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
FIXED_BIG_PARAMS = float(os.environ.get('SN56_FIXED_BIG_PARAMS', os.environ.get('SN56_BIG_PARAMS', '5e9')))
FIXED = 'QuantFixedTask'
FREEFORM = 'QuantFreeformTask'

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
    deadline: float
    spec: QuantSpec | None
    target: Target | None
    calibration_path: Path | None
    hours: float = 0.0

    @property
    def is_fixed(self) -> bool:
        return self.task_type == FIXED

    def seconds_left(self) -> float:
        return self.deadline - time.time()

def parse_args(argv: list[str] | None=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--task-id', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--dataset', default='')
    p.add_argument('--dataset-type', default='{}')
    p.add_argument('--task-type', required=True)
    p.add_argument('--file-format', default='s3')
    p.add_argument('--expected-repo-name', required=True)
    p.add_argument('--hours-to-complete', type=float, required=True)
    p.add_argument('--quant-spec', default=None)
    args, _unknown = p.parse_known_args(argv)
    return args

def _warn(msg: str) -> None:
    print(f"[quantkit {time.strftime('%H:%M:%S')}] task: {msg}", flush=True)

def _spec(raw: str | None) -> QuantSpec | None:
    raw = raw or os.environ.get('QUANT_SPEC')
    if not raw:
        return None
    try:
        d = json.loads(raw)
        return QuantSpec(weight_bits=int(d['weight_bits']), activation=str(d.get('activation', 'bf16')), group_size=int(d['group_size']), symmetric=bool(d['symmetric']))
    except Exception as e:
        _warn(f'quant spec not understood ({type(e).__name__}: {e}): {str(raw)[:300]}')
        return None

def _target() -> Target | None:
    raw = os.environ.get('QUANT_TARGET')
    if not raw:
        return None
    try:
        d = json.loads(raw)
        ref = float(d['reference_loss'])
        if not (math.isfinite(ref) and ref > 0):
            raise ValueError(f'reference_loss {ref}')
        curv = d.get('penalty_curvature')
        return Target(reference_loss=ref, knee=_ratio(d, 'knee', 'knee_loss', ref), cap=_ratio(d, 'cap', 'cap_loss', ref), curvature=float(curv) if curv is not None else None, raw=d)
    except Exception as e:
        _warn(f'quant target not understood ({type(e).__name__}: {e}): {str(raw)[:300]}')
        return None

def _ratio(d: dict, key: str, loss_key: str, ref: float) -> float | None:
    loss = d.get(loss_key)
    if loss is not None and ref > 0:
        try:
            x = float(loss) / ref
            if math.isfinite(x) and x > 0:
                return x
        except (TypeError, ValueError):
            pass
    try:
        v = float(d[key]) if d.get(key) is not None else None
    except (TypeError, ValueError):
        return None
    return v if v is not None and math.isfinite(v) and (v > 0) else None

def container_started_at(now: float | None=None, max_lag_s: float=900.0) -> float:
    now = time.time() if now is None else now
    try:
        stat = Path('/proc/1/stat').read_text()
        start_ticks = int(stat.rsplit(')', 1)[1].split()[19])
        btime = next((int(line.split()[1]) for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime')))
        t = btime + start_ticks / os.sysconf('SC_CLK_TCK')
    except Exception:
        return now
    return t if 0 <= now - t <= max_lag_s else now

def load_task(argv: list[str] | None=None, started_at: float | None=None) -> Task:
    args = parse_args(argv)
    started_at = time.time() if started_at is None else started_at
    if os.environ.get('SN56_DEADLINE_FROM_NOW', '0') != '1':
        started_at = min(started_at, container_started_at(started_at))
    cache_root = Path(os.environ.get('SN56_CACHE_ROOT', '/cache'))
    ckpt_root = Path(os.environ.get('SN56_CHECKPOINTS_ROOT', '/app/checkpoints'))
    calib = os.environ.get('QUANT_CALIBRATION_PATH')
    if calib and 'SN56_CACHE_ROOT' in os.environ and calib.startswith('/cache/'):
        calib = str(cache_root / calib[len('/cache/'):])
    return Task(task_id=args.task_id, task_type=args.task_type, model=args.model, model_dir=cache_root / 'models' / args.model.replace('/', '--'), dataset_path=cache_root / 'datasets' / f'{args.task_id}_train_data.json', dataset_type=json.loads(args.dataset_type or '{}'), output_dir=ckpt_root / args.task_id / args.expected_repo_name, deadline=started_at + args.hours_to_complete * 3600.0, spec=_spec(args.quant_spec), target=_target(), calibration_path=Path(calib) if calib else None, hours=float(args.hours_to_complete))
