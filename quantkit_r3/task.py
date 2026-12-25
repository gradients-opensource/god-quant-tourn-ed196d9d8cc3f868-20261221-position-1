import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
FIXED = 'QuantFixedTask'
FREEFORM = 'QuantFreeformTask'

@dataclass
class QuantSpec:
    weight_bits: int
    activation: str
    group_size: int
    symmetric: bool

@dataclass
class MixedSpec:
    max_bits_per_weight: float
    weight_bits: tuple[int, ...] = (2, 3, 4)
    group_sizes: tuple[int, ...] = (32, 64, 128)
    symmetric: tuple[bool, ...] = (True, False)
    activation: str = 'bf16'
    kind: str = 'mixed'
    layer_specs: dict[str, QuantSpec] | None = None

    def formats(self) -> list[QuantSpec]:
        return [QuantSpec(b, self.activation, g, s)
                for b in self.weight_bits for g in self.group_sizes for s in self.symmetric]

    def for_weight(self, name: str) -> QuantSpec:
        if self.layer_specs is None or name not in self.layer_specs:
            raise ValueError(f'mixed precision has no assigned format for {name}')
        return self.layer_specs[name]

def format_for(spec: QuantSpec | MixedSpec, name: str) -> QuantSpec:
    return spec.for_weight(name) if isinstance(spec, MixedSpec) else spec

@dataclass
class Target:
    reference_loss: float
    knee: float | None
    cap: float | None
    curvature: float | None
    raw: dict
    budget_nats: float | None = None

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
    spec: QuantSpec | MixedSpec | None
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
    print(f"[quantkit_r3 {time.strftime('%H:%M:%S')}] task: {msg}", flush=True)

def _spec(raw: str | None) -> QuantSpec | MixedSpec | None:
    raw = raw or os.environ.get('QUANT_SPEC')
    if not raw:
        return None
    try:
        d = json.loads(raw)
        if d.get('kind') == 'mixed':
            budget = float(d['max_bits_per_weight'])
            if not math.isfinite(budget) or budget <= 0:
                raise ValueError('mixed bits-per-weight budget must be finite and positive')
            fields = {}
            for key, default, allowed, typ in (
                ('weight_bits', (2, 3, 4), (2, 3, 4), int),
                ('group_sizes', (32, 64, 128), (32, 64, 128), int),
                ('symmetric', (True, False), (True, False), bool),
            ):
                values = d.get(key, default)
                if not isinstance(values, (list, tuple)) or not values or any(type(v) is not typ or v not in allowed for v in values):
                    raise ValueError(f'invalid mixed {key}')
                fields[key] = tuple(dict.fromkeys(values))
            if d.get('activation', 'bf16') != 'bf16' or d.get('scale_dtype', 'bfloat16') != 'bfloat16' or d.get('kv_cache_dtype', 'bfloat16') != 'bfloat16' or d.get('act_order', False) is not False:
                raise ValueError('mixed precision requires bf16 activations/scales/cache and no act order')
            return MixedSpec(budget, **fields)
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
        if d.get('penalty_unit') == 'nats':
            values = [d[key] for key in ('budget_nats', 'cap_nats', 'penalty_curvature_nats')]
            if any(type(value) not in (float, int) or not math.isfinite(value) for value in values):
                raise ValueError('nats budget, cap and curvature must be finite numbers')
            budget, cap_nats, curvature_nats = values
            if budget < 0 or cap_nats <= 0 or cap_nats < budget or curvature_nats < 0:
                raise ValueError('invalid nats budget, cap or curvature')
            knee, cap = (ref + budget) / ref, (ref + cap_nats) / ref
            curvature = curvature_nats * ref * ref
            if not all(math.isfinite(value) for value in (knee, cap, curvature)):
                raise ValueError('nats target cannot be represented in ratio units')
            return Target(ref, knee, cap, curvature, d, float(budget))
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
