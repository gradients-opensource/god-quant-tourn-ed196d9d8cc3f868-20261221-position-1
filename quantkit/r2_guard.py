"""Keep provisional R2 files private until the QAT worker exits cleanly."""
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from quantkit.manifest import MANIFEST_NAME, read_manifest, valid_output

FINAL = 'r2-calibrated-ema200'


def check_final(cfg, ratio, ar_ratio, state):
    import torch
    if not (cfg.ema_selected and cfg.ema is not None and cfg.ema.n > 0
            and float(os.environ.get('SN56_EMA_USE', '0')) == 200):
        raise ValueError('EMA200 was not applied')
    if ratio is None or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError('missing or invalid final calibration')
    if ar_ratio is None or not math.isfinite(ar_ratio) or not 0 < ratio < ar_ratio:
        raise ValueError(f'final calibration {ratio} did not beat AutoRound {ar_ratio}')
    for name, tensor in state.items():
        if tensor.is_floating_point():
            for part in tensor.view(-1).split(4 * 1024 * 1024):
                if not torch.isfinite(part).all() or (name.endswith('.weight_scale') and not (part > 0).all()):
                    raise ValueError(f'invalid final tensor {name}')


def check_files(task, out):
    from safetensors import safe_open
    manifest = read_manifest(out)
    names = {'config.json', 'model.safetensors'}
    if (not valid_output(out) or manifest.get('task_id') != task.task_id
            or manifest.get('track') != 'fixed' or manifest.get('version') != 1
            or len(manifest['files']) != 2 or {f['name'] for f in manifest['files']} != names
            or {p.name for p in out.iterdir()} != names | {MANIFEST_NAME}
            or out.is_symlink() or (out / MANIFEST_NAME).is_symlink()):
        raise ValueError('invalid R2 manifest or checkpoint files')
    cfg = json.loads((out / 'config.json').read_text())['quantization_config']
    weights = cfg['config_groups']['group_0']['weights']
    spec = task.spec
    if (weights['num_bits'], weights['group_size'], weights['symmetric']) != (
            spec.weight_bits, spec.group_size, spec.symmetric):
        raise ValueError('wrong R2 quantization format')
    with safe_open(str(out / 'model.safetensors'), framework='np') as f:
        keys = set(f.keys())
        packed = [k.removesuffix('.weight_packed') for k in keys if k.endswith('.weight_packed')]
        if not packed or any(p + '.weight_scale' not in keys or p + '.weight_shape' not in keys
                             or ((p + '.weight_zero_point' in keys) == spec.symmetric) for p in packed):
            raise ValueError('incomplete packed R2 weights')


def run(task, argv, worker, log, max_relaunch, min_seconds):
    # The validator sees only the expected repo. Rename on the same filesystem.
    out = task.output_dir
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_symlink() or (out.exists() and any(out.iterdir())):
        raise RuntimeError('refusing to reuse a nonempty R2 output')
    relative = out.relative_to(Path(os.environ.get('SN56_CHECKPOINTS_ROOT', '/app/checkpoints')))
    if '..' in relative.parts:
        raise ValueError('invalid checkpoint path')
    for attempt in range(max_relaunch + 1):
        with TemporaryDirectory(prefix='.r2-', dir=out.parent) as tmp:
            ledger = Path(tmp) / 'stage.json'
            env = dict(SN56_CHECKPOINTS_ROOT=tmp, SN56_LEDGER=str(ledger),
                       SN56_R2_GUARD='1', SN56_ATTEMPT=str(attempt))
            if attempt:
                for key in ('SN56_BATCH_TOKENS', 'SN56_QAT_BATCH'):
                    env[key] = str(max(1024, int(os.environ.get(key, '4096')) // 2**attempt))
            code = worker(argv, env)
            try:
                if code != 0 or not ledger.is_file() or json.loads(ledger.read_text())['stage'] != FINAL:
                    raise ValueError(f'worker exit {code}, no confirmed EMA200 final')
                staged = Path(tmp) / relative
                check_files(task, staged)
                if task.seconds_left() <= 0:
                    raise ValueError('deadline reached')
                os.replace(staged, out)
            except Exception as exc:
                log(f'R2 attempt {attempt} rejected: {exc}')
            else:
                log('R2 submitted checkpoint ready: calibrated EMA200 final')
                return 0
        if task.seconds_left() <= min_seconds:
            break
    log('R2 failed: no eligible final checkpoint, no fallback published')
    return 1
