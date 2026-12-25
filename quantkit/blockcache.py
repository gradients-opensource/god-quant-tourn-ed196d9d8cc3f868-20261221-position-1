import os
from pathlib import Path
import torch

def _dir() -> Path:
    return Path(os.environ.get('SN56_BLOCK_DIR', '/blockcache'))

@torch.no_grad()
def fingerprint(model, names, **settings) -> dict:
    ps = dict(model.named_parameters())
    shapes = {n: list(ps[n].shape) for n in names}
    probe = [names[0], names[-1]]
    return dict(model_type=model.config.model_type, layers=len(model.model.layers), vocab=model.config.vocab_size, shapes=shapes, wsum={n: float(ps[n].detach().double().sum()) for n in probe}, env={k: os.environ.get(k, '') for k in ('SN56_BITS', 'SN56_SEED')}, **settings)

def save(model, exports: dict, meta: dict, r_block, log=print) -> None:
    name = os.environ.get('SN56_BLOCK_SAVE')
    if not name:
        return
    path = _dir() / f'{name}.pt'
    norms = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if 'norm' in n}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        torch.save(dict(meta=meta, exports=exports, norms=norms, r_block=r_block), tmp)
        tmp.replace(path)
        log(f'block-wise result saved to {path} ({path.stat().st_size / 2 ** 30:.1f} GB)')
    except OSError as e:
        log(f'could not save the block-wise result ({e})')
        return
    if os.environ.get('SN56_BLOCK_ONLY') == '1':
        log('SN56_BLOCK_ONLY: stopping after the saved block-wise stage')
        raise SystemExit(0)

@torch.no_grad()
def load(model, meta: dict, log=print):
    name = os.environ.get('SN56_BLOCK_LOAD')
    if not name:
        return None
    path = _dir() / f'{name}.pt'
    if not path.exists():
        log(f'SN56_BLOCK_LOAD: no {path}; running the block-wise stage')
        return None
    d = torch.load(path, map_location='cpu', weights_only=False)
    if d['meta'] != meta:
        bad = sorted((k for k in set(d['meta']) | set(meta) if d['meta'].get(k) != meta.get(k)))
        log(f"SN56_BLOCK_LOAD: {path} was saved for a different setup ({', '.join(bad)}); running the block-wise stage")
        return None
    ps = dict(model.named_parameters())
    for n, gq in d['exports'].items():
        w = ps[n]
        w.copy_(gq.dequant().to(w.dtype).view_as(w))
    for n, t in d['norms'].items():
        ps[n].copy_(t)
    log(f"block-wise result loaded from {path} (r {d['r_block']}); block-wise stage skipped")
    return (d['exports'], d['r_block'])
