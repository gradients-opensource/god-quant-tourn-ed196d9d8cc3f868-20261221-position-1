"""Save the block-wise stage's result once and start later runs' end-to-end stage from it (tests only).

    SN56_BLOCK_SAVE=<name>   after the block-wise stage, write <dir>/<name>.pt (exports, trained norms, its r)
    SN56_BLOCK_LOAD=<name>   skip the block-wise stage and restore <dir>/<name>.pt (refused on any mismatch)
    SN56_BLOCK_DIR           default /blockcache (the sim mounts a shared writable volume there)
    SN56_BLOCK_ONLY=1        with SN56_BLOCK_SAVE: exit right after saving (a save run then costs ~25 min, not the budget)

An 8B block-wise stage takes ~22 minutes; with a saved one, end-to-end changes (speed, MFU, loss ideas) can be tried in
a few minutes per run. The file is only reused for the same input model (shapes and a weight fingerprint), the same
track and format settings; time budgets are not part of the key, so save from a run with the real budget. Never set
these in a tournament run: it would skip work the result depends on."""

import os
from pathlib import Path

import torch


def _dir() -> Path:
    return Path(os.environ.get("SN56_BLOCK_DIR", "/blockcache"))


@torch.no_grad()
def fingerprint(model, names, **settings) -> dict:
    """What a saved block-wise result depends on: the input model (shapes + exact weight sums of two tensors) and the
    track/format settings passed by the caller. Compute it before the block-wise stage changes the weights."""
    ps = dict(model.named_parameters())
    shapes = {n: list(ps[n].shape) for n in names}
    probe = [names[0], names[-1]]
    return dict(model_type=model.config.model_type, layers=len(model.model.layers), vocab=model.config.vocab_size,
                shapes=shapes, wsum={n: float(ps[n].detach().double().sum()) for n in probe},
                env={k: os.environ.get(k, "") for k in ("SN56_BITS", "SN56_SEED")}, **settings)


def save(model, exports: dict, meta: dict, r_block, log=print) -> None:
    name = os.environ.get("SN56_BLOCK_SAVE")
    if not name:
        return
    path = _dir() / f"{name}.pt"
    norms = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "norm" in n}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(meta=meta, exports=exports, norms=norms, r_block=r_block), tmp)
        tmp.replace(path)
        log(f"block-wise result saved to {path} ({path.stat().st_size / 2**30:.1f} GB)")
    except OSError as e:  # never fail the run over a test convenience
        log(f"could not save the block-wise result ({e})")
        return
    if os.environ.get("SN56_BLOCK_ONLY") == "1":
        log("SN56_BLOCK_ONLY: stopping after the saved block-wise stage")
        raise SystemExit(0)


@torch.no_grad()
def load(model, meta: dict, log=print):
    """(exports, r_block) with the model's quantised Linears holding the dequantised levels and its norms restored, or
    None (option unset, no file, or any mismatch)."""
    name = os.environ.get("SN56_BLOCK_LOAD")
    if not name:
        return None
    path = _dir() / f"{name}.pt"
    if not path.exists():
        log(f"SN56_BLOCK_LOAD: no {path}; running the block-wise stage")
        return None
    d = torch.load(path, map_location="cpu", weights_only=False)
    if d["meta"] != meta:
        bad = sorted(k for k in set(d["meta"]) | set(meta) if d["meta"].get(k) != meta.get(k))
        log(f"SN56_BLOCK_LOAD: {path} was saved for a different setup ({', '.join(bad)}); running the block-wise stage")
        return None
    ps = dict(model.named_parameters())
    for n, gq in d["exports"].items():
        w = ps[n]
        w.copy_(gq.dequant().to(w.dtype).view_as(w))
    for n, t in d["norms"].items():
        ps[n].copy_(t)
    log(f"block-wise result loaded from {path} (r {d['r_block']}); block-wise stage skipped")
    return d["exports"], d["r_block"]
