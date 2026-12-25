"""Isolated GPU worker. Reads training and public calibration data only."""

import gc
import json
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM

from quantkit_p45.calib import load_calibration
from quantkit_p45.sep import CalibBatches

from .gate import Rule, improves


def build(work):
    src = Path(__file__).resolve().parents[2] / "decoder"
    for var, files in [("QSO", ["q.c", "bf16_ans.c"]), ("CELLS_SO", ["cells.c"])]:
        dest = work / (var + ".so")
        subprocess.run(
            [
                "gcc",
                "-shared",
                "-fPIC",
                "-O3",
                *[str(src / f) for f in files],
                "-o",
                str(dest),
                "-lm",
            ],
            check=True,
        )
        os.environ[var] = str(dest)


@torch.no_grad()
def load(model, tensors, verify=False):
    params = dict(model.named_parameters())
    if (
        getattr(model.config, "tie_word_embeddings", False)
        and "lm_head.weight" not in params
    ):
        head = tensors.pop("lm_head.weight", None)
        if head is not None and not torch.equal(
            head, tensors["model.embed_tokens.weight"]
        ):
            raise ValueError("invalid tie")
    if tensors.keys() != params.keys():
        raise ValueError("different keys")
    for k, w in params.items():
        x = tensors.pop(k)
        if w.shape != x.shape or x.dtype != w.dtype:
            raise ValueError(k)
        if verify and not torch.equal(w, x.to(w.device)):
            raise ValueError("restored model mismatch " + k)
        w.copy_(x)


def measured_size(task, path):
    meta = {
        "version": 1,
        "task_id": task.task_id,
        "track": "freeform",
        "files": [{"name": path.name, "bytes": path.stat().st_size}],
    }
    # Common decoder and repository costs are identical for every option in this build.
    return path.stat().st_size + len(json.dumps(meta, separators=(",", ":")).encode())


def main(work):
    started = time.monotonic()
    task = SimpleNamespace(**json.loads((work / "job.json").read_text()))
    for k in ("calibration_path", "model_dir", "dataset_path", "output_dir"):
        setattr(task, k, Path(getattr(task, k)))
    rule = Rule(**task.rule)
    torch.set_num_threads(2)
    torch.manual_seed(122056)
    if os.getenv("SN56_COMPARE_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(
            float(os.environ["SN56_COMPARE_FRACTION"])
        )
    build(work)
    from decoder import decode, l241

    from .compact import compact
    from .train import target_for, train, vocab

    rows = load_calibration(task.calibration_path)
    random.Random(122056).shuffle(rows)
    unique = {}
    for r in rows:
        unique.setdefault(tuple(r["input_ids"]), r)
    rows = list(unique.values())
    if len(rows) < 80:
        raise ValueError("insufficient independent calibration")
    cb = CalibBatches(rows[48:], "cuda", max_tokens=8192, chunk=512)
    source = task.output_dir / task.incumbent
    model = (
        AutoModelForCausalLM.from_pretrained(
            task.model_dir,
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
        )
        .eval()
        .requires_grad_(False)
    )
    ref = cb.losses(model)

    def assess(path):
        result = rule.assess(measured_size(task, path), ref, cb.losses(model))
        print(
            "ASSESS",
            path.name,
            cb.n,
            result,
            "seconds",
            round(time.monotonic() - started, 1),
        )
        return result

    # Skip QAT when even the projected cost of non-vocabulary matrices exceeds the file.
    body = sum(
        target_for(k) * p.numel() / 8
        for k, p in model.named_parameters()
        if p.ndim == 2 and not vocab(k)
    )
    needed = sum(p.numel() for p in model.parameters()) * 5 + 8_000_000_000
    leech = work / "weights.l241"
    candidate = None
    if body < source.stat().st_size and torch.cuda.mem_get_info()[0] > needed:
        try:
            train(task, model, rows[:48], leech)
            gc.collect()
            torch.cuda.empty_cache()
            load(model, l241.restore(leech), verify=True)
            candidate = assess(leech)
        except Exception:  # noqa: BLE001 - a failed optional codec leaves QKF2 eligible
            traceback.print_exc()
            model.requires_grad_(False)
            model.zero_grad(set_to_none=True)
    else:
        print("SKIP Leech24 estimated body bytes", int(body), "memory needed", needed)
    load(model, decode.restore_qkf(source))
    old = assess(source)
    best = old

    def consider(path, result):
        nonlocal best
        if improves(best, result) and improves(old, result):
            temp = work / "decision.tmp"
            temp.write_text(
                json.dumps(
                    {
                        "name": path.name,
                        "old": old,
                        "new": result,
                        "bytes": path.stat().st_size,
                    }
                )
            )
            temp.replace(work / "decision.json")
            best = result
            print("SELECT", path.name)

    if candidate:
        consider(leech, candidate)
    dest = work / "compact.qkf"
    compact(task, rows[:48], source, dest)
    load(model, decode.restore_qkf(dest))
    consider(dest, assess(dest))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
