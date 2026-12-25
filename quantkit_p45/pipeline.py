"""The pipeline for both compression task types (run in a worker process by quantkit.cli, the container entrypoint).

Rule one: a valid output with a manifest exists as early as possible, and every later candidate replaces it
atomically, so a kill at the deadline always uploads the best finished candidate.

Search (GPU, or SN56_CPU_SEARCH=1 for local tests) measures each candidate's r on the calibration rows with
the same engine as the bf16 reference; GPTQ Hessians come from the train split, never from those rows.
"""

import gc
import os
import sys
import time
import traceback

from quantkit_p45 import setup_torch

setup_torch()
import torch  # noqa: E402

from quantkit_p45 import fixed as fx  # noqa: E402
from quantkit_p45.manifest import read_manifest, valid_output, write_manifest
from quantkit_p45.modelio import LM_HEAD
from quantkit_p45.modelio import BaseModel
from quantkit_p45.modelio import is_quantised_weight
from quantkit_p45.quant import DEFAULT_CLIP_GRID
from quantkit_p45.quant import GroupQuant
from quantkit_p45.quant import quantize_rtn
from quantkit_p45.task import Task
from quantkit_p45.task import load_task

SAFETY_SECONDS = float(os.environ.get("SN56_SAFETY_SECONDS", "600"))
CALIB_TOKENS = int(os.environ.get("SN56_CALIB_TOKENS", "200000"))
GPTQ_TOKENS = int(os.environ.get("SN56_GPTQ_TOKENS", "250000"))
GPTQ_CLIP = (1.0, 0.95, 0.9, 0.85, 0.8)
BIG_PARAMS = float(os.environ.get("SN56_BIG_PARAMS", "3e9"))  # above this: block-wise / lean-optimiser paths


def log(msg: str) -> None:
    print(f"[quantkit {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def attempt() -> int:
    """0 for the first worker; the keeper (quantkit.cli) relaunches after a crash with 1, 2, ..."""
    return int(os.environ.get("SN56_ATTEMPT", "0"))


def v0_only() -> bool:
    """The keeper's last resort: publish the quick candidate and stop."""
    return os.environ.get("SN56_V0_ONLY") == "1"


def fault(point: str) -> None:
    """Tests only (tests/test_keeper.py): SN56_TEST_FAULT="point:ACTION[@attempt],..." makes the worker fail at a point
    of the pipeline the way real failures do. Points: start, v0 (after the quick candidate), v0only (start of the
    keeper's last-resort worker). Actions: a signal name (SIGSEGV, SIGKILL, ...), hang (until killed), trained (mark the
    ledger as if a trained candidate were published, then SIGSEGV)."""
    import signal

    for spec in filter(None, os.environ.get("SN56_TEST_FAULT", "").split(",")):
        where, action = spec.split(":", 1)
        action, _, only = action.partition("@")
        if where != point or (only and int(only) != attempt()):
            continue
        sys.stdout.flush()
        if action == "hang":
            while True:
                time.sleep(1)
        if action == "trained":
            from quantkit_p45.manifest import note_stage

            note_stage("trained")
            action = "SIGSEGV"
        os.kill(os.getpid(), getattr(signal, action))


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def search_enabled(task: Task) -> bool:
    has_calib = task.calibration_path is not None and task.calibration_path.exists()
    return has_calib and (device() == "cuda" or os.environ.get("SN56_CPU_SEARCH") == "1")


def make_scorer(task: Task):
    from quantkit_p45.calib import CalibScorer
    from quantkit_p45.calib import load_calibration

    examples = load_calibration(task.calibration_path, max_tokens=CALIB_TOKENS)
    scorer = CalibScorer(task.model_dir, examples)
    log(f"calibration: {len(examples)} examples, reference loss {scorer.reference:.5f}")
    return scorer


def gptq_samples(task: Task, max_tokens: int):
    from transformers import AutoTokenizer

    from quantkit_p45.data import load_samples

    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    try:
        seed = int(os.environ.get("SN56_SEED", "0"))  # local noise studies only
        samples = load_samples(task.dataset_path, task.dataset_type, tok, max_tokens=max_tokens, seed=seed, exclude=task.calibration_path, log=log)
    except Exception as e:  # unreadable train split: fall back to nothing, the caller skips GPTQ
        log(f"train split unusable for GPTQ: {e}")
        samples = []
    log(f"gptq samples: {len(samples)} sequences, {sum(s.shape[1] for s in samples)} tokens")
    return samples


def run_gptq(scorer, samples, choose, on_result):
    from quantkit_p45.gptq import quantise_model

    quantise_model(scorer.model, samples, choose, on_result, log=lambda m: None)


# ---------------------------------------------------------------- fixed


def run_fixed(task: Task, base: BaseModel) -> None:
    spec = task.spec
    if spec is None:
        raise ValueError("fixed task without --quant-spec / QUANT_SPEC")
    dev = device()
    log(f"fixed W{spec.weight_bits} g{spec.group_size} {'sym' if spec.symmetric else 'asym'} on {dev}")
    fault("v0only" if v0_only() else "start")
    rtn: dict[str, GroupQuant] = {}

    def rtn_q(name, w):
        gq = quantize_rtn(w.to(dev), spec.weight_bits, spec.group_size, spec.symmetric, DEFAULT_CLIP_GRID)
        rtn[name] = gq
        return gq

    if attempt() > 0 and valid_output(task.output_dir):
        fx.build_state_dict(base, spec, rtn_q)  # the RTN levels for the GPTQ path below; the published output stays
        log(f"relaunch {attempt()}: an output is published already; keeping it instead of RTN")
    else:
        files = fx.write_checkpoint(base, spec, fx.build_state_dict(base, spec, rtn_q), task.output_dir)
        write_manifest(task.output_dir, task.task_id, "fixed", files, stage="v0")
        log("fixed RTN candidate published")
    if v0_only():
        return
    fault("v0")
    if device() == "cuda" and os.environ.get("SN56_QAT", "1") == "1":
        try:
            if base.n_params() > BIG_PARAMS:
                from quantkit_p45.block_run import run_block_fixed
                from quantkit_p45.e2e_run import run_e2e_fixed

                if os.environ.get("SN56_E2E", "1") == "1":
                    try:
                        if run_e2e_fixed(task, base, spec, log):
                            return
                    except Exception as e:
                        log(f"end-to-end training failed ({type(e).__name__}: {e}); block-wise instead")
                        traceback.print_exc()
                    gc.collect()
                    torch.cuda.empty_cache()
                if run_block_fixed(task, base, spec, log):
                    return
            else:
                from quantkit_p45.qat_run import run_qat_fixed

                if run_qat_fixed(task, base, spec, log):
                    return
        except Exception as e:
            log(f"QAT failed ({type(e).__name__}: {e}); falling back to GPTQ")
            traceback.print_exc()
    if not search_enabled(task) or task.seconds_left() < SAFETY_SECONDS:
        return
    if spec.symmetric:
        log("symmetric spec: GPTQ path is asymmetric-only for now, keeping RTN")
        return
    scorer = make_scorer(task)
    for name, gq in rtn.items():
        scorer.set_weight(name, gq.dequant().to(torch.bfloat16))
    r_rtn = scorer.ratio()
    scorer.restore()
    log(f"RTN calibration r {r_rtn:.4f}")
    samples = gptq_samples(task, GPTQ_TOKENS)
    if not samples or task.seconds_left() < SAFETY_SECONDS:
        return
    results: dict[str, GroupQuant] = {}

    def choose(name):
        if name in rtn:
            return spec.weight_bits, spec.group_size, "ct", GPTQ_CLIP
        return None

    def on_result(name, res):
        results[name] = GroupQuant(res.q.cpu(), res.scale.cpu(), res.zero.cpu(), spec.weight_bits, spec.group_size)
        scorer.set_weight(name, res.deq.to(torch.bfloat16))

    t0 = time.time()
    run_gptq(scorer, samples, choose, on_result)
    r_gptq = scorer.ratio()
    log(f"GPTQ calibration r {r_gptq:.4f} ({len(results)} tensors, {time.time() - t0:.0f} s)")
    if r_gptq < r_rtn and len(results) == len(rtn):
        files = fx.write_checkpoint(base, spec, fx.build_state_dict(base, spec, lambda n, w: results[n]), task.output_dir)
        write_manifest(task.output_dir, task.task_id, "fixed", files)
        log("fixed GPTQ candidate published")


# ---------------------------------------------------------------- freeform


def freeform_path(task: Task, base: BaseModel) -> str:
    """SN56_FREEFORM_PATH=sep (default) runs quantkit.sep_freeform where it is supported (calibration rows, at most
    SN56_SEP_MAX_PARAMS = BIG_PARAMS parameters, a listed model type, first worker or first relaunch); legacy: the QAT /
    block-wise / end-to-end paths."""
    want = os.environ.get("SN56_FREEFORM_PATH", "sep")
    if want != "sep":
        return "legacy"
    try:
        from quantkit_p45.sep_freeform import supported

        ok, why = supported(task, base, BIG_PARAMS)
    except Exception as e:  # a routing check must never cost the run
        ok, why = False, f"check failed: {type(e).__name__}: {e}"
    if ok and attempt() >= 2:
        ok, why = False, f"relaunch {attempt()} (sep crashed twice)"
    log(f"freeform path: {'sep' if ok else 'legacy (' + why + ')'}")
    return "sep" if ok else "legacy"


def run_sep(task: Task, base: BaseModel, state: dict, publish) -> bool:
    """The sep flow; True when it published (keep that and stop), False to go on with the legacy path. A failure keeps
    whatever is published; the legacy path then runs only when sep published nothing and SN56_SEP_LEGACY_MIN_S remain."""
    import shutil

    from quantkit_p45.sep_freeform import run_sep_freeform

    if attempt() == 1:  # the keeper halved its micro-batches after a crash: sep's too
        os.environ.setdefault("SEP_STATS_BATCH", "2048")
        os.environ.setdefault("SEP_BATCH", "1024")

    def publish_payload(src):
        nm = f"payload-{state['n']:04d}.qkf"
        state["n"] += 1
        shutil.move(str(src), str(task.output_dir / nm))
        sz = (task.output_dir / nm).stat().st_size
        publish(nm, sz)
        log(f"freeform sep published: {nm} {sz} bytes ({8 * sz / base.n_params():.3f} bits/param)")
        return sz

    n0 = state["n"]
    try:
        if run_sep_freeform(task, base, log, publish_payload, fallback_bytes=float(state["size"])):
            return True
        log("sep published nothing")
    except Exception as e:
        log(f"sep failed ({type(e).__name__}: {e}); " + ("keeping its published output" if state["n"] > n0 else "nothing from sep published"))
        traceback.print_exc()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if state["n"] > n0:
        return True
    left = task.seconds_left()
    if left < float(os.environ.get("SN56_SEP_LEGACY_MIN_S", "1200")):
        log(f"{left:.0f} s left: keeping the fallback (no legacy path)")
        return True
    log(f"{left:.0f} s left: the legacy freeform path")
    return False


def run_freeform(task: Task, base: BaseModel) -> None:
    from quantkit_p45 import ffq

    dev = device()
    state = {"n": 0, "name": None, "size": None}

    def publish(path_name, size):
        write_manifest(task.output_dir, task.task_id, "freeform", [path_name])
        if state["name"] and state["name"] != path_name:
            (task.output_dir / state["name"]).unlink(missing_ok=True)
        state["name"], state["size"] = path_name, size

    old = read_manifest(task.output_dir) if attempt() > 0 and valid_output(task.output_dir) else None
    if old is not None:  # relaunch: keep what is published; new payloads get fresh names
        e = old["files"][0]
        state.update(name=e["name"], size=int(e["bytes"]), n=attempt() * 1000)
        log(f"relaunch {attempt()}: keeping the published {e['name']} ({e['bytes']} bytes)")
    else:
        name = f"payload-{state['n']:04d}.qkf"
        state["n"] += 1
        size = ffq.write_fallback(task.output_dir / name, base, dev)
        write_manifest(task.output_dir, task.task_id, "freeform", [name], stage="v0")
        state["name"], state["size"] = name, size
        log(f"freeform fallback: {size} bytes ({8 * size / base.n_params():.3f} bits/param)")
    if v0_only() or os.environ.get("SN56_QAT", "1") != "1":
        return
    if dev != "cuda":
        if os.environ.get("SN56_CPU_SEP") == "1" and freeform_path(task, base) == "sep":  # tests: the sep flow on CPU
            run_sep(task, base, state, publish)
        return
    from quantkit_p45.block_run import run_block_freeform
    from quantkit_p45.qat_run import run_qat_freeform

    def write_trained(linears, tables, extra):
        nm = f"payload-{state['n']:04d}.qkf"
        state["n"] += 1
        sz = ffq.write(task.output_dir / nm, base, linears, tables, extra=extra)
        publish(nm, sz)
        log(f"freeform trained: {sz} bytes ({8 * sz / base.n_params():.3f} bits/param)")
        return sz

    if freeform_path(task, base) == "sep" and run_sep(task, base, state, publish):
        return
    try:
        if (base.n_params() > BIG_PARAMS or os.environ.get("SN56_FORCE_E2E") == "1") and os.environ.get("SN56_E2E", "1") == "1":
            from quantkit_p45.e2e_run import run_e2e_freeform

            try:
                if run_e2e_freeform(task, base, log, write_trained, fallback_mb=state["size"] / 1e6):
                    return
            except Exception as e:
                log(f"end-to-end training failed ({type(e).__name__}: {e}); block-wise instead")
                traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
        (run_block_freeform if base.n_params() > BIG_PARAMS else run_qat_freeform)(task, base, log, write_trained, fallback_mb=state["size"] / 1e6)
    except Exception as e:
        log(f"freeform QAT failed ({type(e).__name__}: {e}); keeping the fallback")
        traceback.print_exc()


def main(argv: list[str] | None = None) -> int:
    started = float(os.environ.get("SN56_STARTED_AT", time.time()))  # the keeper's clock: relaunches keep the deadline
    task = load_task(argv, started_at=started)
    log(f"task {task.task_id} {task.task_type} model {task.model} budget {(task.deadline - started) / 3600:.2f} h"
        + (f", attempt {attempt()} with {task.seconds_left() / 3600:.2f} h left" if attempt() else ""))
    task.output_dir.mkdir(parents=True, exist_ok=True)
    from quantkit_p45 import timeline

    if os.environ.get("SN56_TIMELINE_DIR"):
        timeline.start_all(log)  # every visible GPU from second 0 (GPU 1 before rank 1 exists)
    timeline.set_phase("load")
    base = BaseModel(task.model_dir)
    log(f"input model: {base.n_params() / 1e9:.3f} B params, tied={base.tied}, {len(base.names)} tensors")
    from quantkit_p45 import budget

    priced = budget.read()
    if priced is not None:
        log(f"validator's baseline stats: {priced.line()}")
    try:
        if task.is_fixed:
            run_fixed(task, base)
        else:
            from quantkit_r3.challengers.gate import run_with_challengers

            run_with_challengers(task, base, run_freeform, log)
    except Exception:
        traceback.print_exc()
        if not (task.output_dir / "quant_manifest.json").exists():
            return 1
    finally:
        try:  # budget MFU over the whole task budget (container start to deadline), per rank and combined
            from quantkit_p45.mfu import budget_report

            import torch

            budget_report(started, task.deadline, log, os.environ.get("SN56_RANK1_BUDGET"),
                          n_gpus=torch.cuda.device_count() if torch.cuda.is_available() else 1)
        except Exception as e:  # noqa: BLE001  (a report must never cost the output)
            log(f"budget report failed ({type(e).__name__}: {e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
