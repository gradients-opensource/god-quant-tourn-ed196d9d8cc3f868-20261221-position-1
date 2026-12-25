import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from quantkit_r3 import setup_torch
setup_torch()
import torch
from quantkit_r3 import fixed as fx
from quantkit_r3.freeform_policy import apply_codec_defaults, train_after_grouped, use_portable_grouped
from quantkit_r3.manifest import read_manifest, valid_output, write_manifest
from quantkit_r3.modelio import LM_HEAD
from quantkit_r3.modelio import BaseModel
from quantkit_r3.modelio import is_quantised_weight
from quantkit_r3.quant import DEFAULT_CLIP_GRID
from quantkit_r3.quant import GroupQuant
from quantkit_r3.quant import quantize_rtn
from quantkit_r3.task import MixedSpec, Task
from quantkit_r3.task import load_task
SAFETY_SECONDS = float(os.environ.get('SN56_SAFETY_SECONDS', '600'))
CALIB_TOKENS = int(os.environ.get('SN56_CALIB_TOKENS', '200000'))
GPTQ_TOKENS = int(os.environ.get('SN56_GPTQ_TOKENS', '250000'))
GPTQ_CLIP = (1.0, 0.95, 0.9, 0.85, 0.8)
BIG_PARAMS = float(os.environ.get('SN56_BIG_PARAMS', '3e9'))
FIXED_BIG_PARAMS = float(os.environ.get('SN56_FIXED_BIG_PARAMS', os.environ.get('SN56_BIG_PARAMS', '5e9')))

def log(msg: str) -> None:
    print(f"[quantkit_r3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def attempt() -> int:
    return int(os.environ.get('SN56_ATTEMPT', '0'))

def v0_only() -> bool:
    return os.environ.get('SN56_V0_ONLY') == '1'

def fault(point: str) -> None:
    import signal
    for spec in filter(None, os.environ.get('SN56_TEST_FAULT', '').split(',')):
        where, action = spec.split(':', 1)
        action, _, only = action.partition('@')
        if where != point or (only and int(only) != attempt()):
            continue
        sys.stdout.flush()
        if action == 'hang':
            while True:
                time.sleep(1)
        if action == 'trained':
            from quantkit_r3.manifest import note_stage
            note_stage('trained')
            action = 'SIGSEGV'
        os.kill(os.getpid(), getattr(signal, action))

def device() -> str:
    return 'cuda' if torch.cuda.is_available() else 'cpu'

def search_enabled(task: Task) -> bool:
    has_calib = task.calibration_path is not None and task.calibration_path.exists()
    return has_calib and (device() == 'cuda' or os.environ.get('SN56_CPU_SEARCH') == '1')

def make_scorer(task: Task):
    from quantkit_r3.calib import CalibScorer
    from quantkit_r3.calib import load_calibration
    examples = load_calibration(task.calibration_path, max_tokens=CALIB_TOKENS)
    scorer = CalibScorer(task.model_dir, examples)
    log(f'calibration: {len(examples)} examples, reference loss {scorer.reference:.5f}')
    return scorer

def gptq_samples(task: Task, max_tokens: int):
    from transformers import AutoTokenizer
    from quantkit_r3.data import load_samples
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    try:
        seed = int(os.environ.get('SN56_SEED', '0'))
        samples = load_samples(task.dataset_path, task.dataset_type, tok, max_tokens=max_tokens, seed=seed, exclude=task.calibration_path, log=log)
    except Exception as e:
        log(f'train split unusable for GPTQ: {e}')
        samples = []
    log(f'gptq samples: {len(samples)} sequences, {sum((s.shape[1] for s in samples))} tokens')
    return samples

def run_gptq(scorer, samples, choose, on_result):
    from quantkit_r3.gptq import quantise_model
    quantise_model(scorer.model, samples, choose, on_result, log=lambda m: None)

def run_fixed(task: Task, base: BaseModel) -> None:
    spec = task.spec
    if spec is None:
        raise ValueError('fixed task without --quant-spec / QUANT_SPEC')
    if isinstance(spec, MixedSpec):
        from quantkit_r3.mixed import run_mixed
        run_mixed(task, base, log)
        return
    dev = device()
    log(f"fixed W{spec.weight_bits} g{spec.group_size} {('sym' if spec.symmetric else 'asym')} on {dev}")
    fault('v0only' if v0_only() else 'start')
    rtn: dict[str, GroupQuant] = {}

    def rtn_q(name, w):
        gq = quantize_rtn(w.to(dev), spec.weight_bits, spec.group_size, spec.symmetric, DEFAULT_CLIP_GRID)
        rtn[name] = gq
        return gq
    if device() == 'cuda' and os.environ.get('SN56_QAT', '1') == '1' and (base.n_params() <= FIXED_BIG_PARAMS) and (not v0_only()):
        try:
            from quantkit_r3.qat_run import prefetch_examples
            prefetch_examples(task, log)
        except Exception as e:
            log(f'data prefetch not started ({type(e).__name__}: {e})')
    if attempt() > 0 and valid_output(task.output_dir):
        fx.build_state_dict(base, spec, rtn_q)
        log(f'relaunch {attempt()}: an output is published already; keeping it instead of RTN')
    else:
        files = fx.write_checkpoint(base, spec, fx.build_state_dict(base, spec, rtn_q), task.output_dir)
        write_manifest(task.output_dir, task.task_id, 'fixed', files, stage='v0')
        log('fixed RTN candidate published')
    if v0_only():
        return
    fault('v0')
    if device() == 'cuda' and os.environ.get('SN56_QAT', '1') == '1':
        try:
            if base.n_params() > FIXED_BIG_PARAMS:
                from quantkit_r3.block_run import run_block_fixed
                from quantkit_r3.e2e_run import run_e2e_fixed
                if os.environ.get('SN56_E2E', '1') == '1':
                    try:
                        if run_e2e_fixed(task, base, spec, log):
                            return
                    except Exception as e:
                        log(f'end-to-end training failed ({type(e).__name__}: {e}); block-wise instead')
                        traceback.print_exc()
                    gc.collect()
                    torch.cuda.empty_cache()
                if run_block_fixed(task, base, spec, log):
                    return
            else:
                from quantkit_r3.qat_run import run_qat_fixed
                if run_qat_fixed(task, base, spec, log):
                    return
        except Exception as e:
            log(f'QAT failed ({type(e).__name__}: {e}); falling back to GPTQ')
            traceback.print_exc()
            qat_failed = True
        else:
            qat_failed = False
        # One more QAT attempt without AutoRound when the first one raised with time to spare (12-14 R2: W3 sym, the
        # AutoRound graph path raised on its first layer at 37 s and the task kept RTN for the remaining 59 minutes).
        retry_min = float(os.environ.get('SN56_QAT_RETRY_MIN_S', '900'))
        if (qat_failed and base.n_params() <= FIXED_BIG_PARAMS and task.seconds_left() > retry_min
                and os.environ.get('SN56_QAT_RETRY', '1') == '1'):
            gc.collect()
            torch.cuda.empty_cache()
            os.environ['SN56_FIXED_AUTOROUND'] = '0'
            log(f'QAT retry without AutoRound ({task.seconds_left():.0f} s left)')
            try:
                from quantkit_r3.qat_run import run_qat_fixed
                if run_qat_fixed(task, base, spec, log):
                    return
            except Exception as e:
                log(f'QAT retry failed ({type(e).__name__}: {e})')
                traceback.print_exc()
    if not search_enabled(task) or task.seconds_left() < SAFETY_SECONDS:
        return
    if spec.symmetric:
        log('symmetric spec: GPTQ path is asymmetric-only for now, keeping RTN')
        return
    scorer = make_scorer(task)
    for name, gq in rtn.items():
        scorer.set_weight(name, gq.dequant().to(torch.bfloat16))
    r_rtn = scorer.ratio()
    scorer.restore()
    log(f'RTN calibration r {r_rtn:.4f}')
    samples = gptq_samples(task, GPTQ_TOKENS)
    if not samples or task.seconds_left() < SAFETY_SECONDS:
        return
    results: dict[str, GroupQuant] = {}

    def choose(name):
        if name in rtn:
            return (spec.weight_bits, spec.group_size, 'ct', GPTQ_CLIP)
        return None

    def on_result(name, res):
        results[name] = GroupQuant(res.q.cpu(), res.scale.cpu(), res.zero.cpu(), spec.weight_bits, spec.group_size)
        scorer.set_weight(name, res.deq.to(torch.bfloat16))
    t0 = time.time()
    run_gptq(scorer, samples, choose, on_result)
    r_gptq = scorer.ratio()
    log(f'GPTQ calibration r {r_gptq:.4f} ({len(results)} tensors, {time.time() - t0:.0f} s)')
    if r_gptq < r_rtn and len(results) == len(rtn):
        files = fx.write_checkpoint(base, spec, fx.build_state_dict(base, spec, lambda n, w: results[n]), task.output_dir)
        write_manifest(task.output_dir, task.task_id, 'fixed', files)
        log('fixed GPTQ candidate published')

def llama2_family(task: Task, base: BaseModel) -> bool:
    try:
        cfg = json.loads((Path(task.model_dir) / 'config.json').read_text())
    except (OSError, ValueError):
        return False
    return cfg.get('model_type') == 'llama' and 32000 <= int(cfg.get('vocab_size') or 0) <= 32100 and (base.n_params() > BIG_PARAMS)

def freeform_path(task: Task, base: BaseModel) -> str:
    want = os.environ.get('SN56_FREEFORM_PATH', 'auto')
    if want == 'auto':
        if llama2_family(task, base):
            for k, v in (('SN56_E8', '1'), ('SN56_BITS', os.environ.get('SN56_AUTO_LEGACY_BITS', '1.45')), ('SN56_AUTO_LEGACY', '1')):
                os.environ.setdefault(k, v)
            log(f"freeform path: legacy (auto: Llama-2 family, E8 at {os.environ['SN56_BITS']} bits)")
            return 'legacy'
        want = 'sep'
    if want != 'sep':
        return 'legacy'
    try:
        from quantkit_r3.sep_freeform import supported
        ok, why = supported(task, base, BIG_PARAMS)
    except Exception as e:
        ok, why = (False, f'check failed: {type(e).__name__}: {e}')
    if ok and attempt() >= 2:
        ok, why = (False, f'relaunch {attempt()} (sep crashed twice)')
    log(f"freeform path: {('sep' if ok else 'legacy (' + why + ')')}")
    return 'sep' if ok else 'legacy'

def run_sep(task: Task, base: BaseModel, state: dict, publish, *, handoff=None, score_ceiling=math.inf) -> bool:
    import shutil
    from quantkit_r3.sep_freeform import run_sep_freeform
    if attempt() == 1:
        os.environ.setdefault('SEP_STATS_BATCH', '2048')
        os.environ.setdefault('SEP_BATCH', '1024')

    def publish_payload(src):
        nm = f"payload-{state['n']:04d}.qkf"
        state['n'] += 1
        shutil.move(str(src), str(task.output_dir / nm))
        sz = (task.output_dir / nm).stat().st_size
        publish(nm, sz)
        log(f'freeform sep published: {nm} {sz} bytes ({8 * sz / base.n_params():.3f} bits/param)')
        return sz
    n0 = state['n']
    try:
        if run_sep_freeform(task, base, log, publish_payload, fallback_bytes=float(state['size']), handoff=handoff,
                            score_ceiling=score_ceiling):
            return True
        log('sep published nothing')
    except Exception as e:
        log(f'sep failed ({type(e).__name__}: {e}); ' + ('keeping its published output' if state['n'] > n0 else 'nothing from sep published'))
        traceback.print_exc()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if state['n'] > n0:
        return True
    left = task.seconds_left()
    if left < float(os.environ.get('SN56_SEP_LEGACY_MIN_S', '1200')):
        log(f'{left:.0f} s left: keeping the fallback (no legacy path)')
        return True
    log(f'{left:.0f} s left: the legacy freeform path')
    return False

def run_freeform(task: Task, base: BaseModel) -> None:
    portable_grouped = use_portable_grouped(task) and base.is_bf16()
    with apply_codec_defaults(task) as defaults:
        if defaults:
            log(f'freeform codecs selected for {task.target.budget_nats:g} nats: {defaults}')
        _run_freeform(task, base, portable_grouped=portable_grouped)


def _select_grouped(task, base, state, publish, *, first_write_seconds):
    from quantkit_r3 import ffq, grouped_search

    incumbent_score = math.log(state['size'])
    pack_reserve = max(45.0, first_write_seconds)
    search_seconds = min(360.0, task.seconds_left() - pack_reserve - 60.0)
    if not search_enabled(task) or search_seconds < 30.0:
        return incumbent_score
    try:
        candidates = grouped_search.search(task, base, deadline=time.monotonic() + search_seconds, log=log)
        for candidate in candidates[:2]:
            if task.seconds_left() <= pack_reserve:
                break
            name = f"payload-{state['n']:04d}.qkf"
            state['n'] += 1
            path = task.output_dir / name
            size = ffq.write_bf16_planes(path, base, linear_group_quant=(candidate.bits, candidate.group_size),
                                        linear_group_affine=True, linear_group_scale_planes=True)
            measured = candidate.score(size)
            if measured < incumbent_score:
                publish(name, size)
                incumbent_score = measured
                log(f'freeform grouped calibration selected {candidate.bits} bits, group {candidate.group_size}: '
                    f'{size} bytes, log score {measured:.6f}')
            else:
                path.unlink()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        log(f'freeform grouped calibration stopped: {type(error).__name__}: {error}')
    return incumbent_score


def _run_freeform(task: Task, base: BaseModel, *, portable_grouped=False) -> None:
    from quantkit_r3 import ffq
    lossless = portable_grouped or os.environ.get('SN56_FREEFORM_LOSSLESS_BF16', '0') == '1'
    raw_mantissa_bits = os.environ.get('SN56_FREEFORM_LINEAR_MANTISSA_BITS')
    if raw_mantissa_bits is not None:
        mantissa_bits = int(raw_mantissa_bits)
        if lossless or not 0 <= mantissa_bits <= 6:
            raise ValueError('linear mantissa mode requires 0–6 bits and the lossless flag off')
    else:
        mantissa_bits = None
    raw_group_bits = os.environ.get('SN56_FREEFORM_LINEAR_GROUP_BITS')
    raw_group_size = os.environ.get('SN56_FREEFORM_LINEAR_GROUP_SIZE')
    group_affine = os.environ.get('SN56_FREEFORM_LINEAR_GROUP_AFFINE', '0') == '1'
    group_scale_planes = os.environ.get('SN56_FREEFORM_LINEAR_GROUP_SCALE_PLANES', '0') == '1'
    grouped = None
    if raw_group_bits is not None:
        if lossless or mantissa_bits is not None:
            raise ValueError('grouped linear mode cannot be combined with lossless or mantissa rounding')
        grouped = (int(raw_group_bits), int(raw_group_size) if raw_group_size is not None else 64)
        if grouped[0] not in ffq.GROUPED_LINEAR_BITS or grouped[1] not in ffq.GROUPED_LINEAR_SIZES:
            raise ValueError('grouped linear mode requires 5–8 bits and group size 64/128/256')
    elif raw_group_size is not None:
        raise ValueError('SN56_FREEFORM_LINEAR_GROUP_SIZE requires SN56_FREEFORM_LINEAR_GROUP_BITS')
    elif group_affine:
        raise ValueError('SN56_FREEFORM_LINEAR_GROUP_AFFINE requires SN56_FREEFORM_LINEAR_GROUP_BITS')
    elif group_scale_planes:
        raise ValueError('SN56_FREEFORM_LINEAR_GROUP_SCALE_PLANES requires SN56_FREEFORM_LINEAR_GROUP_BITS')
    cpu_recipe = lossless or mantissa_bits is not None or grouped is not None
    dev = 'cpu' if cpu_recipe else device()
    state = {'n': 0, 'name': None, 'size': None}

    def publish(path_name, size):
        write_manifest(task.output_dir, task.task_id, 'freeform', [path_name])
        if state['name'] and state['name'] != path_name:
            (task.output_dir / state['name']).unlink(missing_ok=True)
        state['name'], state['size'] = (path_name, size)
    initial_time = time.monotonic()
    old = read_manifest(task.output_dir) if attempt() > 0 and valid_output(task.output_dir) else None
    if old is not None:
        e = old['files'][0]
        state.update(name=e['name'], size=int(e['bytes']), n=attempt() * 1000)
        log(f"relaunch {attempt()}: keeping the published {e['name']} ({e['bytes']} bytes)")
    else:
        name = f"payload-{state['n']:04d}.qkf"
        state['n'] += 1
        if lossless:
            size = ffq.write_lossless_bf16(task.output_dir / name, base)
        elif mantissa_bits is not None:
            size = ffq.write_bf16_planes(task.output_dir / name, base, linear_mantissa_bits=mantissa_bits)
        elif grouped is not None:
            size = ffq.write_bf16_planes(task.output_dir / name, base, linear_group_quant=grouped,
                                        linear_group_affine=group_affine, linear_group_scale_planes=group_scale_planes)
        else:
            size = ffq.write_fallback(task.output_dir / name, base, dev)
        write_manifest(task.output_dir, task.task_id, 'freeform', [name], stage='v0')
        state['name'], state['size'] = (name, size)
        if lossless:
            recipe = 'lossless BF16'
        elif mantissa_bits is not None:
            recipe = f'BF16 with {mantissa_bits} linear mantissa bits'
        elif grouped is not None:
            parameters = 'BF16 scales and offsets' if group_affine else 'BF16 scales'
            recipe = f'{grouped[0]}-bit linear weights with groups of {grouped[1]} and {parameters}'
        else:
            recipe = 'fallback'
        log(f'freeform {recipe}: {size} bytes ({8 * size / base.n_params():.3f} bits/param)')
    if v0_only() or os.environ.get('SN56_QAT', '1') != '1':
        return

    ceiling = math.inf

    def write_trained(linears, tables, extra, *, penalty):
        nonlocal ceiling
        nm = f"payload-{state['n']:04d}.qkf"
        state['n'] += 1
        path = task.output_dir / nm
        try:
            sz = ffq.write(path, base, linears, tables, extra=extra)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        if math.isfinite(ceiling):
            # Legacy optimisers choose when to encode using an estimated size.
            # Reprice the encoded file with the same buffered loss penalty.
            score = math.log(sz) + math.log(penalty) if sz > 0 and penalty >= 1 else math.inf
            if not score < ceiling:
                log(f'low-budget QAT kept incumbent: {sz} bytes, log score {score:.6f} vs {ceiling:.6f}')
                path.unlink(missing_ok=True)
                return None
            ceiling = score
        publish(nm, sz)
        log(f'freeform trained: {sz} bytes ({8 * sz / base.n_params():.3f} bits/param)')
        return sz

    if cpu_recipe:
        if not portable_grouped:
            return
        ceiling = _select_grouped(task, base, state, publish, first_write_seconds=time.monotonic() - initial_time)
        budget = task.target.budget_nats
        refine_flag = 'SN56_R3_ZERO_REFINE' if budget == 0 else 'SN56_R3_LOW_BUDGET_REFINE'
        if not train_after_grouped(task):
            if (os.environ.get(refine_flag) == '1' and task.seconds_left() > SAFETY_SECONDS
                    and device() == 'cuda' and freeform_path(task, base) == 'sep'):
                run_sep(task, base, state, publish, score_ceiling=ceiling)
            return
        dev = device()
        if (dev != 'cuda' or not search_enabled(task) or task.seconds_left() <= SAFETY_SECONDS
                or os.getenv(refine_flag) == '0'):
            log(f'low-budget QAT skipped: {dev}, {task.seconds_left():.0f}s left, retaining grouped fallback')
            return
        gc.collect()
        torch.cuda.empty_cache()
        log(f'low-budget QAT: budget {budget:g} nats, fallback {state["size"]} bytes, '
            f'log score {ceiling:.6f}, {task.seconds_left():.0f}s left')
    if dev != 'cuda':
        if os.environ.get('SN56_CPU_SEP') == '1' and freeform_path(task, base) == 'sep':
            run_sep(task, base, state, publish)
        return
    from quantkit_r3.block_run import run_block_freeform
    from quantkit_r3.data import FreeformHandoff
    from quantkit_r3.qat_run import run_qat_freeform
    handoff = FreeformHandoff() if os.environ.get('SN56_FREEFORM_HANDOFF') == '1' else None
    if freeform_path(task, base) == 'sep' and run_sep(task, base, state, publish, handoff=handoff, score_ceiling=ceiling):
        return
    try:
        if (base.n_params() > BIG_PARAMS or os.environ.get('SN56_FORCE_E2E') == '1') and os.environ.get('SN56_E2E', '1') == '1':
            from quantkit_r3.e2e_run import run_e2e_freeform
            from quantkit_r3.e2e_run import SlackToSep
            try:
                if run_e2e_freeform(task, base, log, write_trained, fallback_mb=state['size'] / 1000000.0,
                                    handoff=handoff, guarded=math.isfinite(ceiling)):
                    return
            except SlackToSep:
                gc.collect()
                torch.cuda.empty_cache()
                run_sep(task, base, state, publish, score_ceiling=ceiling)
                return
            except Exception as e:
                log(f'end-to-end training failed ({type(e).__name__}: {e}); block-wise instead')
                traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
            left = task.seconds_left()
            if left < float(os.environ.get('SN56_LEGACY_RETRY_MIN_S', '900')):
                log(f'{left:.0f} s left after the end-to-end path: no block-wise retry, keeping the published output')
                return
        if base.n_params() > BIG_PARAMS:
            run_block_freeform(task, base, log, write_trained, fallback_mb=state['size'] / 1000000.0, handoff=handoff)
        else:
            run_qat_freeform(task, base, log, write_trained, fallback_mb=state['size'] / 1000000.0)
    except Exception as e:
        log(f'freeform QAT failed ({type(e).__name__}: {e}); keeping the fallback')
        traceback.print_exc()

def main(argv: list[str] | None=None) -> int:
    started = float(os.environ.get('SN56_STARTED_AT', time.time()))
    task = load_task(argv, started_at=started)
    log(f'task {task.task_id} {task.task_type} model {task.model} budget {(task.deadline - started) / 3600:.2f} h' + (f', attempt {attempt()} with {task.seconds_left() / 3600:.2f} h left' if attempt() else ''))
    if task.target is not None:
        t = task.target
        log(f'quant target: reference loss {t.reference_loss:.5f}, knee {t.knee}, cap {t.cap}, curvature {t.curvature}; fields {sorted(t.raw)}')
    task.output_dir.mkdir(parents=True, exist_ok=True)
    from quantkit_r3 import timeline
    if os.environ.get('SN56_TIMELINE_DIR'):
        timeline.start_all(log)
    timeline.set_phase('load')
    base = BaseModel(task.model_dir)
    log(f'input model: {base.n_params() / 1000000000.0:.3f} B params, tied={base.tied}, {len(base.names)} tensors')
    from quantkit_r3 import budget
    priced = budget.read()
    if priced is not None:
        log(f"validator's baseline stats: {priced.line()}")
    try:
        if task.is_fixed:
            run_fixed(task, base)
        else:
            from quantkit_r3.challengers.gate import run_with_challengers

            if train_after_grouped(task) and base.is_bf16():
                # Give QAT the full remaining window, including the 6-minute
                # challengers reservation. QAT accounts for its own export.
                run_freeform(task, base)
            else:
                run_with_challengers(task, base, run_freeform, log)
    except Exception:
        traceback.print_exc()
        if not (task.output_dir / 'quant_manifest.json').exists():
            return 1
    finally:
        try:
            from quantkit_r3.mfu import budget_report
            import torch
            budget_report(started, task.deadline, log, os.environ.get('SN56_RANK1_BUDGET'), n_gpus=torch.cuda.device_count() if torch.cuda.is_available() else 1)
        except Exception as e:
            log(f'budget report failed ({type(e).__name__}: {e})')
    return 0
if __name__ == '__main__':
    sys.exit(main())
