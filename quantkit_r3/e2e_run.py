import copy
import dataclasses
import gc
import os
import random
import time
import torch
from quantkit_r3 import fixed as fx
from quantkit_r3.data import supervised_examples
from quantkit_r3.inplace import Clock, InplaceLinear, wrap_inplace
from quantkit_r3.manifest import write_manifest
from quantkit_r3.modelio import is_quantised_weight
from quantkit_r3.quant import GroupQuant
from quantkit_r3.qat import QATConfig, TeacherCache, _hidden, batches, collate, heldout_kl, mse_init, positions, train
PKL = float(os.environ.get('SN56_PKL', '0.5'))

def host_gb_available() -> float:
    vals = []
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable'):
                vals.append(int(line.split()[1]) / 2 ** 20)
    except OSError:
        pass
    try:
        lim, cur = (open('/sys/fs/cgroup/memory.max').read().strip(), int(open('/sys/fs/cgroup/memory.current').read()))
        stat = dict((l.split() for l in open('/sys/fs/cgroup/memory.stat')))
        if lim != 'max':
            vals.append((int(lim) - cur + int(stat.get('inactive_file', 0)) + int(stat.get('active_file', 0))) / 2 ** 30)
    except (OSError, ValueError):
        pass
    cap = os.environ.get('SN56_HOST_GB')
    if cap:
        vals.append(float(cap))
    return min(vals) if vals else 0.0

def mixed_ce_no_cache(mixed: bool, ce_weight: float) -> bool:
    """Opt-in: pure label CE never consumes training teacher states; other consumers retain their fill."""
    return (os.environ.get('SN56_MIXED_CE_NOCACHE', '0') == '1' and mixed and ce_weight == 1.0
            and os.environ.get('SN56_MIXED_IMPORTANCE', '0') != '1'
            and os.environ.get('SN56_GEN', '0') != '1')

def training_cache(model, examples, seconds, gb, *, skip_teacher=False, **kwargs):
    if skip_teacher:
        if kwargs.get('input_moments') is not None:
            raise ValueError('input moments require teacher forwards')
        kwargs.get('log', print)(f'mixed CE-only: skipping unused training teacher states; keeping all {len(examples)} examples')
        return TeacherCache(0.0, gpu_gb=0.0), examples
    return fill_cache(model, examples, seconds, gb, **kwargs)

@torch.no_grad()
def fill_cache(model, examples, seconds: float, gb: float, batch_tokens: int | None=None, seed: int=0, log=print, prompts: bool=False, input_moments=None):
    if batch_tokens is None:
        batch_tokens = int(os.environ.get('SN56_FILL_TOKENS', '16384'))
    dev = next(model.parameters()).device
    cache, t0 = (TeacherCache(gb), time.time())
    d_bytes = model.config.hidden_size * 2
    from quantkit_r3.mfu import Meter, attn_width, matmul_weights, trained_tokens
    meter = Meter('teacher states', dev)
    from quantkit_r3.qat import _no_packed_check
    _no_packed_check()
    n_dec, a_w, n_layers = (matmul_weights(model.model.layers, model.config), attn_width(model.config), len(model.model.layers))
    fill_max = int(os.environ.get('SN56_FILL_MAX', '0'))
    for idx in batches(examples, batch_tokens, random.Random(seed)):
        if time.time() - t0 > seconds or (fill_max and len(cache.d) + len(cache._pend_ids) >= fill_max):
            break
        ids, lab, att = collate(examples, idx, dev)
        fa, _, counts = positions(examples, idx, prompts, dev)
        if sum(counts) * d_bytes > cache.room:
            break
        if input_moments is not None:
            input_moments.set_positions(fa)
        cache.put(idx, counts, _hidden(model, ids, att, fa))
        meter.add(sum(trained_tokens(n_dec, a_w, n_layers, [len(examples[i][0]) for i in idx])))
    cache.flush()
    meter.done(log)
    have = sorted(cache.d)
    cache.d = {k: cache.d[i] for k, i in enumerate(have)}
    sub = [examples[i] for i in have]
    log(f'teacher states: {len(sub)} of {len(examples)} examples, {sum((t.numel() for t in cache.d.values())) * 2 / 2 ** 30:.1f} GB, {time.time() - t0:.0f} s')
    return (cache, sub)

def set_checkpointing(model, every: int) -> None:
    layers = model.model.layers
    if every and (not getattr(model, '_ckpt_on', False)):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.config.use_cache = False
        model._ckpt_on = True
    for i, l in enumerate(layers):
        if hasattr(l, 'gradient_checkpointing'):
            l.gradient_checkpointing = bool(every) and i % every == 0

def probe_batch(student, clock, examples, start: int=4096, log=print, extra: float=0.0) -> int:
    student.train()
    from quantkit_r3.qat import compile_layers, uncompile_layers
    if QATConfig().compile_layers and next(student.parameters()).device.type == 'cuda':
        compile_layers(student)
        set_checkpointing(student, 0)
        step_tokens = int(os.environ.get('SN56_STEP_TOKENS', '4096'))
        longest = max((len(e[0]) for e in examples))
        for bt in dict.fromkeys((start, start * 7 // 8 // 512 * 512, start * 3 // 4 // 512 * 512, start * 5 // 8 // 256 * 256, start * 9 // 16 // 256 * 256)):
            if bt < 1024 or (bt < start and (step_tokens // bt > 1 or bt < longest)):
                continue
            if _fits(student, clock, examples, bt, extra):
                log(f'micro-batch {bt} tokens, compiled layers, recompute every 0 (0 = none)')
                return bt
        if os.environ.get('SN56_COMPILE_RECOMPUTE', '1') == '1':
            for every in (2, 1):
                set_checkpointing(student, every)
                if _fits(student, clock, examples, start, extra):
                    log(f'micro-batch {start} tokens, compiled layers, recompute every {every} (0 = none)')
                    return start
        uncompile_layers(student)
        log('compiled layers do not fit: eager layers with recomputation')
    for every in (0, 2, 1):
        set_checkpointing(student, every)
        if _fits(student, clock, examples, start, extra):
            log(f'micro-batch {start} tokens, recompute every {every} (0 = none)')
            return start
    bt = start // 2
    while bt > 1024 and (not _fits(student, clock, examples, bt, extra)):
        bt //= 2
    log(f'micro-batch {bt} tokens, full recomputation')
    return bt

def probe_rows(examples, bt: int, max_rows: int=64) -> list[int]:
    lens = [len(e[0]) for e in examples]
    order = sorted((i for i in range(len(examples)) if lens[i] <= bt), key=lambda i: -lens[i])
    best, best_pad = (order[:1], lens[order[0]] if order else 0)
    for k in range(2, max_rows + 1):
        cap = bt // k
        rows = [i for i in order if lens[i] <= cap][:k]
        if len(rows) < k:
            break
        pad = k * lens[rows[0]]
        if pad > best_pad:
            best, best_pad = (rows, pad)
    return best

def _fits(student, clock, examples, bt: int, extra: float=0.0) -> bool:
    dev = next(student.parameters()).device
    idx = probe_rows(examples, bt)
    torch.cuda.reset_peak_memory_stats()
    acc, clock.accum = (clock.accum, 10 ** 9)
    try:
        ids, lab, att = collate(examples, idx, dev)
        h = student.model(input_ids=ids, use_cache=False).last_hidden_state
        peak = torch.cuda.max_memory_allocated()
        lim = float(os.environ.get('SN56_PROBE_FRAC', '0.93') or 0.93) * torch.cuda.get_device_properties(0).total_memory
        ok = peak + extra < lim
        print(f"[quantkit_r3 {time.strftime('%H:%M:%S')}] memory probe: micro-batch {bt} tokens ({len(idx)} rows x {ids.shape[1]}), forward peak {peak / 2 ** 30:.1f} GB + {extra / 2 ** 30:.1f} GB extra vs {lim / 2 ** 30:.1f} GB: {('fits' if ok else 'too big')}", flush=True)
        del h
    except torch.OutOfMemoryError:
        ok = False
    clock.accum = acc
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return ok

def _guarded(fn):

    def run(*a, **k):
        ql: dict = {}
        try:
            return fn(*a, ql=ql, **k)
        except BaseException:
            for q in ql.values():
                q.free()
            ql.clear()
            raise
    return run

def _start_replica(task, examples, seconds: float, gb: float, seed: int, log, skip_teacher_cache: bool=False):
    from quantkit_r3.pair import Replica
    from quantkit_r3.qat_run import _load

    def fill(m, stop):
        cache, ex = training_cache(m, examples, seconds, gb, seed=seed + 1, log=lambda s: log('GPU 1 ' + s), prompts=PKL > 0, skip_teacher=skip_teacher_cache)
        if os.environ.get('SN56_GEN', '0') == '1':
            from quantkit_r3.gen import grow
            grow(m, cache, ex, float(os.environ.get('SN56_GEN_SECONDS', '1e9')), stop=stop, batch=int(os.environ.get('SN56_GEN_BATCH', '64')), seed=seed + 2, prompts_kl=PKL > 0, log=lambda s: log('GPU 1 ' + s))
        return (cache, ex)
    return Replica(lambda dev: _load(task, dev.index), fill, torch.device('cuda', 1), log)

def _mirror(rep, model, ql, make, tables_of=None):
    from quantkit_r3.pair import copy_state
    B = rep.model
    tables = tables_of(B) if tables_of else {}
    out = {}
    for n, q in ql.items():
        g = GroupQuant(q.levels(), q.scale.detach().clone(), q.zero.detach().clone(), q.bits, q.group)
        out.update(wrap_inplace(B, {n: g}, lambda l, g, q=q: make(l, g, q)))
    copy_state(model, B)
    n0 = next(iter(ql))
    if not torch.equal(ql[n0].X.cpu(), out[n0].X.cpu()):
        raise RuntimeError('replica differs after the copy')
    return (out, tables)

def _pair_up(rep, model, ql, make, log, tables_of=None, timeout: float=300.0):
    if not rep.ready(timeout):
        rep.free()
        return None
    out = {}
    try:
        t0 = time.time()
        clock_b = Clock(accum=1, dev=rep.dev)
        with torch.cuda.device(rep.dev):
            out, tables = _mirror(rep, model, ql, lambda l, g, q: make(l, g, q, clock_b), tables_of)
        log(f'second GPU: replica ready in {time.time() - t0:.0f} s, {len(rep.examples)} examples of its own; GPU 1 {torch.cuda.memory_allocated(rep.dev) / 2 ** 30:.1f} GB')
        return dict(model=rep.model, ql=out, tables=list(tables.values()), clock=clock_b, examples=rep.examples, cache=rep.cache, head=rep.head, rep=rep)
    except Exception as e:
        log(f'second GPU setup failed ({type(e).__name__}: {e}); one GPU')
        for q in out.values():
            q.free()
        rep.free()
        return None

def _probe_both(model, B, clock, clock_b, ex, ex_b, start, log, extra=0.0):
    bt = probe_batch(model, clock, ex, start, log, extra)
    with torch.cuda.device(1):
        bt_b = probe_batch(B, clock_b, ex_b, bt, lambda s: None, extra)
    if bt_b < bt:
        bt = probe_batch(model, clock, ex, bt_b, log, extra)
    return bt

def _accum_extra(ql, start: int) -> float:
    if int(os.environ.get('SN56_STEP_TOKENS', '4096')) <= start:
        return 0.0
    return float(sum((2 * q.weight.numel() for q in ql.values())))

def _holdout(examples, log):
    n = int(os.environ.get('SN56_HOLDOUT', '0'))
    if n <= 0 or len(examples) < 4 * n:
        return (examples, [])
    log(f'held out {n} of {len(examples)} train examples for the overfitting check')
    return (examples[:-n], examples[-n:])

def _watcher(model, held, head, log):
    if not held:
        return (None, 0.0)
    hcache, held = fill_cache(model, held, 120.0, 4.0, log=lambda s: log('held-out ' + s), prompts=PKL > 0)
    return (lambda: heldout_kl(model, held, hcache, head, PKL), float(os.environ.get('SN56_HOLDOUT_EVERY', '300')))

def _train_maybe_pair(rep_box, model, ql, examples, cfg, log, cache, clock, head, tables=(), watch=None):
    if not rep_box:
        return train(model, None, ql, examples, cfg, log=log, tables=tables, cache=cache, clock=clock, teacher_head=head, watch=watch)
    import copy
    from quantkit_r3.pair import Pair, train_both
    pr = Pair()
    clock.pair_with(pr, 0, ql)
    rep_box['clock'].pair_with(pr, 1, rep_box['ql'])
    cfg_b = copy.copy(cfg)
    cfg_b.seed = cfg.seed + 7919
    a = dict(student=model, teacher=None, qlinears=ql, examples=examples, cfg=cfg, log=log, tables=tables, cache=cache, clock=clock, teacher_head=head, watch=watch)
    b = dict(student=rep_box['model'], teacher=None, qlinears=rep_box['ql'], examples=rep_box['examples'], cfg=cfg_b, log=lambda s: None, tables=rep_box['tables'], cache=rep_box['cache'], clock=rep_box['clock'], teacher_head=rep_box['head'])
    try:
        return train_both(train, a, b, pr, log)
    finally:
        for q in ql.values():
            q.pair = None
        clock.gen = None
        for q in rep_box['ql'].values():
            q.free()
        rep_box['rep'].free()
        rep_box.clear()
        torch.cuda.empty_cache()
DDP_DEFAULT = 'auto'

def ddp_wanted(log, n_params: float) -> bool:
    mode = os.environ.get('SN56_DDP', DDP_DEFAULT)
    if mode not in ('1', 'auto'):
        return False
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        if mode == '1' or n_params >= float(os.environ.get('SN56_DDP_MIN_PARAMS', '4e9')):
            log('TWO GPUs WANTED but fewer than 2 are visible: training on ONE GPU')
        return False
    if n_params < float(os.environ.get('SN56_DDP_MIN_PARAMS', '4e9')):
        return False
    return True

def _rank1_log(s: str) -> None:
    print(f"[quantkit_r3 {time.strftime('%H:%M:%S')}] GPU 1 {s}", flush=True)

def _rank1_main(task, seed: int, gb: float, seconds: float, work_dir: str, skip_teacher_cache: bool=False) -> None:
    from transformers import AutoTokenizer
    from quantkit_r3 import ddp
    from quantkit_r3.qat_run import _load
    ddp.die_with_parent()
    torch.cuda.set_device(1)
    log = _rank1_log
    from quantkit_r3 import timeline
    timeline.start(1, 1, log)
    timeline.set_phase('load')
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
    examples, _ = _holdout(examples, lambda s: None)
    model = _load(task, 1)
    for p in model.parameters():
        p.requires_grad_(False)
    cache, ex = training_cache(model, examples[1::2], seconds, gb, seed=seed + 1, log=log, prompts=PKL > 0, skip_teacher=skip_teacher_cache)
    head = model.lm_head.weight.detach()
    try:
        ddp.follow(work_dir, model, ex, cache, head, log)
    finally:
        from quantkit_r3.mfu import write_rows
        write_rows(os.path.join(work_dir, 'rank1_budget.json'))

def _start_second(task, seed: int, gb: float, seconds: float, log, skip_teacher_cache: bool=False):
    from quantkit_r3 import ddp
    wd = os.path.join(os.environ.get('SN56_DDP_DIR', '/tmp'), f'sn56-ddp-{os.getpid()}')
    os.environ['SN56_RANK1_BUDGET'] = os.path.join(wd, 'rank1_budget.json')
    try:
        return ddp.Second(_rank1_main, (task, seed, gb, seconds, wd, skip_teacher_cache), wd, log)
    except Exception as e:
        log(f'SECOND GPU NOT USED: could not start the rank-1 process ({type(e).__name__}: {e}); training on ONE GPU')
        return None

def train_ranked(second, model, ql, examples, cfg, log, cache, clock, head, tables=(), watch=None, tables_spec=None, seconds_left=None, ready_s: float=300.0):
    import copy
    import math
    from quantkit_r3 import ddp
    alone = lambda c: train(model, None, ql, examples, c, log=log, tables=tables, cache=cache, clock=clock, teacher_head=head, watch=watch)
    if second is None:
        return alone(cfg)
    if not second.ready(ready_s):
        return alone(cfg)
    recipe = dict(layers=ddp.layer_recipe(ql), cfg=copy.deepcopy(cfg), setup=ddp.model_setup(model), tables=tables_spec)
    pr = second.join(recipe, model, ql)
    if pr is None:
        clock.gen = None
        return alone(cfg)
    log(f'TWO GPUs: rank 0 + rank-1 process {second.proc.pid}, gradients all-reduced ({torch.distributed.get_backend()}), {len(examples)} examples here')
    t0 = time.time()
    kill_at = float(os.environ.get('SN56_DDP_TEST_KILL_AT', '0'))
    if kill_at > 0:
        import threading
        threading.Timer(kill_at, lambda: (log(f'test: killing rank 1 after {kill_at:.0f} s'), second.proc.kill())).start()
    group_finished = False
    try:

        def go_alone(reason):
            second.lost = second.lost or reason
            log(f'SECOND GPU LOST mid-training ({second.lost}); rank 0 trains on ONE GPU for the time left')
            clock.pending = None
            for q in ql.values():
                q.pair = None
                q.weight.grad = None
                q.count = 0
            frac = min(1.0, (time.time() - t0) / cfg.seconds)
            left = seconds_left() if seconds_left else cfg.seconds - (time.time() - t0)
            if left < 30:
                return None
            c2 = copy.copy(cfg)
            if frac > cfg.warmup:
                mult = cfg.floor + (1 - cfg.floor) * 0.5 * (1 + math.cos(math.pi * (frac - cfg.warmup) / (1 - cfg.warmup)))
                c2.lr, c2.warmup = (cfg.lr * mult, 0.0)
            c2.seconds = left
            second.close(10.0)
            return alone(c2)
        oom_reason = None
        try:
            steps = train(model, None, ql, examples, cfg, log=log, tables=tables, cache=cache, clock=clock, teacher_head=head, watch=watch, pair=(pr, 0))
        except Exception as e:
            from quantkit_r3.qat import _is_oom
            if _is_oom(e) and os.environ.get('SN56_QAT_OOM_RETRY', '1') == '1':
                oom_reason = f"rank 0 out of memory ({(str(e).strip().splitlines()[0][:120] if str(e).strip() else '')})"
            else:
                second.proc.join(5.0)
                if not (pr.aborted or not second.proc.is_alive() or isinstance(e, getattr(torch.distributed, 'DistBackendError', ()))):
                    raise
                return go_alone(f'{type(e).__name__}: {e}')
        if oom_reason is not None:
            pr.abort(oom_reason)
            ddp.abort_group()
            gc.collect()
            torch.cuda.empty_cache()
            log(f'rank 0 after the out-of-memory step: GPU {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB allocated')
            return go_alone(oom_reason)
        if pr.aborted and cfg.seconds - (time.time() - t0) > 30:
            return go_alone(pr.reason or 'aborted')
        try:
            ddp.check_identical(ql, log)
            group_finished = True
        except Exception as e:
            log(f'replica check skipped ({type(e).__name__})')
        return steps
    finally:
        for q in ql.values():
            q.pair = None
        clock.gen = None
        second.close(float(os.environ.get('SN56_DDP_CLOSE_S', '10')), group_finished=group_finished)

def multiplier_search(apply, measure, s_eff, m0_r: float, m0_mb: float, deadline: float, log, max_probes: int=5, lo: float=0.6, hi: float=1.8) -> tuple[float, float, float, float]:
    import math
    pts = [(1.0, m0_r, m0_mb, s_eff(m0_mb, m0_r))]
    for _ in range(max_probes):
        if time.time() > deadline:
            break
        good = sorted(pts, key=lambda p: p[3])[:2]
        if len(good) < 2:
            m_next = 1.15 if pts[0][1] < 1.0 + 1e-09 or pts[0][3] == pts[0][2] else 0.9
        else:
            (m1, r1, b1, _), (m2, r2, b2, _) = good
            if abs(math.log(m1 / m2)) < 1e-06 or min(r1, r2) <= 1.0:
                break
            k = (math.log(r1 - 1) - math.log(r2 - 1)) / (math.log(m1) - math.log(m2))
            kb = (b1 - b2) / (math.log2(m1) - math.log2(m2))
            grid = [lo * (hi / lo) ** (j / 400) for j in range(401)]
            pred = lambda m: s_eff(max(0.001, b1 + kb * math.log2(m / m1)), 1.0 + (r1 - 1) * (m / m1) ** k)
            m_next = min(grid, key=pred)
            if any((abs(math.log(m_next / p[0])) < 0.01 for p in pts)):
                break
        apply(m_next)
        r, mb = measure()
        pts.append((m_next, r, mb, s_eff(mb, r)))
        log(f'step multiplier {m_next:.3f}: calibration r {r:.4f}, about {mb:.1f} MB, effective {pts[-1][3]:.1f}')
    best = min(pts, key=lambda p: p[3])
    apply(best[0])
    return best

def polish_frozen(model, ql: dict, examples, cache, head, seconds: float, log, lr_scale: float=1e-05, lr_rest: float=5e-06, batch_tokens: int=4096, seed: int=0, prompt_kl: float=0.0, max_steps: int=10 ** 9) -> dict:
    from quantkit_r3.blockwise import wrap_scales
    exports = {n: q.export() for n, q in ql.items()}
    bits = {n: q.bits for n, q in ql.items()}
    dev = next(model.parameters()).device
    for q in ql.values():
        q.free()
    ql.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    sl = wrap_scales(model, exports, dev)
    for n, q in sl.items():
        q.bits = bits[n]
    model.train()
    cfg = QATConfig(seconds=seconds, batch_tokens=batch_tokens, accum=1, lr=lr_scale, lr_scale_mult=1.0, lr_rest=lr_rest, ce_weight=0.0, train_vocab=False, seed=seed + 31, prompt_kl=prompt_kl, warmup=0.05, max_steps=max_steps, compile=None if torch.cuda.is_available() else False)
    log(f'frozen-code polish: {len(sl)} layers, steps + norms, {seconds:.0f} s')
    train(model, None, sl, examples, cfg, log=log, cache=cache, teacher_head=head)
    model.eval()
    return sl

def gptq_inits(model, names, samples, spec, log, robust: float=10.0, write: bool=False) -> dict:
    from quantkit_r3.gptq import quantise_model, quantise_teacher
    want = set(names)
    out: dict = {}
    if os.environ.get('SN56_GPTQ_CLIP'):
        grid = tuple((float(x) for x in os.environ['SN56_GPTQ_CLIP'].split(',')))
    elif spec.weight_bits <= 2:
        grid = tuple((round(1.0 - 0.05 * k, 2) for k in range(11)))
    else:
        grid = (1.0, 0.95, 0.9, 0.85, 0.8)

    def choose(n):
        return (spec.weight_bits, spec.group_size, 'ct', grid) if n in want else None

    def on_result(n, res):
        out[n] = GroupQuant(res.q, res.scale, res.zero, spec.weight_bits, spec.group_size)
        if write:
            w = model.get_submodule(n[:-len('.weight')]).weight
            w.data.copy_(res.deq.to(w.dtype))
    t0 = time.time()
    with torch.no_grad():
        if os.environ.get('SN56_GPTQ_FAST', '0') == '1' and (not write):
            quantise_teacher(model, samples, choose, on_result, log=lambda m: None, robust=robust, chunk=int(os.environ.get('SN56_GPTQ_CHUNK', '6')))
        else:
            quantise_model(model, samples, choose, on_result, log=lambda m: None, robust=robust)
    log(f'GPTQ start: {len(out)} of {len(want)} tensors in {time.time() - t0:.0f} s')
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out

@_guarded
def run_e2e_fixed(task, base, spec, log, reserve_s: float=120.0, ql: dict | None=None) -> bool:
    from quantkit_r3.task import MixedSpec, format_for
    mixed = isinstance(spec, MixedSpec)
    from transformers import AutoTokenizer
    from quantkit_r3.qat_run import _load
    if torch.cuda.get_device_properties(0).total_memory < 70 * 2 ** 30 and base.n_params() > 5000000000.0:
        log('not enough GPU memory for end-to-end training')
        return False
    seed = int(os.environ.get('SN56_SEED', '0'))
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
    if len(examples) < 100:
        log('too few training examples')
        return False
    examples, held = _holdout(examples, log)
    model = _load(task)
    for p in model.parameters():
        p.requires_grad_(False)
    e2e_ce = os.environ.get('SN56_E2E_CE', '')
    if e2e_ce == '':
        e2e_ce = '0'
        try:
            from quantkit_r3.qat import label_nll_share
            nll = float(os.environ.get('SN56_LABEL_NLL', '8'))
            share = label_nll_share(model, examples, nll)
            if share >= float(os.environ.get('SN56_SLACK_SHARE', '0.005')):
                e2e_ce = os.environ.get('SN56_E2E_CE_AUTO', '1.0')
            log(f'label positions the teacher gets > {nll:g} nats wrong: {share:.2%} -> end-to-end label CE weight {e2e_ce}')
        except Exception as e:
            log(f'label-share measurement failed ({type(e).__name__}: {e}); distillation only')
    total = task.seconds_left() - reserve_s
    if total < 300:
        return False
    from quantkit_r3.blockwise import quantise_blocks
    from quantkit_r3.calib import load_calibration
    from quantkit_r3.qat_run import Reference
    ref = Reference(model, load_calibration(task.calibration_path)) if task.calibration_path and task.calibration_path.exists() else None
    from quantkit_r3 import pair as pairmod
    rep = None
    skip_teacher_cache = mixed_ce_no_cache(mixed, float(e2e_ce))
    gb = max(2.0, host_gb_available() - 24)
    second = None
    if ddp_wanted(log, base.n_params()):
        gb = max(2.0, (gb - 8) / 2)
        second = _start_second(task, seed, gb, 0.08 * total, log, skip_teacher_cache=skip_teacher_cache)
        if second is not None:
            examples = examples[0::2]
    elif pairmod.wanted(log, n_weights=0.87 * base.n_params(), tokens_per_step=int(os.environ.get('SN56_STEP_TOKENS', '4096'))):
        gb = max(2.0, (gb - 8) / 2)
        rep = _start_replica(task, examples[1::2], 0.08 * total, gb, seed, log, skip_teacher_cache=skip_teacher_cache)
        examples = examples[0::2]
    moments = None
    if mixed and os.environ.get('SN56_MIXED_IMPORTANCE', '0') == '1':
        from quantkit_r3.mixed_moments import InputMoments
        moment_names = [n for n, p in model.named_parameters() if n.startswith('model.layers.') and is_quantised_weight(n, list(p.shape))]
        moments = InputMoments(model, moment_names, max_rows=int(os.environ.get('SN56_MIXED_MOMENT_ROWS', '32768')))
    try:
        cache, examples = training_cache(model, examples, 0.08 * total, gb, seed=seed, log=log, prompts=PKL > 0, input_moments=moments, skip_teacher=skip_teacher_cache)
    finally:
        if moments is not None:
            moments.close()
    if moments is not None:
        from quantkit_r3.mixed import plan_formats
        importance = moments.result()
        log(f'mixed input moments: {len(importance)} layers, at most {moments.max_rows} training positions per layer')
        try:
            spec.layer_specs = plan_formats(base, spec, str(next(model.parameters()).device), log,
                                           min(time.time() + float(os.environ.get('SN56_MIXED_PLAN_SECONDS', '180')), task.deadline - reserve_s - 300), importance=importance)
        except (TimeoutError, ValueError) as exc:
            log(f'mixed input-weighted plan not selected ({exc}); continuing with the existing valid plan')
        del moments, importance
    head = model.lm_head.weight.detach()
    watch, watch_every = _watcher(model, held, head, log)
    names = [n for n, p in model.named_parameters() if n.startswith('model.layers.') and is_quantised_weight(n, list(p.shape))]
    def make_linear(lin, gq, clock):
        return InplaceLinear(lin, gq, -(1 << (gq.bits - 1)), (1 << (gq.bits - 1)) - 1, clock)
    t0 = time.time()

    def publish(exported, over, tag, stage='trained'):
        files = fx.write_checkpoint(base, spec, fx.build_state_dict(base, spec, lambda nm, w: exported[nm], over), task.output_dir)
        write_manifest(task.output_dir, task.task_id, 'fixed', files, stage=stage)
        log(f'fixed candidate published ({tag})')
    norms = lambda: {n: p.detach().cpu() for n, p in model.named_parameters() if 'norm' in n}
    latents: dict = {}
    # The existing block stage trains norms. Mixed checkpoints preserve all non-quantised tensors, so use frozen-rest
    # end-to-end QAT directly until the block stage supports the same contract.
    share = 0.0 if mixed else float(os.environ.get('SN56_BLOCK_SHARE', os.environ.get('SN56_BLOCK_SHARE_CE', '0.2') if float(e2e_ce) >= 1.0 else '0.45'))
    log(f'block-wise share {share:g} of the time left')
    from quantkit_r3 import blockcache
    bmeta = None if mixed else blockcache.fingerprint(model, names, track='fixed', bits=spec.weight_bits, group=spec.group_size, symmetric=spec.symmetric)
    blk = None if mixed else blockcache.load(model, bmeta, log)
    inits = {}
    for n in names:
        s = format_for(spec, n)
        if mixed:
            from quantkit_r3.quant import DEFAULT_CLIP_GRID, quantize_rtn
            inits[n] = quantize_rtn(model.get_submodule(n[:-len('.weight')]).weight.data, s.weight_bits, s.group_size, s.symmetric, DEFAULT_CLIP_GRID)
        else:
            inits[n] = mse_init(model.get_submodule(n[:-len('.weight')]).weight.data, s.weight_bits, s.group_size, (0,) if s.symmetric else (-1, 0))
    r_block = None
    blk_pub = None
    if blk is not None:
        exports, r_block = blk
        if os.environ.get('SN56_TEST_FAST') != '1':
            publish(exports, norms(), 'block-wise (loaded)')
            blk_pub = (exports, norms())
        inits = {n: exports[n] for n in names}
    elif share > 0 and os.environ.get('SN56_E2E_START', 'blockwise') == 'autoround' and (not spec.symmetric):
        from quantkit_r3 import autoround as ar
        exports = {}
        arpair = None
        if second is not None and os.environ.get('SN56_AR_DDP', '1') == '1' and second.ready(300):
            from quantkit_r3 import ddp
            specs = ddp.init_specs(inits, names)
            pr_a = second.start_ar(names, specs, share * task.seconds_left(), seed + 2, ar.knobs())
            if pr_a is not None:
                inits = ddp.broadcast_inits(inits, names, specs, head.device)
                arpair = (pr_a, 0)
                log('autoround on TWO GPUs (data parallel: each rank its own rows, half the batch, gradients averaged)')
        sec = share * task.seconds_left()
        try:
            ar.autoround_blocks(model, dict(inits), examples, sec, log=log, seed=seed + 2, exports=exports, pair=arpair, **ar.knobs())
        except Exception as e:
            log(f'autoround failed after {len(exports)} tensors ({type(e).__name__}: {e}); continuing from there')
        missing = [n for n in names if n not in exports]
        if missing:
            log(f'autoround left {len(missing)} tensors untrained; keeping their start')
        exports = {n: exports.get(n, inits[n]) for n in names}
        torch.cuda.empty_cache()
        publish(exports, norms(), 'autoround')
        blk_pub = (exports, norms())
        if ref is not None:
            r_block = ref.r(model)
            log(f'autoround calibration r {r_block:.4f} ({time.time() - t0:.0f} s)')
        inits = {n: exports[n] for n in names}
    elif share > 0:
        from quantkit_r3 import ddp
        samples, tokens = ddp.block_samples(examples, seed)
        exports: dict = {}
        if os.environ.get('SN56_GPTQ_START', '0') == '1' and (not spec.symmetric) and (spec.weight_bits <= int(os.environ.get('SN56_GPTQ_MAX_BITS', '2'))):
            g = gptq_inits(model, names, samples[:int(os.environ.get('SN56_GPTQ_SAMPLES', '128'))], spec, log)
            inits.update({n: v for n, v in g.items() if n in inits})
        per = share * task.seconds_left() / (len(model.model.layers) + 1)
        bpair = None
        if second is not None and os.environ.get('SN56_DDP_BLOCK', '0') == '1' and second.ready(300):
            pr_b = second.start_block(names, ddp.init_specs(inits, names), per, seed)
            if pr_b is not None:
                inits = ddp.broadcast_inits(inits, names, ddp.init_specs(inits, names), head.device)
                bpair = (pr_b, 0)
                log('block-wise on TWO GPUs (rank 1 trains every block with its own samples)')
        log(f'block-wise: {len(samples)} samples, {tokens} tokens, {per:.0f} s per block')
        quantise_blocks(model, inits, samples, per, batch=4, log=log, seed=seed, exports=exports, pair=bpair)
        publish(exports, norms(), 'block-wise')
        blk_pub = (exports, norms())
        if ref is not None:
            r_block = ref.r(model)
            log(f'block-wise calibration r {r_block:.4f}')
        blockcache.save(model, exports, bmeta, r_block, log)
        inits = {n: exports[n] for n in names}
    if os.environ.get('SN56_START_ONLY') == '1':
        log(f'SN56_START_ONLY: stopping after the start ({time.time() - t0:.0f} s, calibration r {r_block})')
        raise SystemExit(0)
    clock = Clock(accum=1, dev=head.device)
    for n in names:
        ql.update(wrap_inplace(model, {n: inits.pop(n)}, lambda l, g: make_linear(l, g, clock)))
    if mixed:
        # Keep a matching, measured quantised start rather than overwriting it with a worse/unmeasured trained file.
        start_exports = {n: q.export() for n, q in ql.items()}
        publish(start_exports, {}, 'mixed start', stage='v0')
        del start_exports
        if ref is not None:
            try:
                r_block = ref.r(model)
                log(f'mixed start calibration r {r_block:.4f}')
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                log('mixed start calibration out of memory; keeping the published start unless quality can be compared')
    torch.cuda.empty_cache()
    log(f'{len(ql)} layers ready after {time.time() - t0:.0f} s; GPU {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB; median step {float(torch.stack([q.scale.median() for q in ql.values()]).median()):.5f}')
    box = _pair_up(rep, model, ql, lambda l, g, q, c: make_linear(l, g, c), log) if rep is not None else None
    start = int(os.environ.get('SN56_BATCH_TOKENS', '4096'))
    extra = _accum_extra(ql, start)
    if second is not None:
        extra += float(os.environ.get('SN56_DDP_PROBE_MARGIN_GB', '0')) * 2 ** 30
    bt = _probe_both(model, box['model'], clock, box['clock'], examples, box['examples'], start, log, extra) if box else probe_batch(model, clock, examples, start, log, extra=extra)
    log(f'{task.seconds_left():.0f} s left')
    rlog_s = float(os.environ.get('SN56_E2E_RLOG_S', '0'))
    if rlog_s > 0 and ref is not None and (watch is not None):
        base_watch, t_e2e = (watch, time.time())

        def watch():
            v = base_watch()
            log(f'e2e r-log: {time.time() - t_e2e:.0f} s into e2e, calibration r {ref.r(model):.4f}')
            return v
        watch_every = min(watch_every, rlog_s)
    cfg = QATConfig(seconds=task.seconds_left() - reserve_s - float(os.environ.get('SN56_POLISH_S', '0')), batch_tokens=bt, accum=max(1, int(os.environ.get('SN56_STEP_TOKENS', '4096')) // bt), seed=seed, ce_weight=float(e2e_ce), lr=float(os.environ.get('SN56_LR', '1e-5')), train_vocab=False, prompt_kl=PKL, watch_every=watch_every, watch_stop=float(os.environ.get('SN56_HOLDOUT_STOP', '0')))
    if mixed:
        cfg.lr_rest = 0.0
    for attempt in range(3):
        oom_msg = None
        try:
            if second is not None:
                train_ranked(second, model, ql, examples, cfg, log, cache, clock, head, watch=watch, seconds_left=lambda: task.seconds_left() - reserve_s)
            else:
                _train_maybe_pair(box, model, ql, examples, cfg, log, cache, clock, head, watch=watch)
            break
        except torch.OutOfMemoryError as e:
            bt2 = cfg.batch_tokens * 3 // 4 // 512 * 512
            left = task.seconds_left() - reserve_s - float(os.environ.get('SN56_POLISH_S', '0'))
            if attempt == 2 or bt2 < 1024 or left < 120 or (os.environ.get('SN56_QAT_OOM_RETRY', '1') != '1'):
                raise
            oom_msg = str(e)[:160]
        if oom_msg is not None:
            log(f'end-to-end out of memory with nothing trained ({oom_msg}); micro-batch {cfg.batch_tokens} -> {bt2} tokens, ONE GPU, {left:.0f} s left')
            second = box = None
            for q in ql.values():
                q.pair, q.weight.grad, q.count = (None, None, 0)
            clock.pending, clock.deferred, clock.norms, clock.gen = (None, [], [], None)
            gc.collect()
            torch.cuda.empty_cache()
            cfg = copy.copy(cfg)
            cfg.batch_tokens, cfg.accum, cfg.seconds = (bt2, max(1, int(os.environ.get('SN56_STEP_TOKENS', '4096')) // bt2), left)
    model.eval()
    if mixed:
        from quantkit_r3.mixed import prefer_trained
        final_r = None
        if ref is not None and task.seconds_left() > float(os.environ.get('SN56_MEASURE_MIN_S', '60')):
            try:
                final_r = ref.r(model)
                log(f'mixed trained calibration r {final_r:.4f}, start {r_block}')
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                log('mixed trained calibration out of memory; keeping the published start')
        if ref is None or prefer_trained(r_block, final_r):
            publish({n: q.export() for n, q in ql.items()}, {}, 'mixed trained')
        else:
            log('mixed trained state did not establish a calibration improvement; keeping the published start')
        return True
    publish({n: q.export() for n, q in ql.items()}, norms(), 'end to end')
    r = None
    if ref is not None and task.seconds_left() > float(os.environ.get('SN56_MEASURE_MIN_S', '60')):
        try:
            r = ref.r(model)
            log(f'end-to-end calibration r {r:.4f}')
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            log('could not measure the end-to-end candidate (out of memory); keeping it')
        if r is not None and r_block is not None and (r >= r_block) and (blk_pub is not None) and (not os.environ.get('SN56_BLOCK_LOAD')) and (task.seconds_left() > 45):
            publish(blk_pub[0], blk_pub[1], 'block-wise again (end to end not better)')
            return True
    elif ref is not None:
        log(f'end-to-end candidate kept unmeasured ({task.seconds_left():.0f} s left)')
    polish_s = float(os.environ.get('SN56_POLISH_S', '0'))
    if not mixed and polish_s > 0 and ref is not None and (r is not None) and (task.seconds_left() - reserve_s > 60):
        try:
            sl = polish_frozen(model, ql, examples, cache, head, min(polish_s, task.seconds_left() - reserve_s - 30), log, prompt_kl=PKL, seed=seed)
        except Exception as e:
            log(f'frozen-code polish failed ({type(e).__name__}: {str(e)[:200]}); keeping the end-to-end candidate')
            return True
        try:
            r2 = ref.r(model)
            log(f'frozen-code polish: calibration r {r2:.4f} (end to end {r:.4f})')
            if r2 < r:
                exp = {n: q.export() for n, q in sl.items()}
                for n, q in sl.items():
                    exp[n].bits = q.bits
                publish(exp, norms(), 'polished')
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            log('could not measure the polished candidate (out of memory); keeping the end-to-end one')
    return True

class SlackToSep(Exception):
    pass

@_guarded
def run_e2e_freeform(task, base, log, publish, reserve_s: float=240.0, fallback_mb: float=float('inf'),
                     ql: dict | None=None, *, handoff=None, guarded=False) -> bool:
    from quantkit_r3.calib import load_calibration
    from quantkit_r3.data import freeform_training_inputs
    from quantkit_r3.qat_run import Reference, _load, _stats, effective_size
    from quantkit_r3 import e8
    from quantkit_r3.rdq import allocate, entropy_bits, level_bits, rd_init, wrap_embedding
    from quantkit_r3.vocab import keep_mask
    if task.calibration_path is None or not task.calibration_path.exists():
        return False
    if torch.cuda.get_device_properties(0).total_memory < 70 * 2 ** 30 and base.n_params() > 5000000000.0:
        return False
    seed = int(os.environ.get('SN56_SEED', '0'))
    tok, source_examples = freeform_training_inputs(task, seed, log, handoff)
    if len(source_examples) < 100:
        return False
    all_examples, held = _holdout(source_examples, log)
    model = _load(task)
    for p in model.parameters():
        p.requires_grad_(False)
    ref = Reference(model, load_calibration(task.calibration_path))
    if base.n_params() > 4000000000.0 and os.environ.get('SN56_SLACK_BLOCK', '1') == '1':
        from quantkit_r3.qat import label_nll_share
        share0 = label_nll_share(model, all_examples, 8.0)
        if share0 >= float(os.environ.get('SN56_SLACK_SHARE', '0.005')):
            auto = os.environ.get('SN56_AUTO_LEGACY') == '1'
            log(f'end-to-end: big slack task ({share0:.2%} of the label positions > 8 nats wrong for the teacher): ' + ('auto-routed here, so back to sep (slack rounds untested on this family)' if auto else 'the block-wise path instead'))
            if not auto and handoff is not None:
                threshold = float(os.environ.get('SN56_CE_TEACHER_NLL', '8') or 8) or 8.0
                measured_share = share0 if not held and threshold == 8.0 else None
                handoff.rows = (seed, tok, source_examples)
                handoff.teacher = (model, ref, measured_share)
                return False
            del ref, model
            gc.collect()
            torch.cuda.empty_cache()
            if auto:
                raise SlackToSep(share0)
            return False
    plan_cycles, plan_search = (os.environ.get('SN56_E2E_CYCLES', '1.0'), os.environ.get('SN56_MSEARCH_S', '0'))
    ce_nll = float(os.environ.get('SN56_CE_TEACHER_NLL', '0'))
    if ce_nll > 0 and os.environ.get('SN56_E2E_CYCLES_SLACK'):
        from quantkit_r3.qat import label_nll_share
        share = label_nll_share(model, all_examples, ce_nll)
        slack = share >= float(os.environ.get('SN56_SLACK_SHARE', '0.005'))
        if slack:
            plan_cycles, plan_search = (os.environ['SN56_E2E_CYCLES_SLACK'], os.environ.get('SN56_MSEARCH_S_SLACK', plan_search))
        log(f"label positions the teacher gets > {ce_nll:g} nats wrong: {share:.2%} -> {('slack plan' if slack else 'normal plan')}: cycles {plan_cycles}, step-multiplier search {plan_search} s")
    total = task.seconds_left() - reserve_s
    if total < 400:
        return False
    from quantkit_r3 import pair as pairmod
    rep, ex_mine = (None, all_examples)
    gb = max(2.0, host_gb_available() - 24)
    second = None
    if ddp_wanted(log, base.n_params()):
        gb = max(2.0, (gb - 8) / 2)
        second = _start_second(task, seed, gb, 0.08 * total, log)
        if second is not None:
            ex_mine = all_examples[0::2]
    elif pairmod.wanted(log, n_weights=0.87 * base.n_params(), tokens_per_step=int(os.environ.get('SN56_STEP_TOKENS', '4096'))) and len([float(x) for x in plan_cycles.split(',')]) == 1:
        gb = max(2.0, (gb - 8) / 2)
        rep = _start_replica(task, all_examples[1::2], 0.08 * total, gb, seed, log)
        ex_mine = all_examples[0::2]
    cache, examples = fill_cache(model, ex_mine, 0.08 * total, gb, seed=seed, log=log, prompts=PKL > 0)
    knee = task.target.knee if task.target and task.target.knee else 1.04
    cap = task.target.cap if task.target and task.target.cap else 1.08
    curv = task.target.curvature if task.target and task.target.curvature else 2500.0
    goal = knee - float(os.environ.get('SN56_KNEE_MARGIN', '0.005'))
    from quantkit_r3 import r3_probe
    probe_every = r3_probe.interval(task, held) if guarded else 0
    if probe_every and (',' in plan_cycles or float(plan_search) or total < 480):
        probe_every = 0
    if probe_every:
        try:
            scout = r3_probe.make_scout(model, ref, seed)
        except (RuntimeError, ValueError) as err:
            log(f'R3 probe disabled at setup: {err}')
            probe_every = 0
            torch.cuda.empty_cache()
    names = [n for n, p in model.named_parameters() if n.startswith('model.layers.') and is_quantised_weight(n, list(p.shape))]
    from quantkit_r3 import blockcache
    bmeta = blockcache.fingerprint(model, names, track='freeform')
    if os.environ.get('SN56_BLOCK_LOAD'):
        steps = cols = None
    else:
        X, D = _stats(model, examples, names, n_batches=40)
        for p in model.parameters():
            p.requires_grad_(False)
        ps = dict(model.named_parameters())
        steps, cols, _ = allocate({n: ps[n].data for n in names}, X, D, float(os.environ.get('SN56_BITS', '1.8')))
        ps.clear()
        del X, D
    head = model.lm_head.weight.detach().clone()
    watch, watch_every = _watcher(model, held, head, log)
    seen = torch.zeros(model.config.vocab_size, dtype=torch.bool)
    for x, _ in all_examples:
        seen[torch.tensor(x)] = True
    try:
        keep = keep_mask(tok, seen)
    except Exception as e:
        log(f'script mask unavailable ({type(e).__name__}); keeping all unused rows')
        keep = None
    inits = {}
    for n in names if steps is not None else ():
        gq = rd_init(model.get_submodule(n[:-len('.weight')]).weight.data, 1.0)
        gq.scale, gq.col = (steps[n].unsqueeze(1).to(torch.bfloat16), cols[n])
        inits[n] = gq
    tmap = wrap_embedding(model, seen.cuda(), 0.35, keep=keep)
    log(f'vocabulary tables first: calibration r {ref.r(model):.4f}')
    latents: dict = {}
    share = float(os.environ.get('SN56_BLOCK_SHARE', '0.3'))
    blk = blockcache.load(model, bmeta, log)
    if blk is None and steps is None:
        X, D = _stats(model, examples, names, n_batches=40)
        for p in model.parameters():
            p.requires_grad_(False)
        ps = dict(model.named_parameters())
        steps, cols, _ = allocate({n: ps[n].data for n in names}, X, D, float(os.environ.get('SN56_BITS', '1.8')))
        ps.clear()
        del X, D
        for n in names:
            gq = rd_init(model.get_submodule(n[:-len('.weight')]).weight.data, 1.0)
            gq.scale, gq.col = (steps[n].unsqueeze(1).to(torch.bfloat16), cols[n])
            inits[n] = gq
    if blk is not None:
        inits = blk[0]
        log(f'block-wise (loaded) calibration r {ref.r(model):.4f}, about {sum((entropy_bits(g.q) for g in inits.values())) / 8000000.0:.0f} MB')
    elif share > 0:
        from quantkit_r3.blockwise import quantise_blocks
        from quantkit_r3.rdq import RDLinear
        rng, samples, tokens = (random.Random(seed), [], 0)
        for k in rng.sample(range(len(examples)), len(examples)):
            if len(samples) >= 2048 or tokens >= 400000:
                break
            samples.append(torch.tensor([examples[k][0][:1024]]))
            tokens += samples[-1].shape[1]
        e8_start: dict = {}

        def make(lin, gq):
            q = RDLinear(lin, gq)
            q.col = gq.col
            if e8.wanted(tuple(lin.weight.shape)):
                q.lattice = 'e8'
            with torch.no_grad():
                start = e8_start.get(id(lin))
                q.weight.copy_(start.to(q.weight.device) if start is not None else lin.weight.data.float())
                q.scale.copy_(gq.scale.float())
            return q
        per = share * task.seconds_left() / (len(model.model.layers) + 1)
        log(f'block-wise: {len(samples)} samples, {tokens} tokens, {per:.0f} s per block')
        exports = {}
        if os.environ.get('SN56_BLOCK_INPLACE', '0') == '1':
            from quantkit_r3 import ddp
            ffcfg, bpair = (dict(lo=-63, hi=63, unit_bits=9), None)
            if second is not None and os.environ.get('SN56_DDP_BLOCK', '0') == '1' and second.ready(300):
                specs = ddp.init_specs(inits, names)
                pr_b = second.start_block(names, specs, per, seed, freeform=ffcfg, lr_scale=0.0)
                if pr_b is not None:
                    inits = ddp.broadcast_inits(inits, names, specs, head.device)
                    bpair = (pr_b, 0)
                    log('block-wise on TWO GPUs (rank 1 trains every block with its own samples)')
            quantise_blocks(model, inits, samples, per, batch=4, log=log, seed=seed, exports=exports, lr_scale=0.0, freeform=ffcfg, pair=bpair)
        else:
            if os.environ.get('SN56_FF_E8_GPTQ', '0') == '1' and os.environ.get('SN56_E8', '0') == '1':
                from quantkit_r3.gptq import e8_teacher_start
                mods = dict(model.named_modules())

                def steps_of(n):
                    g = inits.get(n)
                    if g is None or not e8.wanted(tuple(mods[n[:-len('.weight')]].weight.shape)):
                        return None
                    S = g.scale.to(torch.bfloat16).float().reshape(-1, 1)
                    return S * g.col.reshape(1, -1).float() if getattr(g, 'col', None) is not None else S
                t_s = time.time()
                starts = e8_teacher_start(model, samples[:int(os.environ.get('SN56_GPTQ_SAMPLES', '128'))], steps_of, log=lambda m: None, robust=10.0)
                for n, w in starts.items():
                    e8_start[id(mods[n[:-len('.weight')]])] = w
                log(f'E8 error-feedback start: {len(starts)} tensors in {time.time() - t_s:.0f} s')
            quantise_blocks(model, inits, samples, per, make=make, batch=4, log=log, seed=seed, exports=exports, lr_scale=0.0)
        r_blk = ref.r(model)
        log(f'block-wise calibration r {r_blk:.4f}, about {sum((entropy_bits(g.q) for g in exports.values())) / 8000000.0:.0f} MB')
        blockcache.save(model, exports, bmeta, r_blk, log)
        inits = exports
    clock = Clock(dev=head.device)
    for n in names:
        gq = inits.pop(n)
        col = gq.col
        g2 = GroupQuant(gq.q, gq.scale, torch.zeros_like(gq.scale), 8, gq.q.shape[1])
        ql.update(wrap_inplace(model, {n: g2}, lambda l, g, col=col: InplaceLinear(l, g, -63, 63, clock, col=col, unit_bits=9, latent=True)))
        if e8.wanted(tuple(ql[n].weight.shape)):
            ql[n].lattice = 'e8'
            ql[n].requant()
        del gq, g2
        if os.environ.get('SN56_DEBUG_HANDOVER') and n.endswith('down_proj.weight') and (int(n.split('.')[2]) % 8 == 7):
            log(f"hand-over check: through {n.split('.')[2]} calibration r {ref.r(model):.4f}")
    tables = list(tmap.values())
    qset = {id(q.weight) for q in ql.values()} | {id(p) for t in tables for p in (t.latent, t.step)}
    torch.cuda.empty_cache()
    log(f'freeform: start calibration r {ref.r(model):.4f}, goal {goal:.4f}; GPU {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB')
    extra = sum(((6 * t.latent.numel() if t.compact else 4 * t.vocab * t.dim) + 12 * t.latent.numel() for t in tables))
    box = None
    if rep is not None:
        box = _pair_up(rep, model, ql, lambda l, g, q, c: InplaceLinear(l, g, -63, 63, c, col=q.col, unit_bits=9, latent=True), log, tables_of=lambda B: wrap_embedding(B, seen.to(rep.dev), 0.35, keep=keep))
    start = int(os.environ.get('SN56_BATCH_TOKENS', '4096'))
    extra += _accum_extra(ql, start)
    bt = _probe_both(model, box['model'], clock, box['clock'], examples, box['examples'], start, log, extra) if box else probe_batch(model, clock, examples, start, log, extra=extra)
    log(f'{task.seconds_left():.0f} s left')
    best, lr0 = ((fallback_mb, 1.0, None), float(os.environ.get('SN56_FREEFORM_LR', os.environ.get('SN56_LR', '5e-6'))))
    shares = [float(x) for x in plan_cycles.split(',')]
    lr1_mult = float(os.environ.get('SN56_SLACK_LR1', '1.0')) if plan_cycles != os.environ.get('SN56_E2E_CYCLES', '1.0') else 1.0
    search_s = float(plan_search)
    total = task.seconds_left() - reserve_s - search_s
    if probe_every and total >= 480:
        def save_probe(penalty):
            norms = {n: p.detach() for n, p in model.named_parameters() if id(p) not in qset and 'norm' in n}
            return publish(ql, tmap, norms, penalty=penalty)

        def estimate_mb():
            return (sum(level_bits(q) for q in ql.values()) + sum(t.rate_bits() for t in tables)) / 8e6

        watch = r3_probe.Probe(lambda: scout.r(model), lambda: ref.r(model), estimate_mb,
                               save_probe, task.seconds_left, total, reserve_s, knee, cap, curv, log)
        watch_every = probe_every
        log(f'R3 probe enabled: every {watch_every}s, {len(scout.rows)} scout rows, {len(ref.rows)} full rows')
    ctl_hist, ctl_bits = ([], 0.0)
    for i, sh in enumerate(shares):
        sec = min(total * sh, task.seconds_left() - reserve_s - search_s)
        if sec < 60:
            break
        for q in ql.values():
            q.reset_moments()
        cfg = QATConfig(seconds=sec, seed=seed + i, lr=lr0 * lr1_mult if i == 0 else 0.4 * lr0, warmup=0.02 if i == 0 else 0.05, batch_tokens=bt, accum=max(1, int(os.environ.get('SN56_STEP_TOKENS', '4096')) // bt), ce_weight=float(os.environ.get('SN56_E2E_CE', '0')), prompt_kl=PKL, lr_scale_mult=0.0, watch_every=watch_every, watch_stop=float(os.environ.get('SN56_HOLDOUT_STOP', '0')))
        if second is not None:
            train_ranked(second, model, ql, examples, cfg, log, cache, clock, head, tables=tables, watch=watch, tables_spec=(wrap_embedding, (seen.cpu(), 0.35), dict(keep=keep)), seconds_left=lambda: min(sec, task.seconds_left() - reserve_s))
            second = None
        else:
            _train_maybe_pair(box, model, ql, examples, cfg, log, cache, clock, head, tables=tables, watch=watch)
        r = ref.r(model)
        mb = (sum((level_bits(q) for q in ql.values())) + sum((t.rate_bits() for t in tables))) / 8000000.0
        s_eff = effective_size(mb, r + 0.002, knee, cap, curv)
        log(f'cycle {i + 1}: calibration r {r:.4f}, about {mb:.1f} MB, effective {s_eff:.1f}')
        if s_eff < best[0]:
            extra = {n: p.detach() for n, p in model.named_parameters() if id(p) not in qset and 'norm' in n}
            best = (s_eff, r, publish(ql, tmap, extra, penalty=s_eff / mb))
        if i + 1 < len(shares):
            big = float(os.environ.get('SN56_CTRL_BIG', '0'))
            slope = 0.12
            ctl_hist.append((ctl_bits, r))
            if os.environ.get('SN56_CTRL_SECANT', '0') == '1' and len(ctl_hist) >= 2 and (abs(ctl_hist[-1][0] - ctl_hist[-2][0]) > 0.05):
                slope = min(0.6, max(0.03, (ctl_hist[-2][1] - ctl_hist[-1][1]) / (ctl_hist[-1][0] - ctl_hist[-2][0])))
            dbits = max(-big if big > 0 and r < 0.8 * goal else -0.4, min(0.4, (r - 0.012 - goal) / slope))
            ctl_bits += dbits
            m = 2.0 ** (-dbits)
            log(f'steps x {m:.3f} for the next cycle ({dbits:+.2f} bits; slope {slope:.3f} r per bit)')
            med = lambda: float(torch.stack([q.scale.median() for q in ql.values()]).median())
            mb_of = lambda: sum((level_bits(q) for q in ql.values())) / 8000000.0
            before = (med(), mb_of())
            with torch.no_grad():
                for q in ql.values():
                    q.scale.mul_(m)
                    q.requant()
            log(f'controller: median step {before[0]:.5f} -> {med():.5f}, linears {before[1]:.1f} -> {mb_of():.1f} MB')
    if search_s > 0 and best[2] is not None:
        base_scale = {n: q.scale.detach().clone() for n, q in ql.items()}

        def apply(m):
            with torch.no_grad():
                for n, q in ql.items():
                    q.scale.copy_(base_scale[n] * m)
                    q.requant()

        def measure():
            return (ref.r(model), (sum((level_bits(q) for q in ql.values())) + sum((t.rate_bits() for t in tables))) / 8000000.0)
        m, r, mb, s_eff = multiplier_search(apply, measure, lambda b, rr: effective_size(b, rr + 0.002, knee, cap, curv), best[1], (sum((level_bits(q) for q in ql.values())) + sum((t.rate_bits() for t in tables))) / 8000000.0, time.time() + search_s, log)
        log(f'step multiplier search: best x {m:.3f}, r {r:.4f}, about {mb:.1f} MB, effective {s_eff:.1f} (published {best[0]:.1f})')
        if m != 1.0 and s_eff < best[0]:
            extra = {n: p.detach() for n, p in model.named_parameters() if id(p) not in qset and 'norm' in n}
            best = (s_eff, r, publish(ql, tmap, extra, penalty=s_eff / mb))
    return best[2] is not None or (isinstance(watch, r3_probe.Probe) and watch.best_estimate < float('inf'))
