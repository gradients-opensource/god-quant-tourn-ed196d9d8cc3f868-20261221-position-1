"""End-to-end quantisation-aware training of models too large for qat_run on one 80 GB GPU (InplaceLinear).

Order: teacher hidden states of a training subset into host memory -> free the teacher's role (the same weights become the
student) -> quantise layer by layer -> train by distillation -> publish at 40 % and at the end."""

import dataclasses
import gc
import os
import random
import time

import torch

from quantkit_c72 import fixed as fx
from quantkit_c72.data import supervised_examples
from quantkit_c72.inplace import Clock, InplaceLinear, wrap_inplace
from quantkit_c72.manifest import write_manifest
from quantkit_c72.modelio import is_quantised_weight
from quantkit_c72.quant import GroupQuant
from quantkit_c72.qat import QATConfig, TeacherCache, _hidden, batches, collate, heldout_kl, mse_init, positions, train


PKL = float(os.environ.get("SN56_PKL", "0.5"))  # weight of prompt positions in the distillation


def host_gb_available() -> float:
    """Free host memory, respecting the container's limit."""
    vals = []
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                vals.append(int(line.split()[1]) / 2**20)
    except OSError:
        pass
    try:
        lim, cur = open("/sys/fs/cgroup/memory.max").read().strip(), int(open("/sys/fs/cgroup/memory.current").read())
        stat = dict(l.split() for l in open("/sys/fs/cgroup/memory.stat"))
        if lim != "max":
            vals.append((int(lim) - cur + int(stat.get("inactive_file", 0)) + int(stat.get("active_file", 0))) / 2**30)
    except (OSError, ValueError):
        pass
    cap = os.environ.get("SN56_HOST_GB")  # tests: two runs sharing one host each get a share, like a container limit
    if cap:
        vals.append(float(cap))
    return min(vals) if vals else 0.0


@torch.no_grad()
def fill_cache(model, examples, seconds: float, gb: float, batch_tokens: int | None = None, seed: int = 0, log=print, prompts: bool = False):
    """Teacher states for as many examples as time and memory allow. Returns (cache, the covered examples re-indexed).
    batch_tokens: forward-only, so large batches are cheap in memory; 16384 (SN56_FILL_TOKENS) halves launches per token."""
    if batch_tokens is None:
        batch_tokens = int(os.environ.get("SN56_FILL_TOKENS", "16384"))
    dev = next(model.parameters()).device
    cache, t0 = TeacherCache(gb), time.time()
    d_bytes = model.config.hidden_size * 2
    from quantkit_c72.mfu import Meter, attn_width, matmul_weights, trained_tokens

    meter = Meter("teacher states", dev)
    from quantkit_c72.qat import _no_packed_check

    _no_packed_check()
    n_dec, a_w, n_layers = matmul_weights(model.model.layers, model.config), attn_width(model.config), len(model.model.layers)
    # SN56_FILL_MAX: at most this many examples (default: as time and memory allow). More cached examples bring more
    # distinct tokens, and the head subset and vocabulary tables of the training step grow with them (te54d on H100:
    # 8,420 examples, 68,280 ids: out of GPU memory at the smallest micro-batch; A100: 3,277 examples, 51,782 ids: fine).
    fill_max = int(os.environ.get("SN56_FILL_MAX", "0"))
    for idx in batches(examples, batch_tokens, random.Random(seed)):
        if time.time() - t0 > seconds or (fill_max and len(cache.d) + len(cache._pend_ids) >= fill_max):
            break
        ids, lab, att = collate(examples, idx, dev)
        fa, _, counts = positions(examples, idx, prompts, dev)  # the positions train() distils (QATConfig.prompt_kl); no sync
        if sum(counts) * d_bytes > cache.room:
            break
        cache.put(idx, counts, _hidden(model, ids, att, fa))
        meter.add(sum(trained_tokens(n_dec, a_w, n_layers, [len(examples[i][0]) for i in idx])))
    cache.flush()
    meter.done(log)
    have = sorted(cache.d)
    cache.d = {k: cache.d[i] for k, i in enumerate(have)}
    sub = [examples[i] for i in have]
    log(f"teacher states: {len(sub)} of {len(examples)} examples, {sum(t.numel() for t in cache.d.values()) * 2 / 2**30:.1f} GB, {time.time() - t0:.0f} s")
    return cache, sub


def set_checkpointing(model, every: int) -> None:
    """Recompute every `every`-th layer's activations in backward (0: none, 1: all): memory against time."""
    layers = model.model.layers
    if every and not getattr(model, "_ckpt_on", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model._ckpt_on = True
    for i, l in enumerate(layers):
        if hasattr(l, "gradient_checkpointing"):
            l.gradient_checkpointing = bool(every) and i % every == 0


def probe_batch(student, clock, examples, start: int = 4096, log=print, extra: float = 0.0) -> int:
    """Cheapest setting that fits a micro-batch of `start` tokens (no, half, full recomputation), else smaller batches with
    full recomputation. One forward + backward each, no update."""
    student.train()
    from quantkit_c72.qat import compile_layers, uncompile_layers

    if QATConfig().compile_layers and next(student.parameters()).device.type == "cuda":
        compile_layers(student)  # train() would compile them anyway; compiled layers need far less activation memory
        set_checkpointing(student, 0)
        # Slightly smaller micro-batches before giving up compiled layers (one micro-batch per step either way, so no
        # gradients are kept between micro-batches): the 8B freeform run missed by ~1 GB at 4096 and fell back to
        # eager layers with recomputation at ~22% MFU.
        step_tokens = int(os.environ.get("SN56_STEP_TOKENS", "4096"))
        for bt in dict.fromkeys((start, start * 7 // 8 // 512 * 512, start * 3 // 4 // 512 * 512)):
            if bt < 1024 or (bt < start and step_tokens // bt > 1):
                continue
            if _fits(student, clock, examples, bt, extra):
                log(f"micro-batch {bt} tokens, compiled layers, recompute every 0 (0 = none)")
                return bt
        # Recomputation with compiled layers (the H100 crash was a two-thread race, fixed in qat.py); SN56_COMPILE_RECOMPUTE=0
        # trains eager under recomputation instead.
        if os.environ.get("SN56_COMPILE_RECOMPUTE", "1") == "1":
            for every in (2, 1):
                set_checkpointing(student, every)
                if _fits(student, clock, examples, start, extra):
                    log(f"micro-batch {start} tokens, compiled layers, recompute every {every} (0 = none)")
                    return start
        uncompile_layers(student)
        log("compiled layers do not fit: eager layers with recomputation")
    for every in (0, 2, 1):
        set_checkpointing(student, every)
        if _fits(student, clock, examples, start, extra):
            log(f"micro-batch {start} tokens, recompute every {every} (0 = none)")
            return start
    bt = start // 2
    while bt > 1024 and not _fits(student, clock, examples, bt, extra):
        bt //= 2
    log(f"micro-batch {bt} tokens, full recomputation")
    return bt


def _fits(student, clock, examples, bt: int, extra: float = 0.0) -> bool:
    """extra: bytes the real step adds (table copies, their gradients and optimiser state)."""
    dev = next(student.parameters()).device
    lens = sorted(range(len(examples)), key=lambda i: -len(examples[i][0]))
    torch.cuda.reset_peak_memory_stats()
    acc, clock.accum = clock.accum, 10**9
    try:
        idx, longest = [], 0
        for i in lens:
            longest = max(longest, len(examples[i][0]))
            if idx and longest * (len(idx) + 1) > bt:
                break
            idx.append(i)
        ids, lab, att = collate(examples, idx, dev)
        h = student.model(input_ids=ids, use_cache=False).last_hidden_state
        # Without the gradients, which the real step frees layer by layer, the peak is the activations': 0.89 leaves room
        # for the update's float32 temporaries and the loss.
        ok = torch.cuda.max_memory_allocated() + extra < 0.89 * torch.cuda.get_device_properties(0).total_memory
        del h
    except torch.OutOfMemoryError:
        ok = False
    clock.accum = acc
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return ok


def _guarded(fn):
    """On failure release the model's memory before the caller falls back to another method."""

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


def _start_replica(task, examples, seconds: float, gb: float, seed: int, log):
    """Second GPU: load the model and fill its own teacher states (for its share of the data) while GPU 0 prepares."""
    from quantkit_c72.pair import Replica
    from quantkit_c72.qat_run import _load

    def fill(m, stop):
        cache, ex = fill_cache(m, examples, seconds, gb, seed=seed + 1, log=lambda s: log("GPU 1 " + s), prompts=PKL > 0)
        if os.environ.get("SN56_GEN", "0") == "1":  # GPU 1 is idle until GPU 0's block-wise stage ends: new teacher text
            from quantkit_c72.gen import grow

            grow(m, cache, ex, float(os.environ.get("SN56_GEN_SECONDS", "1e9")), stop=stop, batch=int(os.environ.get("SN56_GEN_BATCH", "64")),
                 seed=seed + 2, prompts_kl=PKL > 0, log=lambda s: log("GPU 1 " + s))
        return cache, ex

    return Replica(lambda dev: _load(task, dev.index), fill, torch.device("cuda", 1), log)


def _mirror(rep, model, ql, make, tables_of=None):
    """Give the replica the same structure as `model` (tables, in-place layers built by make(linear, gq, q)) and then exactly
    its tensors. Returns (layers, tables)."""
    from quantkit_c72.pair import copy_state

    B = rep.model
    tables = tables_of(B) if tables_of else {}
    out = {}
    for n, q in ql.items():
        g = GroupQuant(q.levels(), q.scale.detach().clone(), q.zero.detach().clone(), q.bits, q.group)
        out.update(wrap_inplace(B, {n: g}, lambda l, g, q=q: make(l, g, q)))
    copy_state(model, B)
    n0 = next(iter(ql))
    if not torch.equal(ql[n0].X.cpu(), out[n0].X.cpu()):
        raise RuntimeError("replica differs after the copy")
    return out, tables


def _pair_up(rep, model, ql, make, log, tables_of=None, timeout: float = 300.0):
    """Mirror replica 0 onto the second GPU. make(linear, gq, q, clock) -> InplaceLinear. Returns the replica's pieces for
    _train_maybe_pair, or None to train on one GPU."""
    if not rep.ready(timeout):
        rep.free()
        return None
    out = {}
    try:
        t0 = time.time()
        clock_b = Clock(accum=1, dev=rep.dev)
        with torch.cuda.device(rep.dev):
            out, tables = _mirror(rep, model, ql, lambda l, g, q: make(l, g, q, clock_b), tables_of)
        log(f"second GPU: replica ready in {time.time() - t0:.0f} s, {len(rep.examples)} examples of its own; "
            f"GPU 1 {torch.cuda.memory_allocated(rep.dev) / 2**30:.1f} GB")
        return dict(model=rep.model, ql=out, tables=list(tables.values()), clock=clock_b, examples=rep.examples, cache=rep.cache, head=rep.head, rep=rep)
    except Exception as e:  # noqa: BLE001 - one GPU is always a valid way on
        log(f"second GPU setup failed ({type(e).__name__}: {e}); one GPU")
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
    """Bytes a step of several micro-batches adds over the probe's single one: every in-place layer keeps its bf16
    gradient until the step's last micro-batch (an 8B run at SN56_STEP_TOKENS=8192 went out of memory without this)."""
    if int(os.environ.get("SN56_STEP_TOKENS", "4096")) <= start:
        return 0.0
    return float(sum(2 * q.weight.numel() for q in ql.values()))


def _holdout(examples, log):
    """SN56_HOLDOUT=N: the last N examples (the list is already shuffled) never train; the held-out KL is watched on them
    (SN56_HOLDOUT_EVERY seconds, default 300; SN56_HOLDOUT_STOP > 0 stops once it rises that fraction above its best)."""
    n = int(os.environ.get("SN56_HOLDOUT", "0"))
    if n <= 0 or len(examples) < 4 * n:
        return examples, []
    log(f"held out {n} of {len(examples)} train examples for the overfitting check")
    return examples[:-n], examples[-n:]


def _watcher(model, held, head, log):
    """(watch function, seconds between calls): teacher states of the held-out examples now, while model is the teacher."""
    if not held:
        return None, 0.0
    hcache, held = fill_cache(model, held, 120.0, 4.0, log=lambda s: log("held-out " + s), prompts=PKL > 0)
    return (lambda: heldout_kl(model, held, hcache, head, PKL)), float(os.environ.get("SN56_HOLDOUT_EVERY", "300"))


def _train_maybe_pair(rep_box, model, ql, examples, cfg, log, cache, clock, head, tables=(), watch=None):
    """train() on one GPU, or on both when a mirrored replica is ready (rep_box: dict from _mirror, or None)."""
    if not rep_box:
        return train(model, None, ql, examples, cfg, log=log, tables=tables, cache=cache, clock=clock, teacher_head=head, watch=watch)
    import copy

    from quantkit_c72.pair import Pair, train_both

    pr = Pair()
    clock.pair_with(pr, 0, ql)
    rep_box["clock"].pair_with(pr, 1, rep_box["ql"])
    cfg_b = copy.copy(cfg)
    cfg_b.seed = cfg.seed + 7919  # its own batch order over its own share
    a = dict(student=model, teacher=None, qlinears=ql, examples=examples, cfg=cfg, log=log, tables=tables, cache=cache, clock=clock, teacher_head=head,
             watch=watch)
    b = dict(student=rep_box["model"], teacher=None, qlinears=rep_box["ql"], examples=rep_box["examples"], cfg=cfg_b, log=lambda s: None,
             tables=rep_box["tables"], cache=rep_box["cache"], clock=rep_box["clock"], teacher_head=rep_box["head"])
    try:
        return train_both(train, a, b, pr, log)
    finally:
        for q in ql.values():
            q.pair = None
        clock.gen = None
        for q in rep_box["ql"].values():
            q.free()
        rep_box["rep"].free()
        rep_box.clear()
        torch.cuda.empty_cache()


# --- two GPUs as two processes (quantkit_c72.ddp) ---


DDP_DEFAULT = "0"  # becomes "auto" once a validator-scored DDP e2e checkpoint matches one GPU (rental 11-27: 1.84x speed)


def ddp_wanted(log, n_params: float) -> bool:
    """SN56_DDP=1 or auto: models over 4B (the validator gives them two GPUs, NVLink) train as two processes when two GPUs
    are visible; otherwise one GPU with a loud line. 0: one GPU. Default DDP_DEFAULT."""
    mode = os.environ.get("SN56_DDP", DDP_DEFAULT)
    if mode not in ("1", "auto"):
        return False
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        if mode == "1" or n_params >= float(os.environ.get("SN56_DDP_MIN_PARAMS", "4e9")):
            log("TWO GPUs WANTED but fewer than 2 are visible: training on ONE GPU")
        return False
    if n_params < float(os.environ.get("SN56_DDP_MIN_PARAMS", "4e9")):
        return False
    return True


def _rank1_log(s: str) -> None:
    print(f"[quantkit_c72 {time.strftime('%H:%M:%S')}] GPU 1 {s}", flush=True)


def _rank1_main(task, seed: int, gb: float, seconds: float, work_dir: str) -> None:
    """Entry of the spawned rank-1 process: its own half of the training examples (the same list, split and order as
    rank 0's, other half), the model on GPU 1, its own teacher states in its own share of host RAM; then ddp.follow."""
    from transformers import AutoTokenizer

    from quantkit_c72 import ddp
    from quantkit_c72.qat_run import _load

    ddp.die_with_parent()
    torch.cuda.set_device(1)
    log = _rank1_log
    from quantkit_c72 import timeline

    timeline.start(1, 1, log)
    timeline.set_phase("load")
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
    examples, _ = _holdout(examples, lambda s: None)
    model = _load(task, 1)
    for p in model.parameters():
        p.requires_grad_(False)
    cache, ex = fill_cache(model, examples[1::2], seconds, gb, seed=seed + 1, log=log, prompts=PKL > 0)
    head = model.lm_head.weight.detach()
    try:
        ddp.follow(work_dir, model, ex, cache, head, log)
    finally:
        from quantkit_c72.mfu import write_rows

        write_rows(os.path.join(work_dir, "rank1_budget.json"))  # rank 0's budget report reads it


def _start_second(task, seed: int, gb: float, seconds: float, log):
    from quantkit_c72 import ddp

    wd = os.path.join(os.environ.get("SN56_DDP_DIR", "/tmp"), f"sn56-ddp-{os.getpid()}")
    os.environ["SN56_RANK1_BUDGET"] = os.path.join(wd, "rank1_budget.json")
    try:
        return ddp.Second(_rank1_main, (task, seed, gb, seconds, wd), wd, log)
    except Exception as e:  # noqa: BLE001
        log(f"SECOND GPU NOT USED: could not start the rank-1 process ({type(e).__name__}: {e}); training on ONE GPU")
        return None


def train_ranked(second, model, ql, examples, cfg, log, cache, clock, head, tables=(), watch=None, tables_spec=None, seconds_left=None,
                 ready_s: float = 300.0):
    """train() as rank 0 with the rank-1 process when it is ready, else alone. Rank 1 dying mid-training: rank 0 goes on
    alone for the time left, at the learning rate the schedule had reached."""
    import copy
    import math

    from quantkit_c72 import ddp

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
    log(f"TWO GPUs: rank 0 + rank-1 process {second.proc.pid}, gradients all-reduced ({torch.distributed.get_backend()}), {len(examples)} examples here")
    t0 = time.time()
    kill_at = float(os.environ.get("SN56_DDP_TEST_KILL_AT", "0"))  # tests only: kill rank 1 this many seconds into training
    if kill_at > 0:
        import threading

        threading.Timer(kill_at, lambda: (log(f"test: killing rank 1 after {kill_at:.0f} s"), second.proc.kill())).start()
    try:
        def go_alone(reason):
            """Rank 1 is gone before the end: rank 0 trains alone for the time left, at the lr the schedule had reached."""
            second.lost = second.lost or reason
            log(f"SECOND GPU LOST mid-training ({second.lost}); rank 0 trains on ONE GPU for the time left")
            clock.pending = None
            for q in ql.values():
                q.pair = None
                q.weight.grad = None
                q.count = 0
            frac = min(1.0, (time.time() - t0) / cfg.seconds)
            left = (seconds_left() if seconds_left else cfg.seconds - (time.time() - t0))
            if left < 30:
                return None
            c2 = copy.copy(cfg)
            if frac > cfg.warmup:
                mult = cfg.floor + (1 - cfg.floor) * 0.5 * (1 + math.cos(math.pi * (frac - cfg.warmup) / (1 - cfg.warmup)))
                c2.lr, c2.warmup = cfg.lr * mult, 0.0
            c2.seconds = left
            second.close(10.0)
            return alone(c2)

        try:
            steps = train(model, None, ql, examples, cfg, log=log, tables=tables, cache=cache, clock=clock, teacher_head=head, watch=watch,
                          pair=(pr, 0))
        except Exception as e:  # noqa: BLE001
            second.proc.join(5.0)
            if not (pr.aborted or not second.proc.is_alive() or isinstance(e, getattr(torch.distributed, "DistBackendError", ()))):
                raise
            return go_alone(f"{type(e).__name__}: {e}")
        # The watchdog's abort ends train() normally (its progress broadcast returns None): with time left, go on alone.
        # Rental on Lium 11-27: rank 1 killed 150 s in, rank 0 then stopped instead of training on (this branch was missing).
        if pr.aborted and cfg.seconds - (time.time() - t0) > 30:
            return go_alone(pr.reason or "aborted")
        try:
            ddp.check_identical(ql, log)
        except Exception as e:  # noqa: BLE001 - rank 1 gone after its last step: the result is rank 0's either way
            log(f"replica check skipped ({type(e).__name__})")
        return steps
    finally:
        for q in ql.values():
            q.pair = None
        clock.gen = None
        second.close()


def multiplier_search(apply, measure, s_eff, m0_r: float, m0_mb: float, deadline: float, log, max_probes: int = 5,
                      lo: float = 0.6, hi: float = 1.8) -> tuple[float, float, float, float]:
    """After training: a global step multiplier m (all steps x m, the latents re-rounded) that minimises the effective
    size S(MB, r). apply(m) sets the steps to m x the trained ones; measure() -> (r, MB) for what is applied now. Each
    probe's m comes from the two best points so far through ln(r - 1) linear in ln m (the excess grows as a power of
    the step) and MB linear in log2 m, minimising the predicted S on a fine grid; probes stop at max_probes or the
    deadline. Returns (m, r, MB, S) of the best probe, which is left applied (m = 1: nothing changed)."""
    import math

    pts = [(1.0, m0_r, m0_mb, s_eff(m0_mb, m0_r))]
    for _ in range(max_probes):
        if time.time() > deadline:
            break
        good = sorted(pts, key=lambda p: p[3])[:2]
        if len(good) < 2:
            m_next = 1.15 if pts[0][1] < 1.0 + 1e-9 or pts[0][3] == pts[0][2] else 0.9  # flat below the knee: coarser first
        else:
            (m1, r1, b1, _), (m2, r2, b2, _) = good
            if abs(math.log(m1 / m2)) < 1e-6 or min(r1, r2) <= 1.0:
                break
            k = (math.log(r1 - 1) - math.log(r2 - 1)) / (math.log(m1) - math.log(m2))
            kb = (b1 - b2) / (math.log2(m1) - math.log2(m2))
            grid = [lo * (hi / lo) ** (j / 400) for j in range(401)]
            pred = lambda m: s_eff(max(1e-3, b1 + kb * math.log2(m / m1)), 1.0 + (r1 - 1) * (m / m1) ** k)  # noqa: E731
            m_next = min(grid, key=pred)
            if any(abs(math.log(m_next / p[0])) < 0.01 for p in pts):
                break
        apply(m_next)
        r, mb = measure()
        pts.append((m_next, r, mb, s_eff(mb, r)))
        log(f"step multiplier {m_next:.3f}: calibration r {r:.4f}, about {mb:.1f} MB, effective {pts[-1][3]:.1f}")
    best = min(pts, key=lambda p: p[3])
    apply(best[0])
    return best


def polish_frozen(model, ql: dict, examples, cache, head, seconds: float, log, lr_scale: float = 1e-5, lr_rest: float = 5e-6,
                  batch_tokens: int = 4096, seed: int = 0, prompt_kl: float = 0.0, max_steps: int = 10**9) -> dict:
    """Frozen-code polish (after end-to-end training): every in-place layer becomes a ScaleLinear with its integer
    levels and zero points fixed and its group steps trainable (gradient sum(g * (q - z)) per group), the latent and
    moments are freed, and the steps plus the norms train by distillation for `seconds`. Returns the ScaleLinears
    (export() gives the levels and the trained steps)."""
    from quantkit_c72.blockwise import wrap_scales

    exports = {n: q.export() for n, q in ql.items()}
    bits = {n: q.bits for n, q in ql.items()}
    dev = next(model.parameters()).device  # before free(): the in-place layers' tensors go to the CPU there
    for q in ql.values():
        q.free()
    ql.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    sl = wrap_scales(model, exports, dev)
    for n, q in sl.items():
        q.bits = bits[n]
    model.train()
    cfg = QATConfig(seconds=seconds, batch_tokens=batch_tokens, accum=1, lr=lr_scale, lr_scale_mult=1.0, lr_rest=lr_rest, ce_weight=0.0,
                    train_vocab=False, seed=seed + 31, prompt_kl=prompt_kl, warmup=0.05, max_steps=max_steps,
                    compile=None if torch.cuda.is_available() else False)
    log(f"frozen-code polish: {len(sl)} layers, steps + norms, {seconds:.0f} s")
    train(model, None, sl, examples, cfg, log=log, cache=cache, teacher_head=head)
    model.eval()
    return sl


def gptq_inits(model, names, samples, spec, log, robust: float = 10.0, write: bool = False) -> dict:
    """The block-wise stage's start from error-feedback rounding (quantkit_c72.gptq, non-sequential: the model keeps its bf16
    weights, which block-wise needs as its teacher) with a per-group clip search and attention-sink tokens left out of
    the Hessians. CPU screen (Qwen2.5-0.5B, untrained start): W3 g128 r 2.048 (mse_init) -> 1.313, W2 g64 4.96 -> 4.13."""
    from quantkit_c72.gptq import quantise_model, quantise_teacher

    want = set(names)
    out: dict = {}

    # Per-group clip grid. At 2 bits the MSE-best clip often lies below 0.8 of the range (synthetic groups of 64:
    # rounding MSE -13% gauss, -15% Student-t4 with 1.0..0.5; 3 bits: no change), so 2 bits searches down to 0.5.
    # SN56_GPTQ_CLIP: explicit comma list.
    if os.environ.get("SN56_GPTQ_CLIP"):
        grid = tuple(float(x) for x in os.environ["SN56_GPTQ_CLIP"].split(","))
    elif spec.weight_bits <= 2:
        grid = tuple(round(1.0 - 0.05 * k, 2) for k in range(11))
    else:
        grid = (1.0, 0.95, 0.9, 0.85, 0.8)

    def choose(n):
        return (spec.weight_bits, spec.group_size, "ct", grid) if n in want else None

    def on_result(n, res):
        out[n] = GroupQuant(res.q, res.scale, res.zero, spec.weight_bits, spec.group_size)
        if write:  # sequential: the dequantised weight goes into the model, so later layers see quantised inputs
            w = model.get_submodule(n[: -len(".weight")]).weight
            w.data.copy_(res.deq.to(w.dtype))

    t0 = time.time()
    with torch.no_grad():
        if os.environ.get("SN56_GPTQ_FAST", "0") == "1" and not write:  # batched: shared Hessians stacked, layers batched (same codes)
            quantise_teacher(model, samples, choose, on_result, log=lambda m: None, robust=robust,
                             chunk=int(os.environ.get("SN56_GPTQ_CHUNK", "6")))
        else:
            quantise_model(model, samples, choose, on_result, log=lambda m: None, robust=robust)
    log(f"GPTQ start: {len(out)} of {len(want)} tensors in {time.time() - t0:.0f} s")
    # Plan F10: hand the Hessians and batched buffers back before the next stage's memory probe (taa77: the e2e probe
    # chose a smaller micro-batch after the fast path, 1,391 vs 2,003 steps in the same time).
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


@_guarded
def run_e2e_fixed(task, base, spec, log, reserve_s: float = 120.0, ql: dict | None = None) -> bool:
    from transformers import AutoTokenizer

    from quantkit_c72.qat_run import _load

    if torch.cuda.get_device_properties(0).total_memory < 70 * 2**30 and base.n_params() > 5e9:
        log("not enough GPU memory for end-to-end training")
        return False
    seed = int(os.environ.get("SN56_SEED", "0"))
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
    if len(examples) < 100:
        log("too few training examples")
        return False
    examples, held = _holdout(examples, log)
    model = _load(task)
    for p in model.parameters():
        p.requires_grad_(False)
    total = task.seconds_left() - reserve_s
    if total < 300:
        return False
    from quantkit_c72.blockwise import quantise_blocks
    from quantkit_c72.calib import load_calibration
    from quantkit_c72.qat_run import Reference

    ref = Reference(model, load_calibration(task.calibration_path)) if task.calibration_path and task.calibration_path.exists() else None
    from quantkit_c72 import pair as pairmod

    rep = None
    gb = max(2.0, host_gb_available() - 24)
    second = None
    if ddp_wanted(log, base.n_params()):  # one process per GPU (quantkit_c72.ddp); each fills its own half of the data
        gb = max(2.0, (gb - 8) / 2)
        second = _start_second(task, seed, gb, 0.08 * total, log)
        if second is not None:
            examples = examples[0::2]
    elif pairmod.wanted(log, n_weights=0.87 * base.n_params(), tokens_per_step=int(os.environ.get("SN56_STEP_TOKENS", "4096"))):
        gb = max(2.0, (gb - 8) / 2)
        rep = _start_replica(task, examples[1::2], 0.08 * total, gb, seed, log)
        examples = examples[0::2]
    cache, examples = fill_cache(model, examples, 0.08 * total, gb, seed=seed, log=log, prompts=PKL > 0)
    head = model.lm_head.weight.detach()  # frozen here (train_vocab=False), so it stays the teacher's
    watch, watch_every = _watcher(model, held, head, log)
    names = [n for n, p in model.named_parameters() if n.startswith("model.layers.") and is_quantised_weight(n, list(p.shape))]
    zeros = (-1, 0) if not spec.symmetric else (0,)
    lo, hi = -(1 << (spec.weight_bits - 1)), (1 << (spec.weight_bits - 1)) - 1
    t0 = time.time()

    def publish(exported, over, tag):
        files = fx.write_checkpoint(base, spec, fx.build_state_dict(base, spec, lambda nm, w: exported[nm], over), task.output_dir)
        write_manifest(task.output_dir, task.task_id, "fixed", files)
        log(f"fixed candidate published ({tag})")

    norms = lambda: {n: p.detach().cpu() for n, p in model.named_parameters() if "norm" in n}
    # Stage 1, block-wise: a good start for little gradient noise. Stage 2 then only has to move weights that help the loss.
    latents: dict = {}
    share = float(os.environ.get("SN56_BLOCK_SHARE", "0.45"))
    from quantkit_c72 import blockcache

    # The key leaves out what only changes the start's data slightly (held-out split, prompt KL): tests reuse one start.
    bmeta = blockcache.fingerprint(model, names, track="fixed", bits=spec.weight_bits, group=spec.group_size, symmetric=spec.symmetric)
    blk = blockcache.load(model, bmeta, log)
    inits = {n: mse_init(model.get_submodule(n[: -len(".weight")]).weight.data, spec.weight_bits, spec.group_size, zeros) for n in names}
    r_block = None
    if blk is not None:
        exports, r_block = blk
        if os.environ.get("SN56_TEST_FAST") != "1":  # tests from a saved start always publish their e2e candidate anyway
            publish(exports, norms(), "block-wise (loaded)")
        inits = {n: exports[n] for n in names}
    elif share > 0:
        from quantkit_c72 import ddp

        samples, tokens = ddp.block_samples(examples, seed)
        exports: dict = {}
        # king idea 6: error-feedback start. With in-place block-wise it only helped W2 (0.5B screen: W3 g128 1.1458 RTN vs
        # 1.1462 GPTQ, W2 g64 1.5858 vs 1.5731), so it applies up to SN56_GPTQ_MAX_BITS bits.
        if (os.environ.get("SN56_GPTQ_START", "0") == "1" and not spec.symmetric
                and spec.weight_bits <= int(os.environ.get("SN56_GPTQ_MAX_BITS", "2"))):
            g = gptq_inits(model, names, samples[: int(os.environ.get("SN56_GPTQ_SAMPLES", "128"))], spec, log)
            inits.update({n: v for n, v in g.items() if n in inits})
        per = share * task.seconds_left() / (len(model.model.layers) + 1)
        bpair = None
        # Block-wise on both GPUs (two processes, in-place layers): rank 1 trains every block with its own samples instead
        # of waiting for the end-to-end stage. Off by default (SN56_DDP_BLOCK=1 turns it on): 11-28 H100 NVLink, 8B taa77
        # in-place, 20 s per block: each rank ran 1,961 steps per block vs 2,614 alone and the block error was higher on
        # 14 of 16 blocks (+12%): averaging a 2x batch does not make up for the lost steps.
        if second is not None and os.environ.get("SN56_DDP_BLOCK", "0") == "1" and second.ready(300):
            pr_b = second.start_block(names, ddp.init_specs(inits, names), per, seed)
            if pr_b is not None:
                inits = ddp.broadcast_inits(inits, names, ddp.init_specs(inits, names), head.device)
                bpair = (pr_b, 0)
                log("block-wise on TWO GPUs (rank 1 trains every block with its own samples)")
        log(f"block-wise: {len(samples)} samples, {tokens} tokens, {per:.0f} s per block")
        quantise_blocks(model, inits, samples, per, batch=4, log=log, seed=seed, exports=exports, pair=bpair)
        publish(exports, norms(), "block-wise")
        if ref is not None:
            r_block = ref.r(model)
            log(f"block-wise calibration r {r_block:.4f}")
        blockcache.save(model, exports, bmeta, r_block, log)
        inits = {n: exports[n] for n in names}
    clock = Clock(accum=1, dev=head.device)
    for n in names:
        # Fixed: start on the level centres. Starting from the unrounded block-wise weights (many sit at rounding edges)
        # made the 8B fixed run unstable (distillation loss 0.04 -> 0.155 while training).
        ql.update(wrap_inplace(model, {n: inits.pop(n)}, lambda l, g: InplaceLinear(l, g, lo, hi, clock)))
    torch.cuda.empty_cache()
    log(f"{len(ql)} layers ready after {time.time() - t0:.0f} s; GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB; median step "
        f"{float(torch.stack([q.scale.median() for q in ql.values()]).median()):.5f}")
    box = _pair_up(rep, model, ql, lambda l, g, q, c: InplaceLinear(l, g, lo, hi, c), log) if rep is not None else None
    start = int(os.environ.get("SN56_BATCH_TOKENS", "4096"))
    extra = _accum_extra(ql, start)
    bt = _probe_both(model, box["model"], clock, box["clock"], examples, box["examples"], start, log, extra) if box else probe_batch(model, clock, examples, start, log, extra=extra)
    log(f"{task.seconds_left():.0f} s left")
    rlog_s = float(os.environ.get("SN56_E2E_RLOG_S", "0"))
    if rlog_s > 0 and ref is not None and watch is not None:
        # plan C2a-3 measurement: the calibration r during e2e (with the held-out check), for the r drop per GPU-second
        base_watch, t_e2e = watch, time.time()

        def watch():  # noqa: F811
            v = base_watch()
            log(f"e2e r-log: {time.time() - t_e2e:.0f} s into e2e, calibration r {ref.r(model):.4f}")
            return v

        watch_every = min(watch_every, rlog_s)
    cfg = QATConfig(seconds=task.seconds_left() - reserve_s - float(os.environ.get("SN56_POLISH_S", "0")), batch_tokens=bt,
                    accum=max(1, int(os.environ.get("SN56_STEP_TOKENS", "4096")) // bt), seed=seed,
                    ce_weight=float(os.environ.get("SN56_E2E_CE", "0")),  # plan C5b: the king's label CE at every position
                    lr=float(os.environ.get("SN56_LR", "1e-5")), train_vocab=False, prompt_kl=PKL, watch_every=watch_every,
                    watch_stop=float(os.environ.get("SN56_HOLDOUT_STOP", "0")))
    if second is not None:
        train_ranked(second, model, ql, examples, cfg, log, cache, clock, head, watch=watch, seconds_left=lambda: task.seconds_left() - reserve_s)
    else:
        _train_maybe_pair(box, model, ql, examples, cfg, log, cache, clock, head, watch=watch)
    model.eval()
    r = None
    if ref is not None:
        try:
            r = ref.r(model)
            log(f"end-to-end calibration r {r:.4f}")
        except torch.OutOfMemoryError:  # measuring must never cost the result: publish the end-to-end candidate unmeasured
            torch.cuda.empty_cache()
            log("could not measure the end-to-end candidate (out of memory); publishing it")
        # Test runs that start from a saved block-wise stage always publish the end-to-end candidate, so the validator's
        # scorer judges every e2e variant (our own r is measured with our forward, not vLLM).
        if r is not None and r_block is not None and r >= r_block and not os.environ.get("SN56_BLOCK_LOAD"):
            log("not better than the block-wise candidate; keeping that")
            return True
    publish({n: q.export() for n, q in ql.items()}, norms(), "end to end")
    polish_s = float(os.environ.get("SN56_POLISH_S", "0"))
    if polish_s > 0 and ref is not None and r is not None and task.seconds_left() - reserve_s > 60:
        try:  # an optional stage after the published e2e candidate: a failure here must never cost that candidate
            sl = polish_frozen(model, ql, examples, cache, head, min(polish_s, task.seconds_left() - reserve_s - 30), log, prompt_kl=PKL, seed=seed)
        except Exception as e:  # noqa: BLE001
            log(f"frozen-code polish failed ({type(e).__name__}: {str(e)[:200]}); keeping the end-to-end candidate")
            return True
        try:
            r2 = ref.r(model)
            log(f"frozen-code polish: calibration r {r2:.4f} (end to end {r:.4f})")
            if r2 < r:
                exp = {n: q.export() for n, q in sl.items()}
                for n, q in sl.items():
                    exp[n].bits = q.bits
                publish(exp, norms(), "polished")
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            log("could not measure the polished candidate (out of memory); keeping the end-to-end one")
    return True


@_guarded
def run_e2e_freeform(task, base, log, publish, reserve_s: float = 240.0, fallback_mb: float = float("inf"), ql: dict | None = None) -> bool:
    """qat_run.run_qat_freeform with in-place layers: measured row x column steps, training in cycles with a global step
    multiplier between them, the candidate with the smallest effective size published. publish(linears, tables, extra) -> bytes."""
    from transformers import AutoTokenizer

    from quantkit_c72.calib import load_calibration
    from quantkit_c72.qat_run import Reference, _load, _stats, effective_size
    from quantkit_c72 import e8
    from quantkit_c72.rdq import allocate, entropy_bits, level_bits, rd_init, wrap_embedding
    from quantkit_c72.vocab import keep_mask

    if task.calibration_path is None or not task.calibration_path.exists():
        return False
    if torch.cuda.get_device_properties(0).total_memory < 70 * 2**30 and base.n_params() > 5e9:
        return False
    seed = int(os.environ.get("SN56_SEED", "0"))
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    all_examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
    if len(all_examples) < 100:
        return False
    all_examples, held = _holdout(all_examples, log)
    model = _load(task)
    for p in model.parameters():
        p.requires_grad_(False)
    ref = Reference(model, load_calibration(task.calibration_path))
    if base.n_params() > 4e9 and os.environ.get("SN56_SLACK_BLOCK", "1") == "1":
        # te54d (Qwen3-8B, 11-30): the end-to-end stage holds 52.9 GB + ~10 GB of table state on one H100 and no
        # micro-batch above 256 tokens fits (85% of the examples left out). The block-wise path fits and has the two
        # slack rounds, so a big slack task goes there at once.
        from quantkit_c72.qat import label_nll_share

        share0 = label_nll_share(model, all_examples, 8.0)
        if share0 >= float(os.environ.get("SN56_SLACK_SHARE", "0.005")):
            log(f"end-to-end: big slack task ({share0:.2%} of the label positions > 8 nats wrong for the teacher): the block-wise path instead")
            del ref, model
            gc.collect()
            torch.cuda.empty_cache()
            return False
    # Slack plan (cycles + step-multiplier search) only where the label-CE switch will open a large r margin: share of
    # label positions the bf16 teacher gets > SN56_CE_TEACHER_NLL nats wrong >= SN56_SLACK_SHARE (0.5%; t1328 0.15%,
    # taa77 ~1.0%). Otherwise today's single cycle: cycles + msearch take training time a task near the knee needs.
    plan_cycles, plan_search = os.environ.get("SN56_E2E_CYCLES", "1.0"), os.environ.get("SN56_MSEARCH_S", "0")
    ce_nll = float(os.environ.get("SN56_CE_TEACHER_NLL", "0"))
    if ce_nll > 0 and os.environ.get("SN56_E2E_CYCLES_SLACK"):
        from quantkit_c72.qat import label_nll_share

        share = label_nll_share(model, all_examples, ce_nll)
        slack = share >= float(os.environ.get("SN56_SLACK_SHARE", "0.005"))
        if slack:
            plan_cycles, plan_search = os.environ["SN56_E2E_CYCLES_SLACK"], os.environ.get("SN56_MSEARCH_S_SLACK", plan_search)
        log(f"label positions the teacher gets > {ce_nll:g} nats wrong: {share:.2%} -> {'slack plan' if slack else 'normal plan'}: "
            f"cycles {plan_cycles}, step-multiplier search {plan_search} s")
    total = task.seconds_left() - reserve_s
    if total < 400:
        return False
    from quantkit_c72 import pair as pairmod

    rep, ex_mine = None, all_examples
    gb = max(2.0, host_gb_available() - 24)
    second = None
    if ddp_wanted(log, base.n_params()):  # both GPUs in the first cycle (quantkit_c72.ddp)
        gb = max(2.0, (gb - 8) / 2)
        second = _start_second(task, seed, gb, 0.08 * total, log)
        if second is not None:
            ex_mine = all_examples[0::2]
    elif pairmod.wanted(log, n_weights=0.87 * base.n_params(), tokens_per_step=int(os.environ.get("SN56_STEP_TOKENS", "4096"))) and len([float(x) for x in plan_cycles.split(",")]) == 1:
        gb = max(2.0, (gb - 8) / 2)
        rep = _start_replica(task, all_examples[1::2], 0.08 * total, gb, seed, log)
        ex_mine = all_examples[0::2]
    cache, examples = fill_cache(model, ex_mine, 0.08 * total, gb, seed=seed, log=log, prompts=PKL > 0)
    from quantkit_c72.task import rule_of

    knee, cap, curv, rk = rule_of(task.target, log)  # p53: the published rule; rk scales the r-unit margins (1.0 at b=0.04)
    goal = knee - float(os.environ.get("SN56_KNEE_MARGIN", "0.005")) * rk
    names = [n for n, p in model.named_parameters() if n.startswith("model.layers.") and is_quantised_weight(n, list(p.shape))]
    from quantkit_c72 import blockcache

    bmeta = blockcache.fingerprint(model, names, track="freeform")
    if os.environ.get("SN56_BLOCK_LOAD"):  # the allocation only feeds the block-wise start: skip it when one is loaded
        steps = cols = None
    else:
        X, D = _stats(model, examples, names, n_batches=40)
        for p in model.parameters():
            p.requires_grad_(False)
        ps = dict(model.named_parameters())
        steps, cols, _ = allocate({n: ps[n].data for n in names}, X, D, float(os.environ.get("SN56_BITS", "1.8")))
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
        log(f"script mask unavailable ({type(e).__name__}); keeping all unused rows")
        keep = None
    inits = {}
    for n in names if steps is not None else ():
        gq = rd_init(model.get_submodule(n[: -len(".weight")]).weight.data, 1.0)
        gq.scale, gq.col = steps[n].unsqueeze(1).to(torch.bfloat16), cols[n]
        inits[n] = gq
    # Tables first, so the block-wise stage trains every layer on the quantised embeddings it will get. With the tables
    # installed after it, the start broke (r 6 on an 8B) and recovered in only 2 of 4 runs; the two orders reached the
    # same size-vs-r curve where both worked.
    tmap = wrap_embedding(model, seen.cuda(), 0.35, keep=keep)
    log(f"vocabulary tables first: calibration r {ref.r(model):.4f}")
    latents: dict = {}
    share = float(os.environ.get("SN56_BLOCK_SHARE", "0.3"))
    blk = blockcache.load(model, bmeta, log)
    if blk is None and steps is None:  # asked to load, but no usable file: the allocation is needed after all
        X, D = _stats(model, examples, names, n_batches=40)
        for p in model.parameters():
            p.requires_grad_(False)
        ps = dict(model.named_parameters())
        steps, cols, _ = allocate({n: ps[n].data for n in names}, X, D, float(os.environ.get("SN56_BITS", "1.8")))
        ps.clear()
        del X, D
        for n in names:
            gq = rd_init(model.get_submodule(n[: -len(".weight")]).weight.data, 1.0)
            gq.scale, gq.col = steps[n].unsqueeze(1).to(torch.bfloat16), cols[n]
            inits[n] = gq
    if blk is not None:
        inits = blk[0]
        log(f"block-wise (loaded) calibration r {ref.r(model):.4f}, about {sum(entropy_bits(g.q) for g in inits.values()) / 8e6:.0f} MB")
    elif share > 0:  # block-wise start, as in run_e2e_fixed
        from quantkit_c72.blockwise import quantise_blocks
        from quantkit_c72.rdq import RDLinear

        rng, samples, tokens = random.Random(seed), [], 0
        for k in rng.sample(range(len(examples)), len(examples)):
            if len(samples) >= 2048 or tokens >= 400_000:
                break
            samples.append(torch.tensor([examples[k][0][:1024]]))
            tokens += samples[-1].shape[1]

        e8_start: dict = {}  # id(Linear) -> E8 error-feedback start (SN56_FF_E8_GPTQ, plan C5b)

        def make(lin, gq):
            q = RDLinear(lin, gq)
            q.col = gq.col
            if e8.wanted(tuple(lin.weight.shape)):
                q.lattice = "e8"
            with torch.no_grad():
                start = e8_start.get(id(lin))
                q.weight.copy_(start.to(q.weight.device) if start is not None else lin.weight.data.float())
                q.scale.copy_(gq.scale.float())
            return q

        per = share * task.seconds_left() / (len(model.model.layers) + 1)
        log(f"block-wise: {len(samples)} samples, {tokens} tokens, {per:.0f} s per block")
        exports = {}
        if os.environ.get("SN56_BLOCK_INPLACE", "0") == "1":  # lean in-place freeform layers (as the e2e stage below)
            from quantkit_c72 import ddp

            ffcfg, bpair = dict(lo=-63, hi=63, unit_bits=9), None
            if second is not None and os.environ.get("SN56_DDP_BLOCK", "0") == "1" and second.ready(300):  # both GPUs (off by default: see the fixed track)
                specs = ddp.init_specs(inits, names)
                pr_b = second.start_block(names, specs, per, seed, freeform=ffcfg, lr_scale=0.0)
                if pr_b is not None:
                    inits = ddp.broadcast_inits(inits, names, specs, head.device)
                    bpair = (pr_b, 0)
                    log("block-wise on TWO GPUs (rank 1 trains every block with its own samples)")
            quantise_blocks(model, inits, samples, per, batch=4, log=log, seed=seed, exports=exports, lr_scale=0.0, freeform=ffcfg, pair=bpair)
        else:
            if os.environ.get("SN56_FF_E8_GPTQ", "0") == "1" and os.environ.get("SN56_E8", "0") == "1":
                from quantkit_c72.gptq import e8_teacher_start

                mods = dict(model.named_modules())

                def steps_of(n):  # the E8 layers' steps as RDLinear forms them: bf16(row step) x column step
                    g = inits.get(n)
                    if g is None or not e8.wanted(tuple(mods[n[: -len(".weight")]].weight.shape)):
                        return None
                    S = g.scale.to(torch.bfloat16).float().reshape(-1, 1)
                    return S * g.col.reshape(1, -1).float() if getattr(g, "col", None) is not None else S

                t_s = time.time()
                starts = e8_teacher_start(model, samples[: int(os.environ.get("SN56_GPTQ_SAMPLES", "128"))], steps_of, log=lambda m: None, robust=10.0)
                for n, w in starts.items():
                    e8_start[id(mods[n[: -len(".weight")]])] = w
                log(f"E8 error-feedback start: {len(starts)} tensors in {time.time() - t_s:.0f} s")
            quantise_blocks(model, inits, samples, per, make=make, batch=4, log=log, seed=seed, exports=exports, lr_scale=0.0)  # no rate term here: trainable steps would shrink and the file grow
        r_blk = ref.r(model)
        log(f"block-wise calibration r {r_blk:.4f}, about {sum(entropy_bits(g.q) for g in exports.values()) / 8e6:.0f} MB")
        blockcache.save(model, exports, bmeta, r_blk, log)
        inits = exports
    clock = Clock(dev=head.device)
    for n in names:
        gq = inits.pop(n)
        col = gq.col
        # Level centres, not the unrounded block-wise weights: those sit at rounding edges and made end-to-end training
        # unstable on both 8B tasks. On centres a step change cannot move levels, so the size is set up front by the bit
        # budget (SN56_BITS) and the end-to-end stage only improves accuracy, in one cycle.
        g2 = GroupQuant(gq.q, gq.scale, torch.zeros_like(gq.scale), 8, gq.q.shape[1])
        ql.update(wrap_inplace(model, {n: g2}, lambda l, g, col=col: InplaceLinear(l, g, -63, 63, clock, col=col, unit_bits=9, latent=True)))
        if e8.wanted(tuple(ql[n].weight.shape)):
            ql[n].lattice = "e8"
            ql[n].requant()
        del gq, g2
        if os.environ.get("SN56_DEBUG_HANDOVER") and n.endswith("down_proj.weight") and int(n.split(".")[2]) % 8 == 7:
            log(f"hand-over check: through {n.split('.')[2]} calibration r {ref.r(model):.4f}")
    tables = list(tmap.values())
    qset = {id(q.weight) for q in ql.values()} | {id(p) for t in tables for p in (t.latent, t.step)}
    torch.cuda.empty_cache()
    log(f"freeform: start calibration r {ref.r(model):.4f}, goal {goal:.4f}; GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB")
    # step memory of the tables: compact (seen rows' levels + their float32 gradient) or a full clone + dense gradient
    extra = sum((6 * t.latent.numel() if t.compact else 4 * t.vocab * t.dim) + 12 * t.latent.numel() for t in tables)
    box = None
    if rep is not None:
        box = _pair_up(rep, model, ql, lambda l, g, q, c: InplaceLinear(l, g, -63, 63, c, col=q.col, unit_bits=9, latent=True), log,
                       tables_of=lambda B: wrap_embedding(B, seen.to(rep.dev), 0.35, keep=keep))
    start = int(os.environ.get("SN56_BATCH_TOKENS", "4096"))
    extra += _accum_extra(ql, start)
    bt = _probe_both(model, box["model"], clock, box["clock"], examples, box["examples"], start, log, extra) if box else probe_batch(model, clock, examples, start, log, extra=extra)
    log(f"{task.seconds_left():.0f} s left")
    best, lr0 = (fallback_mb, 1.0, None), float(os.environ.get("SN56_LR", "1e-5"))
    shares = [float(x) for x in plan_cycles.split(",")]
    # Plan F1: on the slack plan the first cycle diverged at lr0 (te54d: CE 8.7 at step 50, r 2.72; cycle 2 at 0.4 lr0
    # recovered). SN56_SLACK_LR1 scales cycle 1's lr when the slack plan is on (1.0 = as before).
    lr1_mult = float(os.environ.get("SN56_SLACK_LR1", "1.0")) if plan_cycles != os.environ.get("SN56_E2E_CYCLES", "1.0") else 1.0
    search_s = float(plan_search)  # > 0: post-training step-multiplier search for the lowest S
    total = task.seconds_left() - reserve_s - search_s
    ctl_hist, ctl_bits = [], 0.0  # (bits moved so far, calibration r) per cycle, for the secant controller
    for i, sh in enumerate(shares):
        sec = min(total * sh, task.seconds_left() - reserve_s - search_s)
        if sec < 60:
            break
        for q in ql.values():
            q.reset_moments()
        cfg = QATConfig(seconds=sec, seed=seed + i, lr=(lr0 * lr1_mult if i == 0 else 0.4 * lr0), warmup=0.02 if i == 0 else 0.05, batch_tokens=bt,
                        accum=max(1, int(os.environ.get("SN56_STEP_TOKENS", "4096")) // bt),
                        ce_weight=float(os.environ.get("SN56_E2E_CE", "0")), prompt_kl=PKL, lr_scale_mult=0.0,  # frozen steps: trained ones drift finer and undo the size control
                        watch_every=watch_every, watch_stop=float(os.environ.get("SN56_HOLDOUT_STOP", "0")))
        if second is not None:
            train_ranked(second, model, ql, examples, cfg, log, cache, clock, head, tables=tables, watch=watch,
                         tables_spec=(wrap_embedding, (seen.cpu(), 0.35), dict(keep=keep)), seconds_left=lambda: min(sec, task.seconds_left() - reserve_s))
            second = None  # both GPUs in the first cycle only; rank 1 has exited
        else:
            _train_maybe_pair(box, model, ql, examples, cfg, log, cache, clock, head, tables=tables, watch=watch)  # both GPUs in the first cycle only
        r = ref.r(model)
        mb = (sum(level_bits(q) for q in ql.values()) + sum(t.rate_bits() for t in tables)) / 8e6
        s_eff = effective_size(mb, r + 0.002 * rk, knee, cap, curv)
        log(f"cycle {i + 1}: calibration r {r:.4f}, about {mb:.1f} MB, effective {s_eff:.1f}")
        if s_eff < best[0]:
            extra = {n: p.detach() for n, p in model.named_parameters() if id(p) not in qset and "norm" in n}
            best = (s_eff, r, publish(ql, tmap, extra))
        if i + 1 < len(shares):
            # SN56_CTRL_BIG=<bits>: far below the goal (r < 0.8 goal, e.g. a template the teacher never learnt, now
            # learnt) a cycle may drop up to that many bits instead of 0.4; near the goal the moves stay +-0.4. Safe:
            # a cycle is published only when the effective size drops.
            big = float(os.environ.get("SN56_CTRL_BIG", "0"))
            # Plan F14: SN56_CTRL_SECANT=1 uses the r-per-bit slope measured between the last two cycles (te54d on H100:
            # ~0.36 after a -1.0 bit step, vs the assumed 0.12, so the next move overshot), clamped to [0.03, 0.6].
            slope = 0.12
            ctl_hist.append((ctl_bits, r))
            if os.environ.get("SN56_CTRL_SECANT", "0") == "1" and len(ctl_hist) >= 2 and abs(ctl_hist[-1][0] - ctl_hist[-2][0]) > 0.05:
                slope = min(0.6, max(0.03, (ctl_hist[-2][1] - ctl_hist[-1][1]) / (ctl_hist[-1][0] - ctl_hist[-2][0])))
            dbits = max(-big if big > 0 and r < 0.8 * goal else -0.4, min(0.4, (r - 0.012 * rk - goal) / slope))
            ctl_bits += dbits
            m = 2.0 ** (-dbits)
            log(f"steps x {m:.3f} for the next cycle ({dbits:+.2f} bits; slope {slope:.3f} r per bit)")
            med = lambda: float(torch.stack([q.scale.median() for q in ql.values()]).median())
            mb_of = lambda: sum(level_bits(q) for q in ql.values()) / 8e6
            before = (med(), mb_of())
            with torch.no_grad():
                for q in ql.values():
                    q.scale.mul_(m)
                    q.requant()
            log(f"controller: median step {before[0]:.5f} -> {med():.5f}, linears {before[1]:.1f} -> {mb_of():.1f} MB")
    if search_s > 0 and best[2] is not None:
        base_scale = {n: q.scale.detach().clone() for n, q in ql.items()}

        def apply(m):
            with torch.no_grad():
                for n, q in ql.items():
                    q.scale.copy_(base_scale[n] * m)
                    q.requant()

        def measure():
            return ref.r(model), (sum(level_bits(q) for q in ql.values()) + sum(t.rate_bits() for t in tables)) / 8e6

        m, r, mb, s_eff = multiplier_search(apply, measure, lambda b, rr: effective_size(b, rr + 0.002 * rk, knee, cap, curv), best[1],
                                            (sum(level_bits(q) for q in ql.values()) + sum(t.rate_bits() for t in tables)) / 8e6,
                                            time.time() + search_s, log)
        log(f"step multiplier search: best x {m:.3f}, r {r:.4f}, about {mb:.1f} MB, effective {s_eff:.1f} (published {best[0]:.1f})")
        if m != 1.0 and s_eff < best[0]:
            extra = {n: p.detach() for n, p in model.named_parameters() if id(p) not in qset and "norm" in n}
            best = (s_eff, r, publish(ql, tmap, extra))
    return best[2] is not None
