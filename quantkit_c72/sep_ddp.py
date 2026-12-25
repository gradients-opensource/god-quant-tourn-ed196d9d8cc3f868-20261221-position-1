"""Opt-in (SEP_R3_DDP=1): the sep freeform R3 step training on two GPUs, one process per GPU.

The trainable state of R3 is tiny (one row and one column multiplier per coded matrix, ~4M floats on an 8B model, plus
the norms at learning rate 0), so plain data parallelism fits: rank 1 (GPU 1) holds its own teacher and a copy of the
step-wrapped student, both ranks draw their own batches from their own half of the training rows, and every step the
gradients are averaged by one all-reduce of a single flat buffer. The Grams' factors (U), parked on GPU 1 otherwise,
wait in host memory while the two ranks train (R3 does not use them; rounding moves them per batch when needed).

Rank 0 is the run itself: it evaluates, publishes and decides when to stop (its clock, broadcast every step); rank 1
only trains. Every failure (rank 1 not ready, a broken hand-over, rank 1 dying or a collective failing mid-training)
ends in rank 0 training alone for the time left, with a loud log line. CPU (tests): SEP_R3_DDP_CPU=1 runs both ranks
as CPU processes over gloo."""

import copy
import os
import pickle
import time

import torch
import torch.distributed as dist

from quantkit_c72 import ddp


def wanted(cuda: bool, default: str = "0") -> bool:
    if os.environ.get("SEP_R3_DDP", default) != "1":
        return False
    if cuda:
        return torch.cuda.device_count() >= 2
    return os.environ.get("SEP_R3_DDP_CPU", "0") == "1"


class FlatPair(ddp.DistPair):
    """DistPair whose gradients travel as one float32 buffer per step (train() checks `flat`)."""

    flat = True

    def avg_flat_(self, key, rank: int, ts) -> bool:
        if self.aborted:
            return False
        flat = torch.cat([t.reshape(-1).float() for t in ts])
        dist.all_reduce(flat)
        flat.mul_(0.5)  # (a + b) * 0.5: bit-identical on both ranks; equal to a when both sent a
        a = 0
        for t in ts:
            t.copy_(flat[a : a + t.numel()].view(t.shape).to(t.dtype))
            a += t.numel()
        if rank == 0:
            self.exchanges += 1
            self.bytes += flat.numel() * 4
        return True


@torch.no_grad()
def steps_checksum(ql) -> float:
    """float64 sum of every multiplier, position-weighted per matrix."""
    acc = None
    for k, q in enumerate(ql.values(), 1):
        s = k * q.scale.detach().sum(dtype=torch.float64)
        acc = s if acc is None else acc + s
    return float(acc) if acc is not None else 0.0


def check_identical(ql, log, who: str = "") -> bool:
    dev = next(iter(ql.values())).scale.device
    ok = ddp.same_number(steps_checksum(ql), dev)
    log(f"sep R3 DDP{who}: replicas identical after training: yes" if ok else
        f"sep R3 DDP{who}: REPLICAS DIFFER after training (rank 0's state is published)")
    return ok


def build_steps(student, layers) -> dict:
    """Rank 1: SepLinear placeholders (zero codes, unit steps) in rank 0's order; the values arrive by broadcast."""
    from quantkit_c72 import sep

    mods = dict(student.named_modules())
    ql = {}
    for n, o, i in layers:
        path = n[: -len(".weight")]
        parent, leaf = path.rsplit(".", 1)
        q = sep.SepLinear(mods[path], torch.zeros(o, i, dtype=torch.int16), torch.ones(o), torch.ones(i))
        setattr(mods[parent], leaf, q)
        ql[n] = q
    return ql


def fingerprint(examples) -> tuple:
    return len(examples), sum(len(e[0]) for e in examples)


def split(examples, rank: int):
    return examples[rank::2]


# ---- rank 1 ---------------------------------------------------------------------------------------------------------


def _log1(s: str) -> None:
    print(f"[quantkit_c72 {time.strftime('%H:%M:%S')}] GPU 1 {s}", flush=True)


def rank1_main(task, seed: int, work_dir: str, cpu: bool) -> None:
    """Entry of the spawned rank-1 process: the same training rows as rank 0, the teacher and a student on GPU 1, then
    follow()."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quantkit_c72.data import supervised_examples

    ddp.die_with_parent()
    log = _log1
    if not cpu:
        torch.cuda.set_device(1)
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed,
                                   exclude=task.calibration_path, log=log)

    def load():
        m = AutoModelForCausalLM.from_pretrained(str(task.model_dir), dtype=torch.bfloat16, device_map=None if cpu else {"": 1}).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        if cpu:
            m._no_layer_compile = True
        return m

    teacher, student = load(), load()
    log(f"sep R3 DDP rank 1 loaded: {len(examples)} rows")
    follow(work_dir, teacher, student, examples, log)


def follow(work_dir: str, teacher, student, examples, log, wait_s: float = 4 * 3600.0):
    """Rank 1: announce readiness, wait for rank 0's recipe, join, rebuild the step-wrapped student, take every tensor
    of both models from rank 0, train in step with it. Returns train()'s steps, or None when rank 0 went on alone."""
    from pathlib import Path

    wd = Path(work_dir)
    (wd / "ready").write_text("ready")
    t0 = time.time()
    while not (wd / "recipe.pkl").exists():
        if (wd / "alone").exists() or time.time() - t0 > wait_s:
            log("sep R3 DDP: rank 0 goes on alone; rank 1 stops")
            return None
        time.sleep(0.5)
    time.sleep(0.2)
    rc = pickle.loads((wd / "recipe.pkl").read_bytes())
    os.environ.update(rc["env"])  # rank 0's settings (some are set during its run)
    from quantkit_c72 import sep
    from quantkit_c72.qat import TeacherCache, train

    sep.MULT_LIMIT = tuple(rc["mult_limit"])
    sep.SepLinear.fp8_mode = rc["fp8_mode"]
    sep.SepLinear.fast = rc["fast"]
    ddp.init(1, rc["init_file"], rc["backend"], rc["timeout_s"])
    try:
        dev = next(student.parameters()).device
        ql = build_steps(student, rc["layers"])
        ddp.apply_setup(student, rc["setup"])
        ddp.handshake(student, 1)
        ddp.handshake(teacher, 1)
        fp = fingerprint(examples)
        if fp != tuple(rc["fingerprint"]):
            log(f"sep R3 DDP rank 1: training rows differ from rank 0's ({fp} vs {tuple(rc['fingerprint'])}); training on its own")
        ex = examples if rc.get("same_data") else split(examples, 1)
        cfg = rc["cfg"]
        cfg.seed = cfg.seed + (0 if rc.get("same_data") else 7919)  # its own batch order over its own share
        cfg.watch_every = 0.0
        pr = FlatPair(device=dev)
        log(f"sep R3 DDP rank 1 ready: {len(ql)} matrices, {len(ex)} rows of its own")
        steps = train(student, teacher, ql, ex, cfg, log=log, cache=TeacherCache(rc["cache_gb"]), pair=(pr, 1))
        log(f"sep R3 DDP rank 1 done: {steps} steps; waited {pr.wait_s:.1f} s on the progress broadcast")
        if not pr.aborted:
            check_identical(ql, log, " rank 1")
        if rc.get("dump"):  # tests: the final multipliers
            torch.save({n: q.scale.detach().cpu() for n, q in ql.items()}, rc["dump"])
        return steps
    finally:
        ddp.done()


# ---- rank 0 ---------------------------------------------------------------------------------------------------------


def start(task, seed: int, work_dir: str, cpu: bool, log):
    """Spawn rank 1 (it loads while rank 0 measures its R3 start). None (one GPU, loud) when that fails."""
    try:
        return ddp.Second(rank1_main, (task, seed, work_dir, cpu), work_dir, log)
    except Exception as e:  # noqa: BLE001
        log(f"sep R3 DDP: SECOND GPU NOT USED: could not start the rank-1 process ({type(e).__name__}: {e})")
        return None


def join(second, student, teacher, ql, examples, cfg, cache_gb: float, log, ready_s: float, timeout_s: float = 3600.0,
         same_data: bool = False, dump: str = ""):
    """Rank 0: wait for rank 1, send the recipe, join the group, broadcast both models, check. Returns a FlatPair or
    None (one GPU, loud; rank 1 is told to stop)."""
    from quantkit_c72 import sep

    if second is None or not second.ready(ready_s):
        return None
    dev = next(student.parameters()).device
    backend = "nccl" if dev.type == "cuda" else "gloo"
    rc = dict(layers=[(n, q.out_features, q.in_features) for n, q in ql.items()], cfg=copy.deepcopy(cfg), setup=ddp.model_setup(student),
              env=dict(os.environ), mult_limit=tuple(sep.MULT_LIMIT), fp8_mode=sep.SepLinear.fp8_mode, fast=sep.SepLinear.fast,
              cache_gb=cache_gb, fingerprint=fingerprint(examples), same_data=same_data, dump=dump, backend=backend,
              init_file=os.path.join(second.work_dir, "init"), timeout_s=timeout_s)
    # One tensor per buffer, as rank 1 builds them (broadcast_module skips a tensor it has already sent: q/k/v share their
    # column steps on rank 0, which would leave rank 1 one broadcast short). Same values, a few KB more.
    seen = set()
    for q in ql.values():
        for k in ("a", "b"):
            t = getattr(q, k)
            if id(t) in seen:
                setattr(q, k, t.clone())
            seen.add(id(getattr(q, k)))
    second._send("recipe.pkl", rc)
    n_threads = torch.get_num_threads()
    try:
        ddp.init(0, rc["init_file"], backend, timeout_s)
        torch.set_num_threads(n_threads)  # rank 0 keeps its threads (its R4 encode runs in this process)
        second.joined = True
        t0 = time.time()
        ddp.handshake(student, 0)
        ddp.handshake(teacher, 0)
        log(f"sep R3 DDP: both models on rank 1 and checked ({time.time() - t0:.0f} s)")
    except Exception as e:  # noqa: BLE001
        torch.set_num_threads(n_threads)
        second.give_up(f"hand-over failed ({type(e).__name__}: {e})")
        return None
    pr = FlatPair(device=dev)
    second.pr = pr
    second._watch()
    return pr


def train_two(second, pr, train_fn, cfg, ql, log, seconds_left):
    """Rank 0's R3 training with rank 1 (pr from join), else alone. train_fn(cfg, pair) runs train() as rank 0 (pair
    None: alone). Rank 1 lost or any error mid-training: rank 0 trains alone for the time left, at the learning rate the
    schedule had reached. Returns train()'s steps."""
    import math

    if pr is None:
        if second is not None:
            second.close(10.0)
        return train_fn(cfg, None)
    t0 = time.time()

    def go_alone(reason):
        second.lost = second.lost or reason
        log(f"sep R3 DDP: SECOND GPU LOST mid-training ({second.lost}); rank 0 trains on ONE GPU for the time left")
        try:
            second.close(10.0)
        except Exception:  # noqa: BLE001
            pass
        left = seconds_left()
        if left < 30:
            return None
        frac = min(1.0, (time.time() - t0) / cfg.seconds)
        c2 = copy.copy(cfg)
        c2.history = []
        if frac > cfg.warmup:
            mult = cfg.floor + (1 - cfg.floor) * 0.5 * (1 + math.cos(math.pi * (frac - cfg.warmup) / (1 - cfg.warmup)))
            c2.lr, c2.warmup = cfg.lr * mult, 0.0
        c2.seconds = left
        return train_fn(c2, None)

    kill_at = float(os.environ.get("SEP_R3_DDP_TEST_KILL_AT", "0"))  # tests only: kill rank 1 this many seconds in
    if kill_at > 0:
        import threading

        threading.Timer(kill_at, lambda: (log(f"test: killing rank 1 after {kill_at:.0f} s"), second.proc.kill())).start()
    try:
        try:
            steps = train_fn(cfg, (pr, 0))
        except Exception as e:  # noqa: BLE001 - any failure with two ranks: one GPU for the time left
            pr.abort(f"{type(e).__name__}: {e}")
            ddp.abort_group()
            return go_alone(f"{type(e).__name__}: {e}")
        if pr.aborted:
            return go_alone(pr.reason or "aborted")
        try:
            check_identical(ql, log)
        except Exception as e:  # noqa: BLE001 - rank 1 gone after its last step: the result is rank 0's either way
            log(f"sep R3 DDP: replica check skipped ({type(e).__name__})")
        log(f"sep R3 DDP: {pr.exchanges} gradient exchanges, {pr.bytes / 2**30:.2f} GiB")
        return steps
    finally:
        second.close()
