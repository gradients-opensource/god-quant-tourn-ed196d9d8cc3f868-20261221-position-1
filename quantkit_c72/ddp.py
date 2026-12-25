"""Two-GPU data parallelism with one process per GPU: gradients averaged by torch.distributed all-reduce (NCCL on GPUs,
gloo on CPU for tests), a drop-in for quantkit_c72.pair.Pair in train() and InplaceLinear's hook.

Why: the threaded Pair met the other replica on the host once per layer (224 rendezvous per 8B step, 373 ms of host
time per step on 2x H100) and trained slower in total than one GPU. An NCCL all-reduce is queued on the GPU: the compute
stream waits for it, the host does not, and the exchange overlaps the rest of backward. The averaging arithmetic is the
same as Pair's ((a + b) * 0.5), so both ranks stay bit-identical and match the threaded version.

Stopping: replica 0's clock decides (as with Pair). Each step rank 0 broadcasts its progress; only rank 1 reads it back
to the host (one small sync per step on GPU 1), rank 0 never blocks."""

import os

import torch
import torch.distributed as dist


class _NoEvent:
    def record(self):
        pass

    def synchronize(self):
        pass


class DistPair:
    """overlap=True: InplaceLinear starts each layer's all-reduce asynchronously and applies that layer's update at the
    next layer's hook (Clock.flush after backward), so the reduce runs while backward continues on the layers below."""

    overlap = True

    def __init__(self, device=None):
        self.rank = dist.get_rank()
        self.dev = torch.device(device) if device is not None else (torch.device("cuda", torch.cuda.current_device())
                                                                     if torch.cuda.is_available() else torch.device("cpu"))
        self.aborted, self.reason = False, ""
        self.exchanges = self.bytes = 0
        self.wait_s = 0.0
        self._buf = torch.zeros(1, dtype=torch.float64, device=self.dev)
        self.calls = 0
        self.lag = os.environ.get("SN56_DDP_LAG", "1" if self.dev.type == "cuda" else "0") == "1"
        self._prev = 0.0  # replica 0's previous value (lag mode; the first call returns 0.0 on both ranks)
        if self.lag:
            cuda = self.dev.type == "cuda"
            self._pin = [torch.zeros(1, dtype=torch.float64, pin_memory=cuda) for _ in range(2)]
            self._ev = [torch.cuda.Event() if cuda else _NoEvent() for _ in range(2)]

    def reset_lag(self) -> None:
        """Start a new lagged sequence (both ranks, at the same point): the next value() returns 0.0 on both."""
        self._prev, self.calls = 0.0, 0

    def abort(self, reason: str = "") -> None:
        if not self.aborted:
            self.aborted, self.reason = True, reason

    def avg_(self, key, rank: int, t: torch.Tensor) -> bool:
        """t := (t + other) * 0.5 on both ranks (sum all-reduce, then the same scaling as Pair.avg_)."""
        if self.aborted:
            return False
        dist.all_reduce(t)
        t.mul_(0.5)
        if rank == 0:
            self.exchanges += 1
            self.bytes += t.numel() * t.element_size()
        return True

    def start_avg(self, key, rank: int, t: torch.Tensor):
        """Queue the sum all-reduce of t; finish_avg waits for it and scales. None once aborted."""
        if self.aborted:
            return None
        return t, dist.all_reduce(t, async_op=True)

    summed = True  # finish_avg leaves the sum; InplaceLinear folds the 0.5 into its gradient scale (exact)

    def finish_avg(self, h, rank: int) -> bool:
        t, work = h
        work.wait()  # NCCL: the current stream waits for the reduce; the host does not
        if not self.summed:
            t.mul_(0.5)
        if rank == 0:
            self.exchanges += 1
            self.bytes += t.numel() * t.element_size()
        return True

    def value(self, key, rank: int, own):
        """Replica 0's value (a float) on both ranks. lag (SN56_DDP_LAG, default on with NCCL): both ranks get replica
        0's value of the PREVIOUS call, so rank 1 reads a broadcast its GPU finished long ago (pinned asynchronous copy
        and an event) instead of waiting for its stream every step; the schedule then runs one step late on both."""
        import time as _t

        if self.aborted:
            return None
        if rank == 0:
            # The value goes in as a kernel argument: no host buffer that the next step could overwrite before an
            # asynchronous copy has read it (the host runs ahead of the GPU), and no sync on rank 0.
            self._buf.fill_(float(own))
        dist.broadcast(self._buf, src=0)
        self.calls += 1
        if not self.lag:
            if rank == 0:
                return own
            t0 = _t.perf_counter()
            v = float(self._buf)
            self.wait_s += _t.perf_counter() - t0
            return v
        prev, self._prev = self._prev, float(own)
        if rank == 0:
            return prev
        slot = self.calls % 2
        self._pin[slot].copy_(self._buf, non_blocking=True)
        self._ev[slot].record()
        t0 = _t.perf_counter()
        last = 1 - slot
        v = 0.0
        if self.calls > 1:
            self._ev[last].synchronize()
            v = float(self._pin[last])
        self.wait_s += _t.perf_counter() - t0
        return v


def split_threads() -> int:
    """Each of the two processes takes half the CPU threads (both inherit the container's full count otherwise: 2 x 32
    threads on 32 cores slowed the host side of both ranks on 2x H100)."""
    n = max(1, torch.get_num_threads() // 2)
    torch.set_num_threads(n)
    return n


def init(rank: int, init_file: str, backend: str | None = None, timeout_s: float = 1800.0) -> None:
    """Join the two-rank group through a file (no network needed: the validator's trainer has none)."""
    import datetime

    split_threads()
    backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
    dist.init_process_group(backend, init_method=f"file://{init_file}", rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=timeout_s))


def done() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


# --- the second process: start, hand-over, training as rank 1 ---
#
# Rank 0 is the run itself (GPU 0). Early in the run it starts rank 1 (GPU 1) as a spawned process, which loads the
# model and fills the teacher states of its own half of the data while rank 0 does its block-wise stage. When rank 0's
# in-place layers are ready it writes a recipe (layer shapes and settings, the training config, compile/recompute
# state), both join the process group, rank 1 builds the same structure, every tensor goes from rank 0 to rank 1, a
# checksum confirms it, and both train in step. Only rank 0 publishes. Every failure path ends in rank 0 training alone
# with a loud log line.


def _to(x, dev):
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, (list, tuple)):
        return type(x)(_to(v, dev) for v in x)
    if isinstance(x, dict):
        return {k: _to(v, dev) for k, v in x.items()}
    return x


def _ordered(model):
    from quantkit_c72.pair import tensors_of

    for name, mod in sorted(model.named_modules(), key=lambda kv: kv[0]):
        for k, t in sorted(tensors_of(mod).items(), key=lambda kv: kv[0]):
            yield f"{name}.{k}", t


def structure_key(model) -> float:
    """A number naming every tensor's name, shape and dtype in broadcast order (both ranks must agree on it)."""
    import zlib

    h = 0
    for n, t in _ordered(model):
        h = zlib.crc32(f"{n}{tuple(t.shape)}{t.dtype}".encode(), h)
    return float(h)


_WIRE = (torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int32, torch.int64, torch.int8, torch.uint8)


@torch.no_grad()
def broadcast_module(model) -> float:
    """Every tensor of every module from rank 0 to rank 1, in a fixed order. Returns a float64 checksum of all of them
    (accumulated on the device, one sync) for same_number()."""
    dev = next(model.parameters()).device
    nccl = dist.get_backend() == "nccl"
    acc = torch.zeros((), dtype=torch.float64, device=dev)
    seen = set()
    for _, t in _ordered(model):
        if not t.numel() or id(t) in seen:
            continue
        seen.add(id(t))
        x = t.data if isinstance(t, torch.nn.Parameter) else t
        # NCCL and gloo carry no int16 or bool: those (and anything not contiguous or not on the GPU under NCCL) travel
        # as raw bytes through a staging copy.
        direct = x.dtype in _WIRE and x.is_contiguous() and (not nccl or x.device.type == "cuda")
        if direct:
            dist.broadcast(x, src=0)
        else:
            tmp = x.detach().contiguous().to(dev if nccl else x.device)
            raw = tmp.view(torch.uint8) if tmp.dtype not in _WIRE else tmp
            dist.broadcast(raw, src=0)
            x.copy_(tmp.to(x.device))
        acc += x.sum(dtype=torch.float64).to(dev) if x.dtype != torch.bool else x.sum().double().to(dev)
    return float(acc)


def same_number(value: float, device) -> bool:
    """True on both ranks when both passed exactly the same number."""
    a = torch.tensor([value], dtype=torch.float64, device=device)
    b = a.clone()
    dist.broadcast(b, src=0)
    ok = (a == b).double()
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return bool(ok.item() == 1.0)


@torch.no_grad()
def layers_checksum(ql) -> float:
    """float64 sum over every in-place layer's trained state (latent, moments, steps, weights), position-weighted per
    layer so swapped layers do not cancel."""
    dev = next(iter(ql.values())).X.device
    acc = torch.zeros((), dtype=torch.float64, device=dev)
    for k, q in enumerate(ql.values(), 1):
        for t in (q.X, q.m, q.v, q.scale, q.sm, q.sv, q.weight):
            acc += k * t.sum(dtype=torch.float64)
    return float(acc)


def check_identical(ql, log) -> bool:
    """Both ranks call this after training: True when their layers are bit-identical (by checksum); loud otherwise."""
    dev = next(iter(ql.values())).X.device
    ok = same_number(layers_checksum(ql), dev)
    log("replicas identical after training: yes" if ok else "REPLICAS DIFFER after training (rank 0's state is published)")
    return ok


def layer_recipe(ql) -> dict:
    """What rank 1 needs to build the same in-place layers (shapes and settings; every value arrives by broadcast)."""
    out = {}
    for n, q in ql.items():
        o, G, _ = q.X.shape
        out[n] = dict(o=o, i=q.in_features, G=G, bits=q.bits, group=q.group, lo=q.lo, hi=q.hi, unit=q.unit, use_compile=q.use_compile,
                      col=None if q.col.numel() == 1 else q.col.detach().cpu(), latent=q.latent_init, lattice=getattr(q, "lattice", None))
    return out


def build_layers(model, recipe: dict, clock) -> dict:
    """In-place layers with the recipe's structure and placeholder values."""
    import math

    from quantkit_c72.inplace import InplaceLinear, wrap_inplace
    from quantkit_c72.quant import GroupQuant

    ql = {}
    for n, r in recipe.items():
        g = GroupQuant(torch.zeros(r["o"], r["i"], dtype=torch.int8), torch.ones(r["o"], r["G"], dtype=torch.bfloat16),
                       torch.zeros(r["o"], r["G"], dtype=torch.int8), r["bits"], r["group"])
        ql.update(wrap_inplace(model, {n: g}, lambda l, g_, r=r: InplaceLinear(l, g_, r["lo"], r["hi"], clock, col=r["col"],
                                                                               unit_bits=int(round(-math.log2(r["unit"]))),
                                                                               use_compile=r["use_compile"], latent=r["latent"])))
        if r.get("lattice"):  # E8 layers re-round onto E8 after every update: rank 1 must do the same as rank 0
            ql[n].lattice = r["lattice"]
    return ql


def model_setup(model) -> dict:
    """Compile and recompute state of `model` (rank 0 after its micro-batch probe), for apply_setup on rank 1."""
    layers = model.model.layers
    return dict(compiled=bool(getattr(model, "_layers_compiled", False)), no_compile=bool(getattr(model, "_no_layer_compile", False)),
                ckpt=[bool(getattr(l, "gradient_checkpointing", False)) for l in layers])


def apply_setup(model, setup: dict) -> None:
    from quantkit_c72.qat import compile_layers, uncompile_layers

    if setup["no_compile"]:
        uncompile_layers(model)
    elif setup["compiled"]:
        compile_layers(model)
    if any(setup["ckpt"]) and not getattr(model, "_ckpt_on", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model._ckpt_on = True
    for l, on in zip(model.model.layers, setup["ckpt"]):
        if hasattr(l, "gradient_checkpointing"):
            l.gradient_checkpointing = on


def handshake(model, rank: int) -> None:
    """After both built the same structure: rank 0's tensors onto rank 1, checked. Raises when they differ."""
    dev = next(model.parameters()).device
    if not same_number(structure_key(model), dev):
        raise RuntimeError("the two ranks built different structures")
    total = broadcast_module(model)
    if not same_number(total, dev):
        raise RuntimeError("rank 1 differs from rank 0 after the broadcast")


def die_with_parent() -> None:
    """Rank 1 must never outlive rank 0 (a parent killed at its deadline would leave it holding GPU 1): SIGKILL on the
    parent's death (Linux prctl), and a watcher thread on the parent pid as a second line."""
    import signal
    import threading
    import time as _t

    ppid = os.getppid()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL))  # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001
        pass

    def watch():
        while True:
            if os.getppid() != ppid:
                os._exit(4)
            _t.sleep(1.0)

    threading.Thread(target=watch, name="sn56-parent-watch", daemon=True).start()


def block_samples(examples, seed: int, max_samples: int = 2048, max_tokens: int = 400_000):
    """The block-wise stage's samples from a list of (ids, labels), as run_e2e_fixed draws them."""
    import random as _r

    rng, out, tokens = _r.Random(seed), [], 0
    for k in rng.sample(range(len(examples)), len(examples)):
        if len(out) >= max_samples or tokens >= max_tokens:
            break
        out.append(torch.tensor([examples[k][0][:1024]]))
        tokens += out[-1].shape[1]
    return out, tokens


@torch.no_grad()
def broadcast_inits(inits: dict, names: list, specs: dict, dev) -> dict:
    """Rank 0's block-wise start levels (GroupQuant per name) onto rank 1 (specs: name -> shapes, dtypes, bits, group)."""
    from quantkit_c72.quant import GroupQuant

    out = {}
    for n in names:
        sp = specs[n]
        if dist.get_rank() == 0:
            g = inits[n]
            ts = [g.q.to(dev).contiguous(), g.scale.to(dev).contiguous(), (g.zero if g.zero is not None else torch.zeros(sp["scale"], dtype=torch.int8)).to(dev).contiguous()]
        else:
            ts = [torch.empty(sp["q"], dtype=torch.int8, device=dev), torch.empty(sp["scale"], dtype=getattr(torch, sp["scale_dtype"]), device=dev),
                  torch.empty(sp["scale"], dtype=torch.int8, device=dev)]
        if sp.get("col"):  # freeform starts: column steps (float32)
            ts.append(inits[n].col.to(dev).float().contiguous() if dist.get_rank() == 0 else torch.empty(sp["col"], dtype=torch.float32, device=dev))
        for t in ts:
            raw = t.view(torch.uint8) if t.dtype not in _WIRE else t
            dist.broadcast(raw, src=0)
        out[n] = GroupQuant(ts[0], ts[1], ts[2] if sp["zero"] else None, sp["bits"], sp["group"])
        if sp.get("col"):
            out[n].col = ts[3]
    return out


def init_specs(inits: dict, names: list) -> dict:
    col = lambda g: tuple(g.col.shape) if getattr(g, "col", None) is not None else None  # noqa: E731
    return {n: dict(q=tuple(inits[n].q.shape), scale=tuple(inits[n].scale.shape), scale_dtype=str(inits[n].scale.dtype).split(".")[-1],
                    zero=inits[n].zero is not None, bits=inits[n].bits, group=inits[n].group_size, col=col(inits[n])) for n in names}


def follow(work_dir: str, model, examples, cache, head, log, backend=None, wait_s: float = 4 * 3600.0):
    """Rank 1, after its own preparation: announce readiness, wait for rank 0's recipe, join, build the same layers, take
    every tensor from rank 0, train in step with it. Returns train()'s steps, or None when rank 0 went on alone."""
    import pickle
    import time as _t
    from pathlib import Path

    from quantkit_c72.inplace import Clock
    from quantkit_c72.qat import train

    wd = Path(work_dir)
    (wd / "ready").write_text("ready")
    t0 = _t.time()
    dev = next(model.parameters()).device
    joined = False
    while True:
        if (wd / "block.pkl").exists() and not joined:  # the block-wise stage on both GPUs first
            _t.sleep(0.2)
            br = pickle.loads((wd / "block.pkl").read_bytes())
            init(1, br["init_file"], backend, br.get("timeout_s", 600.0))
            joined = True
            from quantkit_c72.blockwise import quantise_blocks

            inits = broadcast_inits({}, br["names"], br["specs"], dev)
            samples, tokens = block_samples(examples, br["seed"] + 1)
            log(f"rank 1 block-wise: {len(samples)} samples of its own, {tokens} tokens")
            bp = DistPair(device=dev)
            kw = dict(freeform=br["freeform"], lr_scale=br.get("lr_scale", 1e-5)) if br.get("freeform") else {}
            quantise_blocks(model, inits, samples, br["per"], batch=4, log=log, seed=br["seed"] + 1, pair=(bp, 1), **kw)
            log("rank 1 block-wise done")
            continue
        if (wd / "recipe.pkl").exists():
            break
        if (wd / "alone").exists() or _t.time() - t0 > wait_s:
            log("rank 0 goes on alone; rank 1 stops")
            return None
        _t.sleep(0.5)
    recipe = pickle.loads((wd / "recipe.pkl").read_bytes())
    if not joined:
        init(1, recipe["init_file"], backend, recipe.get("timeout_s", 600.0))
    try:
        clock = Clock(accum=1, dev=dev)
        ql = build_layers(model, recipe["layers"], clock)
        tabs = []
        if recipe.get("tables"):
            fn, args, kw = recipe["tables"]
            tabs = list(fn(model, *_to(args, dev), **_to(kw, dev)).values())
        apply_setup(model, recipe["setup"])
        handshake(model, 1)
        cfg = recipe["cfg"]
        cfg.seed = cfg.seed + 7919  # its own batch order over its own share
        cfg.watch_every = 0.0
        pr = DistPair(device=dev)
        clock.pair_with(pr, 1, ql)
        log(f"rank 1 ready: {len(ql)} layers, {len(examples)} examples of its own")
        steps = train(model, None, ql, examples, cfg, log=log, tables=tabs, cache=cache, clock=clock, teacher_head=head, pair=(pr, 1))
        log(f"rank 1 done: {steps} steps; waited {pr.wait_s:.1f} s on the progress broadcast ({'lagged' if pr.lag else 'per step'})")
        check_identical(ql, log)
        return steps
    finally:
        done()


def abort_group() -> None:
    """Make collectives that wait for a dead peer fail instead of hanging (NCCL would wait for its timeout)."""
    from torch.distributed import distributed_c10d as c10d

    try:
        if hasattr(c10d, "_abort_process_group"):
            c10d._abort_process_group()
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        dist.group.WORLD._get_backend(torch.device("cuda")).abort()
    except Exception:  # noqa: BLE001
        pass


class Second:
    """Rank 0's handle on the rank-1 process: start, readiness, recipe hand-over, watchdog, fallback."""

    def __init__(self, target, args, work_dir: str, log):
        import multiprocessing as mp

        os.makedirs(work_dir, exist_ok=True)
        for f in ("ready", "recipe.pkl", "alone", "init"):
            try:
                os.remove(os.path.join(work_dir, f))
            except FileNotFoundError:
                pass
        self.work_dir, self.log, self.joined, self.lost = work_dir, log, False, ""
        self.proc = mp.get_context("spawn").Process(target=target, args=args, daemon=True, name="sn56-rank1")
        self.proc.start()
        log(f"second GPU: rank-1 process {self.proc.pid} started")

    def ready(self, timeout_s: float) -> bool:
        import time as _t

        t0 = _t.time()
        while _t.time() - t0 < timeout_s:
            if os.path.exists(os.path.join(self.work_dir, "ready")):
                return True
            if not self.proc.is_alive():
                self.give_up(f"rank-1 process died before it was ready (exit code {self.proc.exitcode})")
                return False
            _t.sleep(0.5)
        self.give_up(f"rank-1 process not ready after {timeout_s:.0f} s")
        return False

    def _send(self, name: str, obj: dict) -> None:
        import pickle

        tmp = os.path.join(self.work_dir, name + ".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(obj, f)
        os.replace(tmp, os.path.join(self.work_dir, name))

    def start_block(self, names, specs, per: float, seed: int, backend=None, timeout_s: float = 600.0, freeform=None, lr_scale=None):
        """Block-wise on both GPUs: send the stage's recipe, join the group (from here on it stays joined). Returns a
        DistPair, or None (one GPU, loud)."""
        rec = dict(names=list(names), specs=specs, per=per, seed=seed, init_file=os.path.join(self.work_dir, "init"), timeout_s=timeout_s,
                   freeform=freeform, **({} if lr_scale is None else {"lr_scale": lr_scale}))
        self._send("block.pkl", rec)
        try:
            init(0, rec["init_file"], backend, timeout_s)
            self.joined = True
        except Exception as e:  # noqa: BLE001
            self.give_up(f"block-wise hand-over failed ({type(e).__name__}: {e})")
            return None
        self.pr = DistPair(device=None)
        self._watch()
        return self.pr

    def join(self, recipe: dict, model, ql, backend=None, timeout_s: float = 600.0):
        """Send the recipe, join the group (unless the block-wise stage already did), broadcast, check. Returns a
        DistPair paired with ql, or None (one GPU)."""
        recipe = dict(recipe, init_file=os.path.join(self.work_dir, "init"), timeout_s=timeout_s)
        self._send("recipe.pkl", recipe)
        try:
            if not self.joined:
                init(0, recipe["init_file"], backend, timeout_s)
                self.joined = True
            handshake(model, 0)
        except Exception as e:  # noqa: BLE001
            self.give_up(f"hand-over failed ({type(e).__name__}: {e})")
            return None
        dev = next(model.parameters()).device
        pr = DistPair(device=dev)
        ql_clock = next(iter(ql.values())).clock
        ql_clock.pair_with(pr, 0, ql)
        watching = getattr(self, "pr", None) is not None
        self.pr = pr
        if not watching:
            self._watch()
        return pr

    def _watch(self) -> None:
        """Rank 1 dying mid-training: stop exchanging and abort the group, so rank 0's waits fail instead of hanging."""
        import threading
        import time as _t

        def run():
            while self.joined and not self.lost:
                if not self.proc.is_alive():
                    if self.proc.exitcode == 0:  # rank 1 finished its training (rank 0 had already told it to stop)
                        return
                    self.lost = f"rank-1 process died while training (exit code {self.proc.exitcode})"
                    self.log(f"SECOND GPU LOST: {self.lost}; rank 0 goes on alone")
                    self.pr.abort(self.lost)
                    abort_group()
                    return
                _t.sleep(0.5)

        threading.Thread(target=run, name="sn56-rank1-watch", daemon=True).start()

    def give_up(self, reason: str) -> None:
        self.lost = self.lost or reason
        self.log(f"SECOND GPU NOT USED: {reason}; training on ONE GPU")
        with open(os.path.join(self.work_dir, "alone"), "w") as f:
            f.write(reason)
        if self.joined:
            abort_group()
        self.close(10.0)

    def close(self, wait_s: float = 120.0) -> None:
        self.joined = False
        if self.proc.is_alive():
            self.proc.join(wait_s)
        if self.proc.is_alive():
            self.log("rank-1 process still running; killing it")
            self.proc.kill()
            self.proc.join(10)
        try:
            done()
        except Exception:  # noqa: BLE001
            pass


@torch.no_grad()
def average_block_state(pr, rank: int, qs: dict, masters, norm_params, opt, key) -> bool:
    """Local-SGD block-wise (SN56_BLOCK_LOCALSGD, plan C2a-2): both ranks train the same block on their own samples
    without any per-step exchange; every K steps (and at the block's end) this averages the whole state across the two
    ranks: every in-place layer's latent X (int16, averaged in float32 and rounded half to even), its Adam moments m
    (bf16) and v (log-coded uint8: decoded, averaged, re-coded), its step moments and steps; every norm's float32
    master and its Adam moments. One float32 all-reduce per layer. False once the pair is aborted."""
    from quantkit_c72.inplace import V_MIN_LOG2, V_PER_OCTAVE

    for nx, q in enumerate(qs.values()):
        v = torch.where(q.v == 0, 0.0, torch.exp2(q.v.float() * (1.0 / V_PER_OCTAVE) + V_MIN_LOG2))
        parts = [q.X.float(), q.m.float(), v, q.sm.float(), q.sv.float(), q.scale.float()]
        flat = torch.cat([p.reshape(-1) for p in parts])
        if not pr.avg_((key, "q", nx), rank, flat):
            return False
        out, a = [], 0
        for p in parts:
            out.append(flat[a : a + p.numel()].view(p.shape))
            a += p.numel()
        X, m, vn, sm, sv, sc = out
        q.X.copy_(X.round().clamp(-32767, 32767).to(torch.int16))
        q.m.copy_(m.to(q.m.dtype))
        q.v.copy_(torch.where(vn < 2.0**V_MIN_LOG2, 0.0,
                              ((torch.log2(vn.clamp(min=2.0**V_MIN_LOG2)) - V_MIN_LOG2) * V_PER_OCTAVE).round().clamp(1, 255)).to(torch.uint8))
        q.sm.copy_(sm)
        q.sv.copy_(sv)
        q.scale.copy_(sc)
        q.requant()
    for i, (w, p) in enumerate(zip(masters, norm_params)):
        st = opt.state.get(w, {})
        parts = [w.data] + [st[k] for k in ("exp_avg", "exp_avg_sq") if k in st]
        flat = torch.cat([t.reshape(-1).float() for t in parts])
        if not pr.avg_((key, "n", i), rank, flat):
            return False
        a = 0
        for t in parts:
            t.copy_(flat[a : a + t.numel()].view(t.shape).to(t.dtype))
            a += t.numel()
        p.data.copy_(w.data.to(p.dtype))
    return True
