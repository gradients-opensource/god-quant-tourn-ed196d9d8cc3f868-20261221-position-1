"""Two-GPU data parallelism inside one process, for tasks the validator runs on two H100s (input model above 4B).

A replica of the student on the second GPU is trained by a second thread on its own share of the data. Every gradient is
averaged between the replicas before its update (InplaceLinear's hook, and train() for the other parameters) and both
replicas apply the same update with the same dither, so they stay bit-identical; only replica 0 is measured and published.

No process group: the exchange is a device-to-device copy between two threads. PyTorch runs such a copy on the source
device's current stream and makes the destination wait for it, so stream order is kept without host synchronisation.
Any failure drops back to one GPU: the other side's wait is aborted (or times out) and replica 0 trains on alone."""

import os
import threading
import time

import torch


class Pair:
    def __init__(self, timeout: float = 600.0):
        self.cv = threading.Condition()
        self.posts: dict = {}
        self.copied: dict = {}
        self.aborted = False
        self.reason = ""
        self.timeout = timeout
        self.wait_s = 0.0
        self.exchanges = 0
        self.bytes = 0
        self.sides: dict = {}
        self.overlap = os.environ.get("SN56_PAIR_OVERLAP", "0") == "1"

    def abort(self, reason: str = "") -> None:
        with self.cv:
            if not self.aborted:
                self.aborted, self.reason = True, reason
            self.cv.notify_all()

    def _meet(self, store: dict, key, rank: int, value):
        """Post value under key and return the other replica's value for the same key; None once aborted or timed out."""
        t0 = time.time()
        with self.cv:
            if self.aborted:
                return None
            s = store.setdefault(key, [None, None, 0])
            s[rank] = value
            self.cv.notify_all()
            ok = self.cv.wait_for(lambda: self.aborted or s[1 - rank] is not None, self.timeout)
            if self.aborted or not ok:
                if not ok:
                    self.aborted, self.reason = True, f"no answer for {key} in {self.timeout:.0f} s"
                self.cv.notify_all()
                return None
            other = s[1 - rank]
            s[2] += 1
            if s[2] == 2:
                del store[key]
        if rank == 0:
            self.wait_s += time.time() - t0
        return other

    def value(self, key, rank: int, own):
        """Replica 0's value on both sides (None on replica 1 once aborted)."""
        other = self._meet(self.posts, key, rank, own)
        if rank == 0:
            return own
        return other

    def avg_(self, key, rank: int, t: torch.Tensor) -> bool:
        """Replace t by the mean of both replicas' t. Both sides compute a + b in the same order of operands' values
        (addition is commutative), so the results are bit-identical. False once aborted: t is left as it is."""
        other = self._meet(self.posts, key, rank, t)
        if other is None:
            return False
        o = other.to(t.device, copy=True)  # queued on the other device's stream, after the kernels that produced it
        if self._meet(self.copied, key, rank, True) is None:  # the other side has queued its copy of t: t may change now
            return False
        t.add_(o).mul_(0.5)
        if rank == 0:
            self.exchanges += 1
            self.bytes += t.numel() * t.element_size()
        return True


class _Done:
    """Posted by finish_avg when there is no CUDA event (CPU): _meet needs a value that is not None."""


DONE = _Done()


def _side(pair, dev):
    """One copy stream per device, shared by both threads (each copy carries its own events)."""
    with pair.cv:
        st = pair.sides.get(dev)
        if st is None:
            st = pair.sides[dev] = torch.cuda.Stream(device=dev)
        return st


def start_avg(pair, key, rank: int, t: torch.Tensor):
    """First half of avg_ for overlap (SN56_PAIR_OVERLAP=1): post t with its ready event and queue the copy of the other
    replica's t to t.device on side streams, so neither compute stream waits for the link. Returns a handle for
    finish_avg, or None once aborted."""
    ready = None
    if t.is_cuda:
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(t.device))
    other = pair._meet(pair.posts, key, rank, (t, ready))
    if other is None:
        return None
    ot, oready = other
    if not t.is_cuda:
        return key, t, ot.to(t.device, copy=True), None
    s_src, s_dst = _side(pair, ot.device), _side(pair, t.device)
    with torch.cuda.stream(s_src), torch.cuda.stream(s_dst):
        s_src.wait_event(oready)  # the other replica's gradient is complete
        o = ot.to(t.device, non_blocking=True)  # runs on s_src; s_dst waits for it
    copied = torch.cuda.Event()
    copied.record(s_dst)
    return key, t, o, copied


def finish_avg(pair, h, rank: int) -> bool:
    """Second half: once the other replica has queued its copy of our t, t := (t + other) / 2 on the compute stream
    after both copies are done. Same arithmetic as avg_, so the replicas stay bit-identical. False once aborted."""
    key, t, o, copied = h
    peer = pair._meet(pair.copied, key, rank, copied if copied is not None else DONE)
    if peer is None:
        return False
    if t.is_cuda:
        cs = torch.cuda.current_stream(t.device)
        cs.wait_event(copied)  # our incoming copy
        cs.wait_event(peer)  # the other side's read of our t
        o.record_stream(cs)
    t.add_(o).mul_(0.5)
    if rank == 0:
        pair.exchanges += 1
        pair.bytes += t.numel() * t.element_size()
    return True


def link_gbps(nbytes: int = 512 << 20, reps: int = 6) -> float:
    """GPU 0 -> GPU 1 copy bandwidth (GB/s), as the gradient exchange uses it."""
    a = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")
    b = torch.empty(nbytes, dtype=torch.uint8, device="cuda:1")
    b.copy_(a)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    t0 = time.time()
    for _ in range(reps):
        b.copy_(a, non_blocking=True)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    el = time.time() - t0
    del a, b
    torch.cuda.empty_cache()
    return nbytes * reps / max(el, 1e-9) / 1e9


def worth_it(gbps: float, n_weights: float, tokens_per_step: int, peak_tflops: float, mfu: float = 0.45) -> tuple[bool, float, float]:
    """(pair faster than one GPU, exchange s per step, compute s per step). Each step both replicas send their bf16
    gradients (2 bytes per weight) one way, on the compute stream; two GPUs win while the exchange takes less than one
    replica's compute (2 C > C + X), with a margin for the threads' rendezvous."""
    x = 2.0 * n_weights / (gbps * 1e9)
    c = 6.0 * n_weights * tokens_per_step / (mfu * peak_tflops * 1e12)
    return x < 0.6 * c, x, c


def wanted(log=print, n_weights: float | None = None, tokens_per_step: int = 4096) -> bool:
    """Two GPUs with room for a full replica each and a link fast enough for the per-step gradient exchange, unless
    SN56_PAIR=0 (off) or SN56_PAIR=force (skip the link check)."""
    # Off by default: measured on 2x H100 (rental 2, e_rep2), real pair mode moved 13 GB per step through 224 per-layer
    # host rendezvous (373 ms host time per step) and trained slower in total than one GPU (~6.1k vs ~8.2k tok/s on the
    # 8B). Rental 1's "pair" numbers were single-GPU: the replica had crashed early on the FX race. SN56_PAIR=1 to use it.
    mode = os.environ.get("SN56_PAIR", "0")
    if mode not in ("1", "force") or not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    mem = [torch.cuda.get_device_properties(i).total_memory for i in range(2)]
    if min(mem) < 70 * 2**30:
        log("second GPU too small for a replica; one GPU")
        return False
    if mode == "force" or n_weights is None:
        return True
    try:
        from quantkit_p45.mfu import peak_tflops

        bw = link_gbps()
        good, x, c = worth_it(bw, n_weights, tokens_per_step, peak_tflops(torch.device("cuda:0")) or 989.0)
    except Exception as e:  # noqa: BLE001 - a failed probe means one GPU, never a failed task
        log(f"GPU link probe failed ({e}); one GPU")
        return False
    p2p = torch.cuda.can_device_access_peer(0, 1)
    log(f"GPU 0 -> 1: {bw:.0f} GB/s (peer access {p2p}); gradient exchange ~{x * 1e3:.0f} ms vs ~{c * 1e3:.0f} ms compute per step"
        + ("" if good else ": too slow, one GPU"))
    return good


def tensors_of(module):
    """Every tensor a module owns: parameters, buffers and plain tensor attributes (InplaceLinear.col, table masks)."""
    out = {}
    for n, p in module._parameters.items():
        if p is not None:
            out[n] = p
    for n, b in module._buffers.items():
        if b is not None:
            out[n] = b
    for n, v in vars(module).items():
        if isinstance(v, torch.Tensor) and n not in out:
            out[n] = v
    return out


@torch.no_grad()
def copy_state(src, dst) -> int:
    """Make dst (same module structure, other device) hold exactly src's tensors. Returns the number of bytes copied."""
    ms, md = dict(src.named_modules()), dict(dst.named_modules())
    if set(ms) != set(md):
        raise ValueError(f"replica structure differs: {sorted(set(ms) ^ set(md))[:4]}")
    n = 0
    for name, a in ms.items():
        ta, tb = tensors_of(a), tensors_of(md[name])
        if set(ta) != set(tb):
            raise ValueError(f"{name}: tensors differ {sorted(set(ta) ^ set(tb))}")
        for k, x in ta.items():
            y = tb[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"{name}.{k}: {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}")
            y.copy_(x)
            n += x.numel() * x.element_size()
    if dst_device(dst).type == "cuda":
        torch.cuda.synchronize(dst_device(dst))
    return n


def dst_device(model) -> torch.device:
    return next(model.parameters()).device


def same_state(a, b) -> bool:
    """Every tensor equal (tests and the start check)."""
    ma, mb = dict(a.named_modules()), dict(b.named_modules())
    for name, m in ma.items():
        ta, tb = tensors_of(m), tensors_of(mb[name])
        for k, x in ta.items():
            if x.numel() and not torch.equal(x.cpu(), tb[k].cpu()):
                return False
    return True


class Replica:
    """The second GPU's copy: loaded and given its teacher states in a thread while replica 0 prepares, then mirrored."""

    def __init__(self, load, fill, dev: torch.device, log=print):
        """fill(model, stop) -> (cache, examples); stop is set when replica 0 is ready for the mirror."""
        self.dev, self.log, self.err = dev, log, None
        self.model = self.cache = self.examples = self.head = None
        self.stop = threading.Event()

        def run():
            try:
                if dev.type == "cuda":
                    torch.cuda.set_device(dev)
                self.model = load(dev)
                for p in self.model.parameters():
                    p.requires_grad_(False)
                self.head = self.model.lm_head.weight.detach().clone()
                self.cache, self.examples = fill(self.model, self.stop)
            except BaseException as e:  # noqa: BLE001 - reported to the caller, which then trains on one GPU
                self.err = e

        self.thread = threading.Thread(target=run, name="replica-1", daemon=True)
        self.thread.start()

    def ready(self, timeout: float) -> bool:
        self.stop.set()
        self.thread.join(timeout)
        if self.thread.is_alive():
            self.err = TimeoutError("replica not ready")
        if self.err is not None:
            self.log(f"second GPU unavailable ({type(self.err).__name__}: {self.err}); one GPU")
            return False
        return True

    def free(self) -> None:
        self.model = self.cache = self.examples = self.head = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def train_both(train_fn, a_args: dict, b_args: dict, pair: Pair, log=print):
    """Run train_fn(**a_args, pair=(pair, 0)) here and train_fn(**b_args, pair=(pair, 1)) on a second thread.
    Returns replica 0's result. A failure on replica 1 leaves replica 0 training alone."""
    box = {}

    def second():
        try:
            if b_args["clock"].dev.type == "cuda":
                torch.cuda.set_device(b_args["clock"].dev)
            box["steps"] = train_fn(**b_args, pair=(pair, 1))
        except BaseException as e:  # noqa: BLE001
            box["err"] = e
            pair.abort(f"replica 1 failed: {type(e).__name__}: {e}")

    th = threading.Thread(target=second, name="train-1", daemon=True)
    th.start()
    try:
        steps = train_fn(**a_args, pair=(pair, 0))
    finally:
        pair.abort("replica 0 done")  # releases replica 1 if it still waits
        th.join(120)
    if "err" in box:
        log(f"second GPU stopped: {box['err']}")
    elif pair.reason and pair.reason != "replica 0 done":
        log(f"second GPU stopped: {pair.reason}")
    gb = pair.bytes / 2**30
    log(f"two GPUs: {pair.exchanges} gradient exchanges, {gb:.0f} GB, {pair.wait_s:.0f} s waiting on the other GPU")
    return steps
