import os
import threading
import time
import torch

class Pair:

    def __init__(self, timeout: float=600.0):
        self.cv = threading.Condition()
        self.posts: dict = {}
        self.copied: dict = {}
        self.aborted = False
        self.reason = ''
        self.timeout = timeout
        self.wait_s = 0.0
        self.exchanges = 0
        self.bytes = 0
        self.sides: dict = {}
        self.overlap = os.environ.get('SN56_PAIR_OVERLAP', '0') == '1'

    def abort(self, reason: str='') -> None:
        with self.cv:
            if not self.aborted:
                self.aborted, self.reason = (True, reason)
            self.cv.notify_all()

    def _meet(self, store: dict, key, rank: int, value):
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
                    self.aborted, self.reason = (True, f'no answer for {key} in {self.timeout:.0f} s')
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
        other = self._meet(self.posts, key, rank, own)
        if rank == 0:
            return own
        return other

    def avg_(self, key, rank: int, t: torch.Tensor) -> bool:
        other = self._meet(self.posts, key, rank, t)
        if other is None:
            return False
        o = other.to(t.device, copy=True)
        if self._meet(self.copied, key, rank, True) is None:
            return False
        t.add_(o).mul_(0.5)
        if rank == 0:
            self.exchanges += 1
            self.bytes += t.numel() * t.element_size()
        return True

class _Done:
    pass
DONE = _Done()

def _side(pair, dev):
    with pair.cv:
        st = pair.sides.get(dev)
        if st is None:
            st = pair.sides[dev] = torch.cuda.Stream(device=dev)
        return st

def start_avg(pair, key, rank: int, t: torch.Tensor):
    ready = None
    if t.is_cuda:
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(t.device))
    other = pair._meet(pair.posts, key, rank, (t, ready))
    if other is None:
        return None
    ot, oready = other
    if not t.is_cuda:
        return (key, t, ot.to(t.device, copy=True), None)
    s_src, s_dst = (_side(pair, ot.device), _side(pair, t.device))
    with torch.cuda.stream(s_src), torch.cuda.stream(s_dst):
        s_src.wait_event(oready)
        o = ot.to(t.device, non_blocking=True)
    copied = torch.cuda.Event()
    copied.record(s_dst)
    return (key, t, o, copied)

def finish_avg(pair, h, rank: int) -> bool:
    key, t, o, copied = h
    peer = pair._meet(pair.copied, key, rank, copied if copied is not None else DONE)
    if peer is None:
        return False
    if t.is_cuda:
        cs = torch.cuda.current_stream(t.device)
        cs.wait_event(copied)
        cs.wait_event(peer)
        o.record_stream(cs)
    t.add_(o).mul_(0.5)
    if rank == 0:
        pair.exchanges += 1
        pair.bytes += t.numel() * t.element_size()
    return True

def link_gbps(nbytes: int=512 << 20, reps: int=6) -> float:
    a = torch.empty(nbytes, dtype=torch.uint8, device='cuda:0')
    b = torch.empty(nbytes, dtype=torch.uint8, device='cuda:1')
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
    return nbytes * reps / max(el, 1e-09) / 1000000000.0

def worth_it(gbps: float, n_weights: float, tokens_per_step: int, peak_tflops: float, mfu: float=0.45) -> tuple[bool, float, float]:
    x = 2.0 * n_weights / (gbps * 1000000000.0)
    c = 6.0 * n_weights * tokens_per_step / (mfu * peak_tflops * 1000000000000.0)
    return (x < 0.6 * c, x, c)

def wanted(log=print, n_weights: float | None=None, tokens_per_step: int=4096) -> bool:
    mode = os.environ.get('SN56_PAIR', '0')
    if mode not in ('1', 'force') or not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    mem = [torch.cuda.get_device_properties(i).total_memory for i in range(2)]
    if min(mem) < 70 * 2 ** 30:
        log('second GPU too small for a replica; one GPU')
        return False
    if mode == 'force' or n_weights is None:
        return True
    try:
        from quantkit_r3.mfu import peak_tflops
        bw = link_gbps()
        good, x, c = worth_it(bw, n_weights, tokens_per_step, peak_tflops(torch.device('cuda:0')) or 989.0)
    except Exception as e:
        log(f'GPU link probe failed ({e}); one GPU')
        return False
    p2p = torch.cuda.can_device_access_peer(0, 1)
    log(f'GPU 0 -> 1: {bw:.0f} GB/s (peer access {p2p}); gradient exchange ~{x * 1000.0:.0f} ms vs ~{c * 1000.0:.0f} ms compute per step' + ('' if good else ': too slow, one GPU'))
    return good

def tensors_of(module):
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
    ms, md = (dict(src.named_modules()), dict(dst.named_modules()))
    if set(ms) != set(md):
        raise ValueError(f'replica structure differs: {sorted(set(ms) ^ set(md))[:4]}')
    n = 0
    for name, a in ms.items():
        ta, tb = (tensors_of(a), tensors_of(md[name]))
        if set(ta) != set(tb):
            raise ValueError(f'{name}: tensors differ {sorted(set(ta) ^ set(tb))}')
        for k, x in ta.items():
            y = tb[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f'{name}.{k}: {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}')
            y.copy_(x)
            n += x.numel() * x.element_size()
    if dst_device(dst).type == 'cuda':
        torch.cuda.synchronize(dst_device(dst))
    return n

def dst_device(model) -> torch.device:
    return next(model.parameters()).device

def same_state(a, b) -> bool:
    ma, mb = (dict(a.named_modules()), dict(b.named_modules()))
    for name, m in ma.items():
        ta, tb = (tensors_of(m), tensors_of(mb[name]))
        for k, x in ta.items():
            if x.numel() and (not torch.equal(x.cpu(), tb[k].cpu())):
                return False
    return True

class Replica:

    def __init__(self, load, fill, dev: torch.device, log=print):
        self.dev, self.log, self.err = (dev, log, None)
        self.model = self.cache = self.examples = self.head = None
        self.stop = threading.Event()

        def run():
            try:
                if dev.type == 'cuda':
                    torch.cuda.set_device(dev)
                self.model = load(dev)
                for p in self.model.parameters():
                    p.requires_grad_(False)
                self.head = self.model.lm_head.weight.detach().clone()
                self.cache, self.examples = fill(self.model, self.stop)
            except BaseException as e:
                self.err = e
        self.thread = threading.Thread(target=run, name='replica-1', daemon=True)
        self.thread.start()

    def ready(self, timeout: float) -> bool:
        self.stop.set()
        self.thread.join(timeout)
        if self.thread.is_alive():
            self.err = TimeoutError('replica not ready')
        if self.err is not None:
            self.log(f'second GPU unavailable ({type(self.err).__name__}: {self.err}); one GPU')
            return False
        return True

    def free(self) -> None:
        self.model = self.cache = self.examples = self.head = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def train_both(train_fn, a_args: dict, b_args: dict, pair: Pair, log=print):
    box = {}

    def second():
        try:
            if b_args['clock'].dev.type == 'cuda':
                torch.cuda.set_device(b_args['clock'].dev)
            box['steps'] = train_fn(**b_args, pair=(pair, 1))
        except BaseException as e:
            box['err'] = e
            pair.abort(f'replica 1 failed: {type(e).__name__}: {e}')
    th = threading.Thread(target=second, name='train-1', daemon=True)
    th.start()
    try:
        steps = train_fn(**a_args, pair=(pair, 0))
    finally:
        pair.abort('replica 0 done')
        th.join(120)
    if 'err' in box:
        log(f"second GPU stopped: {box['err']}")
    elif pair.reason and pair.reason != 'replica 0 done':
        log(f'second GPU stopped: {pair.reason}')
    gb = pair.bytes / 2 ** 30
    log(f'two GPUs: {pair.exchanges} gradient exchanges, {gb:.0f} GB, {pair.wait_s:.0f} s waiting on the other GPU')
    return steps
