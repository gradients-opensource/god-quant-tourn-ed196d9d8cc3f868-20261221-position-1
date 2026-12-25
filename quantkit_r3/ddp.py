import os
import torch
import torch.distributed as dist

class _NoEvent:

    def record(self):
        pass

    def synchronize(self):
        pass

class DistPair:
    overlap = True

    def __init__(self, device=None):
        self.rank = dist.get_rank()
        self.dev = torch.device(device) if device is not None else torch.device('cuda', torch.cuda.current_device()) if torch.cuda.is_available() else torch.device('cpu')
        self.aborted, self.reason = (False, '')
        self.exchanges = self.bytes = 0
        self.wait_s = 0.0
        self._buf = torch.zeros(1, dtype=torch.float64, device=self.dev)
        self.calls = 0
        self.lag = os.environ.get('SN56_DDP_LAG', '1' if self.dev.type == 'cuda' else '0') == '1'
        self._prev = 0.0
        if self.lag:
            cuda = self.dev.type == 'cuda'
            self._pin = [torch.zeros(1, dtype=torch.float64, pin_memory=cuda) for _ in range(2)]
            self._ev = [torch.cuda.Event() if cuda else _NoEvent() for _ in range(2)]

    def reset_lag(self) -> None:
        self._prev, self.calls = (0.0, 0)

    def abort(self, reason: str='') -> None:
        if not self.aborted:
            self.aborted, self.reason = (True, reason)

    def avg_(self, key, rank: int, t: torch.Tensor) -> bool:
        if self.aborted:
            return False
        dist.all_reduce(t)
        t.mul_(0.5)
        if rank == 0:
            self.exchanges += 1
            self.bytes += t.numel() * t.element_size()
        return True

    def start_avg(self, key, rank: int, t: torch.Tensor):
        if self.aborted:
            return None
        return (t, dist.all_reduce(t, async_op=True))
    summed = True

    def finish_avg(self, h, rank: int) -> bool:
        t, work = h
        work.wait()
        if not self.summed:
            t.mul_(0.5)
        if rank == 0:
            self.exchanges += 1
            self.bytes += t.numel() * t.element_size()
        return True

    def value(self, key, rank: int, own):
        import time as _t
        if self.aborted:
            return None
        if rank == 0:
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
        prev, self._prev = (self._prev, float(own))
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
    n = max(1, torch.get_num_threads() // 2)
    torch.set_num_threads(n)
    return n

def init(rank: int, init_file: str, backend: str | None=None, timeout_s: float=1800.0) -> None:
    import datetime
    split_threads()
    backend = backend or ('nccl' if torch.cuda.is_available() else 'gloo')
    dist.init_process_group(backend, init_method=f'file://{init_file}', rank=rank, world_size=2, timeout=datetime.timedelta(seconds=timeout_s))

def done() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()

def _to(x, dev):
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, (list, tuple)):
        return type(x)((_to(v, dev) for v in x))
    if isinstance(x, dict):
        return {k: _to(v, dev) for k, v in x.items()}
    return x

def _ordered(model):
    from quantkit_r3.pair import tensors_of
    for name, mod in sorted(model.named_modules(), key=lambda kv: kv[0]):
        for k, t in sorted(tensors_of(mod).items(), key=lambda kv: kv[0]):
            yield (f'{name}.{k}', t)

def structure_key(model) -> float:
    import zlib
    h = 0
    for n, t in _ordered(model):
        h = zlib.crc32(f'{n}{tuple(t.shape)}{t.dtype}'.encode(), h)
    return float(h)
_WIRE = (torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int32, torch.int64, torch.int8, torch.uint8)

@torch.no_grad()
def broadcast_module(model) -> float:
    dev = next(model.parameters()).device
    nccl = dist.get_backend() == 'nccl'
    acc = torch.zeros((), dtype=torch.float64, device=dev)
    seen = set()
    for _, t in _ordered(model):
        if not t.numel() or id(t) in seen:
            continue
        seen.add(id(t))
        x = t.data if isinstance(t, torch.nn.Parameter) else t
        direct = x.dtype in _WIRE and x.is_contiguous() and (not nccl or x.device.type == 'cuda')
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
    a = torch.tensor([value], dtype=torch.float64, device=device)
    b = a.clone()
    dist.broadcast(b, src=0)
    ok = (a == b).double()
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return bool(ok.item() == 1.0)

@torch.no_grad()
def layers_checksum(ql) -> float:
    dev = next(iter(ql.values())).X.device
    acc = torch.zeros((), dtype=torch.float64, device=dev)
    for k, q in enumerate(ql.values(), 1):
        for t in (q.X, q.m, q.v, q.scale, q.sm, q.sv, q.weight):
            acc += k * t.sum(dtype=torch.float64)
    return float(acc)

def check_identical(ql, log) -> bool:
    dev = next(iter(ql.values())).X.device
    ok = same_number(layers_checksum(ql), dev)
    log('replicas identical after training: yes' if ok else "REPLICAS DIFFER after training (rank 0's state is published)")
    return ok

def layer_recipe(ql) -> dict:
    out = {}
    for n, q in ql.items():
        o, G, _ = q.X.shape
        out[n] = dict(o=o, i=q.in_features, G=G, bits=q.bits, group=q.group, lo=q.lo, hi=q.hi, unit=q.unit, use_compile=q.use_compile, col=None if q.col.numel() == 1 else q.col.detach().cpu(), latent=q.latent_init, lattice=getattr(q, 'lattice', None))
    return out

def build_layers(model, recipe: dict, clock) -> dict:
    import math
    from quantkit_r3.inplace import InplaceLinear, wrap_inplace
    from quantkit_r3.quant import GroupQuant
    ql = {}
    for n, r in recipe.items():
        g = GroupQuant(torch.zeros(r['o'], r['i'], dtype=torch.int8), torch.ones(r['o'], r['G'], dtype=torch.bfloat16), torch.zeros(r['o'], r['G'], dtype=torch.int8), r['bits'], r['group'])
        ql.update(wrap_inplace(model, {n: g}, lambda l, g_, r=r: InplaceLinear(l, g_, r['lo'], r['hi'], clock, col=r['col'], unit_bits=int(round(-math.log2(r['unit']))), use_compile=r['use_compile'], latent=r['latent'])))
        if r.get('lattice'):
            ql[n].lattice = r['lattice']
    return ql

def model_setup(model) -> dict:
    layers = model.model.layers
    return dict(compiled=bool(getattr(model, '_layers_compiled', False)), no_compile=bool(getattr(model, '_no_layer_compile', False)), ckpt=[bool(getattr(l, 'gradient_checkpointing', False)) for l in layers])

def apply_setup(model, setup: dict) -> None:
    from quantkit_r3.qat import compile_layers, uncompile_layers
    if setup['no_compile']:
        uncompile_layers(model)
    elif setup['compiled']:
        compile_layers(model)
    if any(setup['ckpt']) and (not getattr(model, '_ckpt_on', False)):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.config.use_cache = False
        model._ckpt_on = True
    for l, on in zip(model.model.layers, setup['ckpt']):
        if hasattr(l, 'gradient_checkpointing'):
            l.gradient_checkpointing = on

def handshake(model, rank: int) -> None:
    dev = next(model.parameters()).device
    if not same_number(structure_key(model), dev):
        raise RuntimeError('the two ranks built different structures')
    total = broadcast_module(model)
    if not same_number(total, dev):
        raise RuntimeError('rank 1 differs from rank 0 after the broadcast')

def die_with_parent() -> None:
    import signal
    import threading
    import time as _t
    ppid = os.getppid()
    try:
        import ctypes
        ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, int(signal.SIGKILL))
    except Exception:
        pass

    def watch():
        while True:
            if os.getppid() != ppid:
                os._exit(4)
            _t.sleep(1.0)
    threading.Thread(target=watch, name='sn56-parent-watch', daemon=True).start()

def block_samples(examples, seed: int, max_samples: int=2048, max_tokens: int=400000):
    import random as _r
    rng, out, tokens = (_r.Random(seed), [], 0)
    for k in rng.sample(range(len(examples)), len(examples)):
        if len(out) >= max_samples or tokens >= max_tokens:
            break
        out.append(torch.tensor([examples[k][0][:1024]]))
        tokens += out[-1].shape[1]
    return (out, tokens)

@torch.no_grad()
def broadcast_inits(inits: dict, names: list, specs: dict, dev) -> dict:
    from quantkit_r3.quant import GroupQuant
    out = {}
    for n in names:
        sp = specs[n]
        if dist.get_rank() == 0:
            g = inits[n]
            ts = [g.q.to(dev).contiguous(), g.scale.to(dev).contiguous(), (g.zero if g.zero is not None else torch.zeros(sp['scale'], dtype=torch.int8)).to(dev).contiguous()]
        else:
            ts = [torch.empty(sp['q'], dtype=torch.int8, device=dev), torch.empty(sp['scale'], dtype=getattr(torch, sp['scale_dtype']), device=dev), torch.empty(sp['scale'], dtype=torch.int8, device=dev)]
        if sp.get('col'):
            ts.append(inits[n].col.to(dev).float().contiguous() if dist.get_rank() == 0 else torch.empty(sp['col'], dtype=torch.float32, device=dev))
        for t in ts:
            raw = t.view(torch.uint8) if t.dtype not in _WIRE else t
            dist.broadcast(raw, src=0)
        out[n] = GroupQuant(ts[0], ts[1], ts[2] if sp['zero'] else None, sp['bits'], sp['group'])
        if sp.get('col'):
            out[n].col = ts[3]
    return out

def init_specs(inits: dict, names: list) -> dict:
    col = lambda g: tuple(g.col.shape) if getattr(g, 'col', None) is not None else None
    return {n: dict(q=tuple(inits[n].q.shape), scale=tuple(inits[n].scale.shape), scale_dtype=str(inits[n].scale.dtype).split('.')[-1], zero=inits[n].zero is not None, bits=inits[n].bits, group=inits[n].group_size, col=col(inits[n])) for n in names}

def follow(work_dir: str, model, examples, cache, head, log, backend=None, wait_s: float=4 * 3600.0):
    import pickle
    import time as _t
    from pathlib import Path
    from quantkit_r3.inplace import Clock
    from quantkit_r3.qat import train
    wd = Path(work_dir)
    (wd / 'ready').write_text('ready')
    t0 = _t.time()
    dev = next(model.parameters()).device
    joined = False
    while True:
        if (wd / 'block.pkl').exists() and (not joined):
            _t.sleep(0.2)
            br = pickle.loads((wd / 'block.pkl').read_bytes())
            init(1, br['init_file'], backend, br.get('timeout_s', 600.0))
            joined = True
            from quantkit_r3.blockwise import quantise_blocks
            inits = broadcast_inits({}, br['names'], br['specs'], dev)
            samples, tokens = block_samples(examples, br['seed'] + 1)
            log(f'rank 1 block-wise: {len(samples)} samples of its own, {tokens} tokens')
            bp = DistPair(device=dev)
            kw = dict(freeform=br['freeform'], lr_scale=br.get('lr_scale', 1e-05)) if br.get('freeform') else {}
            quantise_blocks(model, inits, samples, br['per'], batch=4, log=log, seed=br['seed'] + 1, pair=(bp, 1), **kw)
            log('rank 1 block-wise done')
            continue
        if (wd / 'ar.pkl').exists() and (not joined):
            _t.sleep(0.2)
            arr = pickle.loads((wd / 'ar.pkl').read_bytes())
            init(1, arr['init_file'], backend, arr.get('timeout_s', 600.0))
            joined = True
            from quantkit_r3 import autoround as ar
            inits = broadcast_inits({}, arr['names'], arr['specs'], dev)
            for p in model.parameters():
                p.requires_grad_(False)
            log(f'rank 1 autoround: {len(examples)} examples of its own')
            ar.autoround_blocks(model, inits, examples, arr['seconds'], log=lambda s: None, seed=arr['seed'] + 1, pair=(None, 1), **arr['knobs'])
            log('rank 1 autoround done')
            continue
        if (wd / 'recipe.pkl').exists():
            break
        if (wd / 'alone').exists() or _t.time() - t0 > wait_s:
            log('rank 0 goes on alone; rank 1 stops')
            return None
        _t.sleep(0.5)
    recipe = pickle.loads((wd / 'recipe.pkl').read_bytes())
    if not joined:
        init(1, recipe['init_file'], backend, recipe.get('timeout_s', 600.0))
    try:
        clock = Clock(accum=1, dev=dev)
        ql = build_layers(model, recipe['layers'], clock)
        tabs = []
        if recipe.get('tables'):
            fn, args, kw = recipe['tables']
            tabs = list(fn(model, *_to(args, dev), **_to(kw, dev)).values())
        apply_setup(model, recipe['setup'])
        handshake(model, 1)
        cfg = recipe['cfg']
        cfg.seed = cfg.seed + 7919
        cfg.watch_every = 0.0
        pr = DistPair(device=dev)
        clock.pair_with(pr, 1, ql)
        log(f'rank 1 ready: {len(ql)} layers, {len(examples)} examples of its own')
        steps = train(model, None, ql, examples, cfg, log=log, tables=tabs, cache=cache, clock=clock, teacher_head=head, pair=(pr, 1))
        log(f"rank 1 done: {steps} steps; waited {pr.wait_s:.1f} s on the progress broadcast ({('lagged' if pr.lag else 'per step')})")
        check_identical(ql, log)
        return steps
    finally:
        done()

def abort_group() -> None:
    from torch.distributed import distributed_c10d as c10d
    try:
        if hasattr(c10d, '_abort_process_group'):
            c10d._abort_process_group()
            return
    except Exception:
        pass
    try:
        dist.group.WORLD._get_backend(torch.device('cuda')).abort()
    except Exception:
        pass

class Second:

    def __init__(self, target, args, work_dir: str, log):
        import multiprocessing as mp
        os.makedirs(work_dir, exist_ok=True)
        stale = [f for f in os.listdir(work_dir) if f.startswith('seg') and f.endswith('.pkl')]
        for f in ('ready', 'recipe.pkl', 'alone', 'init', 'stop', *stale):
            try:
                os.remove(os.path.join(work_dir, f))
            except FileNotFoundError:
                pass
        self.work_dir, self.log, self.joined, self.lost = (work_dir, log, False, '')
        self.proc = mp.get_context('spawn').Process(target=target, args=args, daemon=True, name='sn56-rank1')
        self.proc.start()
        log(f'second GPU: rank-1 process {self.proc.pid} started')

    def ready(self, timeout_s: float) -> bool:
        import time as _t
        t0 = _t.time()
        while _t.time() - t0 < timeout_s:
            if os.path.exists(os.path.join(self.work_dir, 'ready')):
                return True
            if not self.proc.is_alive():
                self.give_up(f'rank-1 process died before it was ready (exit code {self.proc.exitcode})')
                return False
            _t.sleep(0.5)
        self.give_up(f'rank-1 process not ready after {timeout_s:.0f} s')
        return False

    def _send(self, name: str, obj: dict) -> None:
        import pickle
        tmp = os.path.join(self.work_dir, name + '.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump(obj, f)
        os.replace(tmp, os.path.join(self.work_dir, name))

    def start_block(self, names, specs, per: float, seed: int, backend=None, timeout_s: float=600.0, freeform=None, lr_scale=None):
        rec = dict(names=list(names), specs=specs, per=per, seed=seed, init_file=os.path.join(self.work_dir, 'init'), timeout_s=timeout_s, freeform=freeform, **{} if lr_scale is None else {'lr_scale': lr_scale})
        self._send('block.pkl', rec)
        try:
            init(0, rec['init_file'], backend, timeout_s)
            self.joined = True
        except Exception as e:
            self.give_up(f'block-wise hand-over failed ({type(e).__name__}: {e})')
            return None
        self.pr = DistPair(device=None)
        self._watch()
        return self.pr

    def start_ar(self, names, specs, seconds: float, seed: int, knobs: dict, backend=None, timeout_s: float=600.0):
        rec = dict(names=list(names), specs=specs, seconds=seconds, seed=seed, knobs=knobs, init_file=os.path.join(self.work_dir, 'init'), timeout_s=timeout_s)
        self._send('ar.pkl', rec)
        try:
            init(0, rec['init_file'], backend, timeout_s)
            self.joined = True
        except Exception as e:
            self.give_up(f'autoround hand-over failed ({type(e).__name__}: {e})')
            return None
        self.pr = DistPair(device=None)
        self._watch()
        return self.pr

    def join(self, recipe: dict, model, ql, backend=None, timeout_s: float=600.0):
        recipe = dict(recipe, init_file=os.path.join(self.work_dir, 'init'), timeout_s=timeout_s)
        self._send('recipe.pkl', recipe)
        try:
            if not self.joined:
                init(0, recipe['init_file'], backend, timeout_s)
                self.joined = True
            handshake(model, 0)
        except Exception as e:
            self.give_up(f'hand-over failed ({type(e).__name__}: {e})')
            return None
        dev = next(model.parameters()).device
        pr = DistPair(device=dev)
        ql_clock = next(iter(ql.values())).clock
        ql_clock.pair_with(pr, 0, ql)
        watching = getattr(self, 'pr', None) is not None
        self.pr = pr
        if not watching:
            self._watch()
        return pr

    def _watch(self) -> None:
        import threading
        import time as _t

        def run():
            while self.joined and (not self.lost):
                if not self.proc.is_alive():
                    if self.proc.exitcode == 0:
                        return
                    self.lost = f'rank-1 process died while training (exit code {self.proc.exitcode})'
                    self.log(f'SECOND GPU LOST: {self.lost}; rank 0 goes on alone')
                    self.pr.abort(self.lost)
                    abort_group()
                    return
                _t.sleep(0.5)
        threading.Thread(target=run, name='sn56-rank1-watch', daemon=True).start()

    def give_up(self, reason: str) -> None:
        self.lost = self.lost or reason
        self.log(f'SECOND GPU NOT USED: {reason}; training on ONE GPU')
        with open(os.path.join(self.work_dir, 'alone'), 'w') as f:
            f.write(reason)
        if self.joined:
            abort_group()
        self.close(10.0)

    def close(self, wait_s: float=120.0, *, group_finished: bool=False) -> None:
        self.joined = False
        cleaned = False
        if group_finished:
            # Both ranks have left the final checksum collective. Rank 1's finally block may
            # be waiting for our communicator teardown; joining it first prevents its budget
            # report from being written and ends in an unnecessary forced kill.
            try:
                done()
                cleaned = True
            except Exception:
                pass
        if self.proc.is_alive():
            self.proc.join(wait_s)
        if self.proc.is_alive():
            self.log('rank-1 process still running; killing it')
            self.proc.kill()
            self.proc.join(10)
        if not cleaned:
            try:
                done()
            except Exception:
                pass

@torch.no_grad()
def average_block_state(pr, rank: int, qs: dict, masters, norm_params, opt, key) -> bool:
    from quantkit_r3.inplace import V_MIN_LOG2, V_PER_OCTAVE
    for nx, q in enumerate(qs.values()):
        v = torch.where(q.v == 0, 0.0, torch.exp2(q.v.float() * (1.0 / V_PER_OCTAVE) + V_MIN_LOG2))
        parts = [q.X.float(), q.m.float(), v, q.sm.float(), q.sv.float(), q.scale.float()]
        flat = torch.cat([p.reshape(-1) for p in parts])
        if not pr.avg_((key, 'q', nx), rank, flat):
            return False
        out, a = ([], 0)
        for p in parts:
            out.append(flat[a:a + p.numel()].view(p.shape))
            a += p.numel()
        X, m, vn, sm, sv, sc = out
        q.X.copy_(X.round().clamp(-32767, 32767).to(torch.int16))
        q.m.copy_(m.to(q.m.dtype))
        q.v.copy_(torch.where(vn < 2.0 ** V_MIN_LOG2, 0.0, ((torch.log2(vn.clamp(min=2.0 ** V_MIN_LOG2)) - V_MIN_LOG2) * V_PER_OCTAVE).round().clamp(1, 255)).to(torch.uint8))
        q.sm.copy_(sm)
        q.sv.copy_(sv)
        q.scale.copy_(sc)
        q.requant()
    for i, (w, p) in enumerate(zip(masters, norm_params)):
        st = opt.state.get(w, {})
        parts = [w.data] + [st[k] for k in ('exp_avg', 'exp_avg_sq') if k in st]
        flat = torch.cat([t.reshape(-1).float() for t in parts])
        if not pr.avg_((key, 'n', i), rank, flat):
            return False
        a = 0
        for t in parts:
            t.copy_(flat[a:a + t.numel()].view(t.shape).to(t.dtype))
            a += t.numel()
        p.data.copy_(w.data.to(p.dtype))
    return True
