import copy
import os
import pickle
import time
import torch
import torch.distributed as dist
from quantkit_r3 import ddp

def wanted(cuda: bool) -> bool:
    if os.environ.get('SEP_R3_DDP', '0') != '1':
        return False
    if cuda:
        return torch.cuda.device_count() >= 2
    return os.environ.get('SEP_R3_DDP_CPU', '0') == '1'

class FlatPair(ddp.DistPair):
    flat = True

    def avg_flat_(self, key, rank: int, ts) -> bool:
        if self.aborted:
            return False
        flat = torch.cat([t.reshape(-1).float() for t in ts])
        dist.all_reduce(flat)
        flat.mul_(0.5)
        torch._foreach_copy_(list(ts), [v.view(t.shape) for v, t in zip(flat.split([t.numel() for t in ts]), ts)])
        if rank == 0:
            self.exchanges += 1
            self.bytes += flat.numel() * 4
        return True

@torch.no_grad()
def steps_checksum(ql) -> float:
    acc = None
    for k, q in enumerate(ql.values(), 1):
        s = k * q.scale.detach().sum(dtype=torch.float64)
        if getattr(q, 'lat_on', False):
            s = s + k * 0.001 * q.u.sum(dtype=torch.float64)
        acc = s if acc is None else acc + s
    return float(acc) if acc is not None else 0.0

def check_identical(ql, log, who: str='') -> bool:
    dev = next(iter(ql.values())).scale.device
    ok = ddp.same_number(steps_checksum(ql), dev)
    log(f'sep R3 DDP{who}: replicas identical after training: yes' if ok else f"sep R3 DDP{who}: REPLICAS DIFFER after training (rank 0's state is published)")
    return ok

def build_steps(student, layers) -> dict:
    from types import SimpleNamespace
    from quantkit_r3 import sep
    mods = dict(student.named_modules())
    ql = {}
    for n, o, i in layers:
        path = n[:-len('.weight')]
        parent, leaf = path.rsplit('.', 1)
        old = mods[path]
        lin = SimpleNamespace(weight=old.p2, bias=old.bias) if isinstance(old, sep.SepLinear) else old
        q = sep.SepLinear(lin, torch.zeros(o, i, dtype=torch.int16), torch.ones(o), torch.ones(i))
        setattr(mods[parent], leaf, q)
        ql[n] = q
    return ql

def fingerprint(examples) -> tuple:
    return (len(examples), sum((len(e[0]) for e in examples)))

def split(examples, rank: int):
    return examples[rank::2]

def _log1(s: str) -> None:
    print(f"[quantkit_r3 {time.strftime('%H:%M:%S')}] GPU 1 {s}", flush=True)

def rank1_main(task, seed: int, work_dir: str, cpu: bool) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from quantkit_r3.data import supervised_examples
    ddp.die_with_parent()
    log = _log1
    if not cpu:
        torch.cuda.set_device(1)
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)

    def load():
        m = AutoModelForCausalLM.from_pretrained(str(task.model_dir), dtype=torch.bfloat16, device_map=None if cpu else {'': 1}).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        if cpu:
            m._no_layer_compile = True
        return m
    teacher, student = (load(), load())
    log(f'sep R3 DDP rank 1 loaded: {len(examples)} rows')
    code = 0
    try:
        follow(work_dir, teacher, student, examples, log, fast_exit=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 3
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)

def _wait_cmd(wd, k: int, wait_s: float):
    t0 = time.time()
    f = wd / f'seg{k}.pkl'
    while True:
        if f.exists():
            time.sleep(0.05)
            return pickle.loads(f.read_bytes())
        if (wd / 'stop').exists() or (wd / 'alone').exists() or time.time() - t0 > wait_s:
            return None
        time.sleep(0.1)

def _write_budget(wd) -> None:
    try:
        from quantkit_r3.mfu import write_rows
        write_rows(str(wd / 'rank1_budget.json'))
    except Exception:
        pass

def _apply_recipe(rc) -> None:
    from quantkit_r3 import sep
    os.environ.update(rc['env'])
    sep.MULT_LIMIT = tuple(rc['mult_limit'])
    sep.SepLinear.fp8_mode = rc['fp8_mode']
    sep.SepLinear.fast = rc['fast']

def _wait_gen(wd, teacher, examples, log) -> list:
    from quantkit_r3 import sep_gen
    if not sep_gen.gen_on():
        return []
    if os.environ.get('SN56_AB_SAVE_DIR', ''):
        log('sep R3 gen (rank 1): off in a dev/ab saving run')
        return []
    own = examples if os.environ.get('SEP_R3_DDP_SAME_DATA', '0') == '1' else split(examples, 1)
    done = lambda: any(((wd / f).exists() for f in ('recipe.pkl', 'alone', 'stop')))
    return sep_gen.sample_rows(teacher, own, sep_gen.gen_seconds_rank1(), int(os.environ.get('SN56_SEED', '0')) + 1, log=log, stop=done, who=' (rank 1)')

def follow(work_dir: str, teacher, student, examples, log, wait_s: float=4 * 3600.0, fast_exit: bool=False):
    from pathlib import Path
    wd = Path(work_dir)
    (wd / 'ready').write_text('ready')
    t0 = time.time()
    gen_rows = _wait_gen(wd, teacher, examples, log)
    while not (wd / 'recipe.pkl').exists():
        if (wd / 'alone').exists() or time.time() - t0 > wait_s:
            log('sep R3 DDP: rank 0 goes on alone; rank 1 stops')
            return None
        time.sleep(0.5)
    time.sleep(0.2)
    rc = pickle.loads((wd / 'recipe.pkl').read_bytes())
    _apply_recipe(rc)
    from quantkit_r3.qat import TeacherCache, train
    ddp.init(1, rc['init_file'], rc['backend'], rc['timeout_s'])
    steps = None
    try:
        dev = next(student.parameters()).device
        ql = build_steps(student, rc['layers'])
        if rc.get('latent'):
            from quantkit_r3 import sep_latent
            sep_latent.enable_names(ql, rc['latent'])
        ddp.apply_setup(student, rc['setup'])
        ddp.handshake(student, 1)
        ddp.handshake(teacher, 1)
        fp = fingerprint(examples)
        if fp != tuple(rc['fingerprint']):
            log(f"sep R3 DDP rank 1: training rows differ from rank 0's ({fp} vs {tuple(rc['fingerprint'])}); training on its own")
        ex = examples if rc.get('same_data') else split(examples, 1)
        from quantkit_r3 import sep_gen
        ex = sep_gen.r3_rows(ex, gen_rows, int(os.environ.get('SN56_SEED', '0')) + 1)
        if ex is not examples and (gen_rows or sep_gen.train_frac() < 1.0):
            log(f'sep R3 rows (rank 1): {len(ex)} ({len(gen_rows)} teacher rows + a share {sep_gen.train_frac():g} of its real rows)')
        hooks, sd = (None, os.environ.get('SN56_AB_SAVE_DIR', ''))
        if sd or rc.get('resume1'):
            from quantkit_r3 import ab_ckpt
            hooks = dict(save=(lambda st: ab_ckpt.save_rank1(sd, st, log, rc.get('ab_phase', 0))) if sd else None, want=False)
            if rc.get('resume1'):
                hooks['resume'] = dict(ab_ckpt.load_state(rc['resume1']), frac=rc['lag_prev'])
        cache = TeacherCache(rc['cache_gb'], record=bool(sd))
        seg = 0
        while True:
            cfg = rc['cfg']
            cfg.seed = cfg.seed + (0 if rc.get('same_data') else 7919)
            cfg.watch_every = 0.0
            pr = FlatPair(device=dev)
            log(f"sep R3 DDP rank 1 ready{(f' (segment {seg})' if seg else '')}: {len(ql)} matrices, {len(ex)} rows of its own")
            steps = train(student, teacher, ql, ex, cfg, log=log, cache=cache, pair=(pr, 1), hooks=hooks)
            log(f'sep R3 DDP rank 1 done: {steps} steps; waited {pr.wait_s:.1f} s on the progress broadcast')
            _write_budget(wd)
            if pr.aborted:
                break
            check_identical(ql, log, ' rank 1')
            if rc.get('dump'):
                torch.save({n: q.scale.detach().cpu() for n, q in ql.items()}, rc['dump'])
                if rc.get('latent'):
                    torch.save({n: q.cur_p2().cpu() for n, q in ql.items() if q.lat_on}, rc['dump'] + '.codes')
            seg += 1
            t_w = time.time()
            nxt = _wait_cmd(wd, seg, max(1800.0, float(rc['timeout_s'])))
            if nxt is None:
                log('sep R3 DDP rank 1: stop')
                break
            rc = dict(rc, **nxt)
            _apply_recipe(rc)
            del ql
            ql = build_steps(student, rc['layers'])
            if rc.get('latent'):
                from quantkit_r3 import sep_latent
                sep_latent.enable_names(ql, rc['latent'])
            ddp.apply_setup(student, rc['setup'])
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
            ddp.handshake(student, 1)
            log(f'sep R3 DDP rank 1: segment {seg}: the re-rounded student from rank 0 and checked ({time.time() - t_w:.0f} s since the last segment)')
        return steps
    finally:
        if not fast_exit:
            ddp.done()

def start(task, seed: int, work_dir: str, cpu: bool, log):
    try:
        second = ddp.Second(rank1_main, (task, seed, work_dir, cpu), work_dir, log)
        try:
            os.remove(os.path.join(work_dir, 'rank1_budget.json'))
        except FileNotFoundError:
            pass
        os.environ['SN56_RANK1_BUDGET'] = os.path.join(work_dir, 'rank1_budget.json')
        return second
    except Exception as e:
        log(f'sep R3 DDP: SECOND GPU NOT USED: could not start the rank-1 process ({type(e).__name__}: {e})')
        return None

def _unshare(ql) -> None:
    seen = set()
    for q in ql.values():
        for k in ('a', 'b'):
            t = getattr(q, k)
            if id(t) in seen:
                setattr(q, k, t.clone())
            seen.add(id(getattr(q, k)))

def latent_names(ql) -> list:
    return [n for n, q in ql.items() if getattr(q, 'lat_on', False)]

def close_s() -> float:
    return float(os.environ.get('SEP_R3_DDP_CLOSE_S', '15'))

def alive(second) -> bool:
    return second is not None and second.joined and (not second.lost) and second.proc.is_alive() and (getattr(second, 'pr', None) is not None) and (not second.pr.aborted)

def next_segment(second, student, ql, cfg, log, extra: dict | None=None):
    from quantkit_r3 import sep
    if not alive(second):
        return None
    t0 = time.time()
    layers = [(n, q.out_features, q.in_features) for n, q in ql.items()]
    _unshare(ql)
    second.seg += 1
    rc = dict(layers=layers, cfg=copy.deepcopy(cfg), setup=ddp.model_setup(student), env=dict(os.environ), mult_limit=tuple(sep.MULT_LIMIT), fp8_mode=sep.SepLinear.fp8_mode, fast=sep.SepLinear.fast, same_data=second.same_data, dump=second.dump, latent=latent_names(ql), **extra or {})
    try:
        second._send(f'seg{second.seg}.pkl', rc)
        ddp.handshake(student, 0)
    except Exception as e:
        second.give_up(f'restart hand-over failed ({type(e).__name__}: {e})')
        return None
    pr = FlatPair(device=next(student.parameters()).device)
    second.pr = pr
    second.layers = layers
    log(f'sep R3 DDP: segment {second.seg}: the re-rounded student on rank 1 and checked ({time.time() - t0:.0f} s); both GPUs train the restart')
    return pr

def finish(second, log) -> None:
    if second is None:
        return
    t0 = time.time()
    try:
        with open(os.path.join(second.work_dir, 'stop'), 'w') as f:
            f.write('stop')
    except OSError:
        pass
    second.close(close_s())
    log(f'sep R3 DDP: rank-1 process closed in {time.time() - t0:.1f} s')

def join(second, student, teacher, ql, examples, cfg, cache_gb: float, log, ready_s: float, timeout_s: float=3600.0, same_data: bool=False, dump: str='', extra: dict | None=None):
    from quantkit_r3 import sep
    if second is None or not second.ready(ready_s):
        return None
    dev = next(student.parameters()).device
    backend = 'nccl' if dev.type == 'cuda' else 'gloo'
    rc = dict(layers=[(n, q.out_features, q.in_features) for n, q in ql.items()], cfg=copy.deepcopy(cfg), setup=ddp.model_setup(student), env=dict(os.environ), mult_limit=tuple(sep.MULT_LIMIT), fp8_mode=sep.SepLinear.fp8_mode, fast=sep.SepLinear.fast, cache_gb=cache_gb, fingerprint=fingerprint(examples), same_data=same_data, dump=dump, backend=backend, init_file=os.path.join(second.work_dir, 'init'), timeout_s=timeout_s, latent=latent_names(ql), **extra or {})
    _unshare(ql)
    second.layers, second.seg, second.same_data, second.dump = (rc['layers'], 0, same_data, dump)
    second._send('recipe.pkl', rc)
    n_threads = torch.get_num_threads()
    try:
        ddp.init(0, rc['init_file'], backend, timeout_s)
        torch.set_num_threads(n_threads)
        second.joined = True
        t0 = time.time()
        ddp.handshake(student, 0)
        ddp.handshake(teacher, 0)
        log(f'sep R3 DDP: both models on rank 1 and checked ({time.time() - t0:.0f} s)')
    except Exception as e:
        torch.set_num_threads(n_threads)
        second.give_up(f'hand-over failed ({type(e).__name__}: {e})')
        return None
    pr = FlatPair(device=dev)
    second.pr = pr
    second._watch()
    return pr

def rest_cfg(cfg, t0: float, left: float):
    import math
    frac = min(1.0, (time.time() - t0) / cfg.seconds)
    c2 = copy.copy(cfg)
    c2.history = []
    if frac > cfg.warmup:
        mult = cfg.floor + (1 - cfg.floor) * 0.5 * (1 + math.cos(math.pi * (frac - cfg.warmup) / (1 - cfg.warmup)))
        c2.lr, c2.warmup = (cfg.lr * mult, 0.0)
    c2.seconds = left
    return c2

def train_two(second, pr, train_fn, cfg, ql, log, seconds_left, keep: bool=False, on_alone=None):
    if pr is None:
        if second is not None:
            second.close(10.0)
        return train_fn(cfg, None)
    t0 = time.time()

    def go_alone(reason):
        second.lost = second.lost or reason
        log(f'sep R3 DDP: SECOND GPU LOST mid-training ({second.lost}); rank 0 trains on ONE GPU for the time left')
        try:
            second.close(10.0)
        except Exception:
            pass
        if on_alone is not None:
            on_alone(second.lost)
        left = seconds_left()
        if left < 30:
            return None
        return train_fn(rest_cfg(cfg, t0, left), None)
    kill_at = float(os.environ.get('SEP_R3_DDP_TEST_KILL_AT', '0'))
    if kill_at > 0:
        import threading
        threading.Timer(kill_at, lambda: (log(f'test: killing rank 1 after {kill_at:.0f} s'), second.proc.kill())).start()
    closing = True
    try:
        failed = None
        try:
            steps = train_fn(cfg, (pr, 0))
        except Exception as e:
            failed = f'{type(e).__name__}: {e}'
            pr.abort(failed)
            ddp.abort_group()
        if failed is not None:
            return go_alone(failed)
        if pr.aborted:
            return go_alone(pr.reason or 'aborted')
        try:
            check_identical(ql, log)
        except Exception as e:
            log(f'sep R3 DDP: replica check skipped ({type(e).__name__})')
        log(f"sep R3 DDP: {pr.exchanges} gradient exchanges, {pr.bytes / 2 ** 30:.2f} GiB (each step averaged one micro-batch per GPU: rank 0's qat token count x 2)")
        if keep and alive(second):
            closing = False
        return steps
    finally:
        if closing:
            finish(second, log)
