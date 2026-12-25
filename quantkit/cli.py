import os
import signal
import sys
import time
import traceback
from quantkit.manifest import ledger_stage, valid_output
from quantkit.task import FIXED_BIG_PARAMS, load_task
RELAUNCH_MIN_S = float(os.environ.get('SN56_RELAUNCH_MIN_S', '900'))
MAX_RELAUNCH = int(os.environ.get('SN56_MAX_RELAUNCH', '2'))
THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS')

def log(msg: str) -> None:
    print(f"[quantkit {time.strftime('%H:%M:%S')}] keeper: {msg}", flush=True)

def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None

def cpu_budget() -> tuple[int, str]:
    try:
        n = len(os.sched_getaffinity(0))
        why = f'affinity {n}'
    except (AttributeError, OSError):
        n, why = (os.cpu_count() or 1, 'cpu_count')
    quota = None
    v2 = _read('/sys/fs/cgroup/cpu.max')
    if v2 and (not v2.startswith('max')):
        q, p = v2.split()[:2]
        quota = int(q) / int(p)
    else:
        q, p = (_read('/sys/fs/cgroup/cpu/cpu.cfs_quota_us'), _read('/sys/fs/cgroup/cpu/cpu.cfs_period_us'))
        if q and p and (int(q) > 0):
            quota = int(q) / int(p)
    if quota is not None and quota < n:
        n, why = (max(1, int(quota + 0.999)), f'{why}, cgroup quota {quota:g}')
    return (n, why)

def memory_limit_gb() -> float | None:
    v = _read('/sys/fs/cgroup/memory.max') or _read('/sys/fs/cgroup/memory/memory.limit_in_bytes')
    if not v or v == 'max' or int(v) >= 1 << 60:
        return None
    return int(v) / 2 ** 30

def host_memory_gb() -> float | None:
    for line in (_read('/proc/meminfo') or '').splitlines():
        if line.startswith('MemTotal'):
            return int(line.split()[1]) / 2 ** 20
    return None

def set_threads() -> None:
    n, why = cpu_budget()
    given = {k: os.environ[k] for k in THREAD_VARS if k in os.environ}
    for k in THREAD_VARS:
        os.environ.setdefault(k, str(n))
    lim, host = (memory_limit_gb(), host_memory_gb())
    log(f"CPUs {n} ({why}); thread variables given: {given or 'none'}, now {os.environ['OMP_NUM_THREADS']}; memory: host {host or 0:.0f} GB, container limit {(f'{lim:.0f} GB' if lim else 'none')}")

def _halved(name: str, default: int, floor: int=1024) -> str:
    return str(max(floor, int(os.environ.get(name, str(default))) // 2))

def run_worker(argv, env: dict, kill_at: float | None=None) -> int:
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            os.environ.update(env)
            from quantkit import pipeline
            code = pipeline.main(argv)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
        except BaseException:
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code or 0)
    forward = lambda sig, _frame: os.kill(pid, sig)
    old = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        while True:
            try:
                done, status = os.waitpid(pid, os.WNOHANG if kill_at else 0)
            except ChildProcessError:
                return 1
            except InterruptedError:
                continue
            if done:
                return os.waitstatus_to_exitcode(status)
            if kill_at and time.time() >= kill_at:
                log('worker reached the deadline: killing it')
                os.kill(pid, signal.SIGKILL)
                kill_at = None
            time.sleep(0.5)
    finally:
        for s, h in old.items():
            signal.signal(s, h)

def _describe(code: int) -> str:
    if code < 0:
        try:
            return f'killed by {signal.Signals(-code).name}'
        except ValueError:
            return f'killed by signal {-code}'
    return f'exit {code}'

def go_private() -> None:
    if os.environ.get('SN56_VERBOSE', '0') == '1':
        return
    import threading
    path = os.environ.get('SN56_LOG_FILE', '/tmp/sn56q/quantkit.log')
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 384)
    except OSError:
        fd = os.open(os.devnull, os.O_WRONLY)
    sys.stdout.flush()
    sys.stderr.flush()
    pub = os.dup(1)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    t0 = time.time()

    def say(msg: str) -> None:
        try:
            os.write(pub, (msg + '\n').encode())
        except OSError:
            pass

    def beat() -> None:
        n = 0
        while True:
            time.sleep(300)
            n += 5
            say(f'training ({n} min)')
    say('trainer start')
    say('training')
    threading.Thread(target=beat, daemon=True).start()
    import atexit
    pid0 = os.getpid()
    atexit.register(lambda: os.getpid() == pid0 and say(f'done ({(time.time() - t0) / 60:.0f} min)'))

def _n_params_light(model_dir) -> int | None:
    import json
    import struct
    from pathlib import Path
    n, files = (0, sorted(Path(model_dir).glob('*.safetensors')))
    if not files:
        return None
    for f in files:
        with open(f, 'rb') as h:
            k, = struct.unpack('<Q', h.read(8))
            head = json.loads(h.read(k))
        for name, v in head.items():
            if name != '__metadata__':
                p = 1
                for d in v['shape']:
                    p *= d
                n += p
    return n

def p45_route(argv) -> bool:
    mode = os.environ.get('SN56_FREEFORM_CODE', 'auto')
    if mode == 'main':
        return False
    try:
        task = load_task(argv, started_at=float(os.environ.get('SN56_STARTED_AT', time.time())))
        if task.is_fixed:
            return False
        if mode == 'p45':
            return True
        n = _n_params_light(task.model_dir)
    except Exception as e:
        log(f'freeform code route: {type(e).__name__}: {e}; quantkit')
        return False
    lim = float(os.environ.get('SN56_P45_MAX_PARAMS', '4e9'))
    return n is not None and n <= lim

def peras_route(argv) -> bool:
    mode = os.environ.get('SN56_FIXED_CODE', 'auto')
    if mode == 'main':
        return False
    try:
        task = load_task(argv, started_at=float(os.environ.get('SN56_STARTED_AT', time.time())))
        if not task.is_fixed:
            return False
        if mode == 'peras':
            return True
        n = _n_params_light(task.model_dir)
        if n is None or n < float(os.environ.get('SN56_PERAS_MIN_PARAMS', '4e9')):
            return False
        share, tpl = _label_share(argv)
    except Exception as e:
        log(f'fixed code route: {type(e).__name__}: {e}; quantkit')
        return False
    nll = os.environ.get('SN56_LABEL_NLL', '8')
    if os.environ.get('SN56_ROUTE_RULE', 'template') == 'share':
        big = share is not None and share >= float(os.environ.get('SN56_ROUTE_SHARE', '0.007'))
        why = f"{('?' if share is None else f'{share:.2%}')} of the label positions > {nll} nats wrong for the bf16 teacher"
    else:
        rate = None if tpl is None or tpl[1] < int(os.environ.get('SN56_ROUTE_TPL_MIN_N', '32')) else tpl[0] / tpl[1]
        big = rate is not None and rate >= float(os.environ.get('SN56_ROUTE_TPL_RATE', '0.5'))
        why = f"{('?' if tpl is None else f'{tpl[0]}/{tpl[1]}')} template label positions > {nll} nats wrong for the bf16 teacher (all positions {('?' if share is None else f'{share:.2%}')})"
    os.environ['SN56_ROUTE_NOTE'] = f"fixed code route: {why} -> {('our e2e' if big else 'peras')}"
    return not big

def _label_share(argv) -> tuple[float | None, tuple[int, int] | None]:
    import subprocess
    args = sys.argv[1:] if argv is None else list(argv)
    try:
        r = subprocess.run([sys.executable, '-m', 'quantkit.route_probe', *args], capture_output=True, text=True, timeout=float(os.environ.get('SN56_ROUTE_PROBE_S', '420')))
    except subprocess.TimeoutExpired:
        return (None, None)
    share = tpl = None
    for line in r.stdout.splitlines():
        if line.startswith('SHARE '):
            share = float(line.split()[1])
        elif line.startswith('TEMPLATE '):
            f = line.split()
            tpl = (int(f[2]), int(f[3]))
    return (share, tpl)
FIXED_RECIPE = {'SN56_GEN_SIDE': '1', 'SN56_GEN_SEQ': '1', 'SN56_GEN_KV_GB': '45', 'SN56_GEN_AUTO': '1', 'SN56_QAT_LEAN': 'auto', 'SN56_CALIB_EVERY': 'epoch', 'SN56_AOT_CACHE_CUSTOM': '1'}
FIXED_FAST = {'SN56_QAT_PACK_STEPS': '2', 'SN56_QAT_FA3': '1', 'SN56_SKIP_UNUSED_REST_GRADS': '1', 'SN56_QAT_FP32_HEAD': '1'}

def fixed_recipe_defaults(task) -> list[str]:
    try:
        spec = task.spec
        on = task.is_fixed and spec.weight_bits <= int(os.environ.get('SN56_AR_MAX_BITS', '3')) and (os.environ.get('SN56_FIXED_AUTOROUND', '1') == '1')
    except Exception:
        return []
    added = []
    from quantkit.unified import defaults, recipe_bits
    try:
        n = _n_params_light(task.model_dir) if on else None
    except (OSError, ValueError, KeyError):
        n = None
    # Keep R2 controls out of the large-model E2E and block paths.
    r2 = defaults(recipe_bits(task)) if on and (n is None or n <= FIXED_BIG_PARAMS) else {}
    for k, v in {**FIXED_RECIPE, **r2}.items():
        if on and os.environ.get(k, '') == '':
            os.environ[k] = v
            added.append(k)
    try:
        fast_bits = {int(b) for b in os.environ.get('SN56_FASTPATH_BITS', '2,3').split(',') if b.strip()}
        fast = n is not None and spec.weight_bits in fast_bits and n <= float(os.environ.get('SN56_FASTPATH_MAX_PARAMS', '4e9'))
    except Exception:
        fast = False
    for k, v in FIXED_FAST.items():
        if fast and os.environ.get(k, '') == '':
            os.environ[k] = v
            added.append(k)
    if added:
        log(f"fixed recipe defaults: {', '.join((f'{k}={os.environ[k]}' for k in added))}")
    return added

# Only the selected trainer receives its recipe. Explicit overrides take priority.
BOSS2_F4 = {
    'PERAS_SCRATCH': '/app/checkpoints/.peras_scratch',
    'PERAS_SYM_FLIP': '1',
    'PERAS_SUPERVISED_HEAD': '0',
    'PERAS_TRAIN_CONFIG': '{"seed":0}',
    'PERAS_POLISH_STREAM_CONTINUE': 'all',
    'PERAS_STAGE_WEIGHTS': '{"distil":0.5,"polish":0.16,"tail":0.04}',
}
R3_11 = {
    'SN56_SEED': '0',
    'SN56_RULES1228_CODECS': '1',
    'SEP_STEPBACK_REPEAT': '1',
    'SEP_SLACK_LEGACY': 'big',
    'SEP_AUX_GPU': '1',
    'SEP_PLATEAU_SCORE_SEARCH': '1',
    'SEP_COLD_PUBLISH_SCALE': '2.25',
    'SEP_COLD_FULL_SCALE': '4',
    'SN56_R3_ADAPTIVE': '1',
    'SN56_R3_CHALLENGERS': '1',
    'SEP_R3_LATENT': 'late',
    'SEP_R3_LAT_EVERY': '4',
    'SEP_R3_LAT_MARGIN': '0.3',
    'SEP_R3_LAT_MAX_GB': '4',
    'SEP_R3_LAT_VOTE': '1',
    'SEP_R3_PRESSURE': '0',
    'SEP_R3_RATE_LAM': '0',
    'SN56_R3_LOW_QAT': '1',
    'SN56_R3_PROBE': '1',
}


def b14_route(argv) -> bool:
    mode = os.environ.get('SN56_GEMMA_CODE', 'auto')
    if mode == 'off':
        return False
    try:
        task = load_task(argv, started_at=float(os.environ.get('SN56_STARTED_AT', time.time())))
        if task.is_fixed:
            return False
        if mode == 'force':
            return True
        import json as _j
        with open(os.path.join(task.model_dir, 'config.json')) as fh:
            mt = str(_j.load(fh).get('model_type', ''))
        # budget 0 with a high reference loss: cap - 1 is under peras14's own noise margin, no point is admissible and it ships raw bf16
        cap = float(_j.loads(os.environ.get('QUANT_TARGET') or '{}').get('cap') or 0)
        if mt == 'gemma2' and 0 < cap < 1.009:
            log(f'gemma code route: cap r {cap:.5f} too tight for peras14 -> quantkit_c72')
            return False
    except Exception as e:
        log(f'gemma code route: {type(e).__name__}: {e}; quantkit')
        return False
    return mt in ('gemma2',)

def main(argv: list[str] | None=None) -> int:
    os.environ.setdefault('SN56_STARTED_AT', repr(time.time()))
    if peras_route(argv):
        for key, value in BOSS2_F4.items():
            os.environ.setdefault(key, value)
        py = os.environ.get('SN56_PERAS_PY', '/opt/conda/bin/python')
        if os.path.exists(py):
            env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), PYTORCH_VERSION='2.8.0', PATH=os.path.dirname(py) + os.pathsep + os.environ.get('PATH', ''), PYTHONDONTWRITEBYTECODE='1')
            sys.stdout.flush()
            sys.stderr.flush()
            os.execve(py, [py, '-m', 'peras', *(sys.argv[1:] if argv is None else argv)], env)
        from peras.__main__ import main as peras_main
        return peras_main(argv)
    if b14_route(argv):
        log('gemma code route: freeform gemma2 -> peras14 (boss 12-14 code)')
        py = os.environ.get('SN56_PERAS_PY', '/opt/conda/bin/python')
        if os.path.exists(py):
            env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), PYTORCH_VERSION='2.8.0', PATH=os.path.dirname(py) + os.pathsep + os.environ.get('PATH', ''), PYTHONDONTWRITEBYTECODE='1')
            sys.stdout.flush()
            sys.stderr.flush()
            os.execve(py, [py, '-m', 'peras14', *(sys.argv[1:] if argv is None else argv)], env)
        from peras14.__main__ import main as peras14_main
        return peras14_main(argv)
    if p45_route(argv):
        from quantkit_c72 import cli as c72_cli
        return c72_cli.main(argv)
    task = load_task(argv, started_at=float(os.environ['SN56_STARTED_AT']))
    if not task.is_fixed:
        for key, value in R3_11.items():
            os.environ.setdefault(key, value)
        from quantkit_r3 import cli as r3_cli
        return r3_cli.main(argv)
    go_private()
    if task.spec is not None and task.spec.weight_bits in (2, 3):
        n = _n_params_light(task.model_dir)
        if n is None or n <= FIXED_BIG_PARAMS:
            from quantkit import r2_guard
            fixed_recipe_defaults(task)
            set_threads()
            return r2_guard.run(task, argv, run_worker, log, MAX_RELAUNCH, RELAUNCH_MIN_S)
    if os.environ.get('SN56_KEEPER', '1') != '1':
        fixed_recipe_defaults(task)
        from quantkit import pipeline
        return pipeline.main(argv)
    if os.environ.get('SN56_ROUTE_NOTE'):
        log(os.environ['SN56_ROUTE_NOTE'])
    fixed_recipe_defaults(task)
    os.environ.setdefault('SN56_LEDGER', f'/tmp/sn56-ledger-{os.getpid()}.json')
    try:
        os.remove(os.environ['SN56_LEDGER'])
    except OSError:
        pass
    set_threads()
    attempt, env = (0, {})
    while True:
        code = run_worker(argv, env)
        if code == 0:
            return 0 if valid_output(task.output_dir) else 1
        left, stage = (task.seconds_left(), ledger_stage())
        have = valid_output(task.output_dir)
        log(f"worker (attempt {attempt}) ended abnormally: {_describe(code)}; {left:.0f} s left; published: {(stage if have else 'nothing valid')}")
        if have and stage == 'trained':
            log('a trained candidate is in place: exit 0 with it')
            return 0
        if attempt < MAX_RELAUNCH and left > RELAUNCH_MIN_S:
            attempt += 1
            env = {'SN56_ATTEMPT': str(attempt), 'SN56_BATCH_TOKENS': _halved('SN56_BATCH_TOKENS', 4096), 'SN56_QAT_BATCH': _halved('SN56_QAT_BATCH', 4096)}
            os.environ.update({k: v for k, v in env.items() if k != 'SN56_ATTEMPT'})
            log(f"relaunch {attempt} on the same deadline, micro-batches {env['SN56_BATCH_TOKENS']} / {env['SN56_QAT_BATCH']} tokens")
            continue
        if have:
            return 0
        if left > 20:
            log('no valid output: last worker publishes the quick candidate only')
            run_worker(argv, {'SN56_ATTEMPT': str(attempt + 1), 'SN56_V0_ONLY': '1'}, kill_at=task.deadline - 5)
        ok = valid_output(task.output_dir)
        log('valid output in place: exit 0' if ok else 'no valid output: exit 1')
        return 0 if ok else 1
if __name__ == '__main__':
    sys.exit(main())
