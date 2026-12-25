import os
import signal
import sys
import time
import traceback
from quantkit_r3.manifest import ledger_stage, valid_output
from quantkit_r3.task import load_task
RELAUNCH_MIN_S = float(os.environ.get('SN56_RELAUNCH_MIN_S', '900'))
MAX_RELAUNCH = int(os.environ.get('SN56_MAX_RELAUNCH', '2'))
THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS')

def log(msg: str) -> None:
    print(f"[quantkit_r3 {time.strftime('%H:%M:%S')}] keeper: {msg}", flush=True)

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
            from quantkit_r3 import pipeline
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
    path = os.environ.get('SN56_LOG_FILE', '/tmp/sn56q/quantkit_r3.log')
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


def main(argv: list[str] | None=None) -> int:
    os.environ.setdefault('SN56_STARTED_AT', repr(time.time()))
    go_private()
    if os.environ.get('SN56_KEEPER', '1') != '1':
        from quantkit_r3 import pipeline
        return pipeline.main(argv)
    task = load_task(argv, started_at=float(os.environ['SN56_STARTED_AT']))
    if os.environ.get('SN56_ROUTE_NOTE'):
        log(os.environ['SN56_ROUTE_NOTE'])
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
