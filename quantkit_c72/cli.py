"""Container entrypoint: the keeper. python -m quantkit_c72.cli <trainer flags>

The trainer counts a run only when the container exits 0 (G.O.D trainer/runtime.py: any other status code is a failed
task, whatever is in the output directory), and a hard crash - SIGSEGV in a CUDA library, SIGABRT, the kernel's
out-of-memory kill - never reaches Python's exception handlers. So the pipeline (quantkit_c72.pipeline) runs in a forked
worker and this process only watches it:

  - It imports neither torch nor anything numerical. It stays small (the OOM killer takes the largest process, the
    worker), and it sets the thread variables before any library reads them.
  - The worker exits 0: done. Any other end: the keeper decides from the output directory and from the ledger the
    worker keeps (quantkit_c72.manifest.note_stage: "v0" for the quick first candidate, "trained" for any later one).
      * A trained candidate is published: exit 0 with it. A relaunch would start the pipeline over and could only
        replace it with an earlier stage's result.
      * Only v0 or nothing, at least SN56_RELAUNCH_MIN_S left and fewer than SN56_MAX_RELAUNCH relaunches so far:
        fork a new worker on the same clock (SN56_STARTED_AT: the same absolute deadline) with half the micro-batch
        tokens (out-of-memory is the usual cause), told its attempt number (SN56_ATTEMPT) so it keeps the published
        output instead of re-publishing v0.
      * Otherwise, nothing valid published: one last worker that publishes v0 only (SN56_V0_ONLY), killed at the
        deadline.
  - Exit 0 whenever a valid output is in place (quantkit_c72.manifest.valid_output), 1 only when none is.

SN56_KEEPER=0 runs the pipeline in this process (no fork), as before.
"""

import os
import signal
import sys
import time
import traceback

from quantkit_c72.manifest import ledger_stage, valid_output
from quantkit_c72.task import load_task

RELAUNCH_MIN_S = float(os.environ.get("SN56_RELAUNCH_MIN_S", "900"))
MAX_RELAUNCH = int(os.environ.get("SN56_MAX_RELAUNCH", "2"))
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS")


def log(msg: str) -> None:
    print(f"[quantkit_c72 {time.strftime('%H:%M:%S')}] keeper: {msg}", flush=True)


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def cpu_budget() -> tuple[int, str]:
    """CPUs this container may use: its affinity, capped by the cgroup CPU quota (v2 cpu.max or v1 cfs files)."""
    try:
        n = len(os.sched_getaffinity(0))
        why = f"affinity {n}"
    except (AttributeError, OSError):
        n, why = os.cpu_count() or 1, "cpu_count"
    quota = None
    v2 = _read("/sys/fs/cgroup/cpu.max")
    if v2 and not v2.startswith("max"):
        q, p = v2.split()[:2]
        quota = int(q) / int(p)
    else:
        q, p = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q and p and int(q) > 0:
            quota = int(q) / int(p)
    if quota is not None and quota < n:
        n, why = max(1, int(quota + 0.999)), f"{why}, cgroup quota {quota:g}"
    return n, why


def memory_limit_gb() -> float | None:
    v = _read("/sys/fs/cgroup/memory.max") or _read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if not v or v == "max" or int(v) >= 1 << 60:
        return None
    return int(v) / 2**30


def host_memory_gb() -> float | None:
    for line in (_read("/proc/meminfo") or "").splitlines():
        if line.startswith("MemTotal"):
            return int(line.split()[1]) / 2**20
    return None


def set_threads() -> None:
    """Thread variables the environment left unset follow the CPU budget (numerical libraries default to every CPU of
    the host, which oversubscribes a container limited by affinity or quota)."""
    n, why = cpu_budget()
    given = {k: os.environ[k] for k in THREAD_VARS if k in os.environ}
    for k in THREAD_VARS:
        os.environ.setdefault(k, str(n))
    lim, host = memory_limit_gb(), host_memory_gb()
    log(f"CPUs {n} ({why}); thread variables given: {given or 'none'}, now {os.environ['OMP_NUM_THREADS']}; "
        f"memory: host {host or 0:.0f} GB, container limit {f'{lim:.0f} GB' if lim else 'none'}")


def _halved(name: str, default: int, floor: int = 1024) -> str:
    return str(max(floor, int(os.environ.get(name, str(default))) // 2))


def run_worker(argv, env: dict, kill_at: float | None = None) -> int:
    """Fork, run quantkit_c72.pipeline.main in the child with env added; return the child's exit code (negative: killed by
    that signal). kill_at: SIGKILL the child at this time."""
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:  # the worker
        code = 1
        try:
            os.environ.update(env)
            from quantkit_c72 import pipeline

            code = pipeline.main(argv)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
        except BaseException:  # noqa: BLE001
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code or 0)
    forward = lambda sig, _frame: os.kill(pid, sig)  # noqa: E731 - docker stop / Ctrl-C reach the worker too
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
                log("worker reached the deadline: killing it")
                os.kill(pid, signal.SIGKILL)
                kill_at = None
            time.sleep(0.5)
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def _describe(code: int) -> str:
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"killed by signal {-code}"
    return f"exit {code}"


def go_private() -> None:
    """Quiet public output (unless SN56_VERBOSE=1): the container's stdout/stderr reach the validator's Loki, which anyone
    reads in its public Grafana (G.O.D docs/miner.md "Need the training logs"); our 11-30 run published every stage, alpha,
    r and byte count there, and we read the 11-30 R1 winner's whole method the same way (12-04). Point fds 1 and 2 of this
    process (inherited by every worker, the decoder and the encoder) at a private file; the public stream gets only
    heartbeats ("training (N min)") and "done"."""
    if os.environ.get("SN56_VERBOSE", "0") == "1":
        return
    import threading

    path = os.environ.get("SN56_LOG_FILE", "/tmp/sn56q/quantkit_c72.log")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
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
            os.write(pub, (msg + "\n").encode())
        except OSError:
            pass

    def beat() -> None:
        n = 0
        while True:
            time.sleep(300)
            n += 5
            say(f"training ({n} min)")

    say("trainer start")
    say("training")
    threading.Thread(target=beat, daemon=True).start()
    import atexit

    pid0 = os.getpid()  # forked workers inherit atexit handlers: only this process says done
    atexit.register(lambda: os.getpid() == pid0 and say(f"done ({(time.time() - t0) / 60:.0f} min)"))


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("SN56_STARTED_AT", repr(time.time()))
    go_private()
    if os.environ.get("SN56_KEEPER", "1") != "1":
        from quantkit_c72 import pipeline

        return pipeline.main(argv)
    task = load_task(argv, started_at=float(os.environ["SN56_STARTED_AT"]))
    os.environ.setdefault("SN56_LEDGER", f"/tmp/sn56-ledger-{os.getpid()}.json")
    try:
        os.remove(os.environ["SN56_LEDGER"])
    except OSError:
        pass
    set_threads()
    attempt, env = 0, {}
    while True:
        code = run_worker(argv, env)
        if code == 0:
            return 0 if valid_output(task.output_dir) else 1
        left, stage = task.seconds_left(), ledger_stage()
        have = valid_output(task.output_dir)
        log(f"worker (attempt {attempt}) ended abnormally: {_describe(code)}; {left:.0f} s left; published: "
            f"{stage if have else 'nothing valid'}")
        if have and stage == "trained":
            log("a trained candidate is in place: exit 0 with it")
            return 0
        if attempt < MAX_RELAUNCH and left > RELAUNCH_MIN_S:
            attempt += 1
            env = {"SN56_ATTEMPT": str(attempt), "SN56_BATCH_TOKENS": _halved("SN56_BATCH_TOKENS", 4096),
                   "SN56_QAT_BATCH": _halved("SN56_QAT_BATCH", 4096)}
            os.environ.update({k: v for k, v in env.items() if k != "SN56_ATTEMPT"})  # the next halving starts from these
            log(f"relaunch {attempt} on the same deadline, micro-batches {env['SN56_BATCH_TOKENS']} / {env['SN56_QAT_BATCH']} tokens")
            continue
        if have:
            return 0
        if left > 20:
            log("no valid output: last worker publishes the quick candidate only")
            run_worker(argv, {"SN56_ATTEMPT": str(attempt + 1), "SN56_V0_ONLY": "1"}, kill_at=task.deadline - 5)
        ok = valid_output(task.output_dir)
        log("valid output in place: exit 0" if ok else "no valid output: exit 1")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
