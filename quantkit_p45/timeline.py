"""Per-GPU utilisation timeline (SN56_TIMELINE_DIR=<dir>; off when unset, so validator runs never pay for it): a daemon
thread per rank samples NVML every SN56_TIMELINE_S seconds (2) and appends one CSV line to <dir>/timeline_rank<r>.csv:
unix time, phase tag, SM utilisation %, memory-controller utilisation %, memory used MiB, power W. The phase tag is
the last stage that started (every mfu.Meter sets it; calibration evaluations and publishes tag themselves), so idle
stretches inside or between stages show up with the phase they belong to. NVML through ctypes (libnvidia-ml ships
with the driver; no Python package). Nothing here runs in the training path: no host syncs, one small write per
sample. dev/timeline_report.py turns the files into a per rank x phase table and a plot."""

import ctypes
import os
import threading
import time

_phase = ["start"]
_lock = threading.Lock()


def set_phase(name: str) -> str:
    """Tag what this process does from now on; returns the previous tag (to restore it)."""
    with _lock:
        prev, _phase[0] = _phase[0], name
    return prev


def phase() -> str:
    return _phase[0]


def tagged(name: str):
    """Decorator: the call runs under tag `name`, the previous tag comes back after it (writers, evaluations)."""
    import functools

    def wrap(fn):
        @functools.wraps(fn)
        def inner(*a, **k):
            prev = set_phase(name)
            try:
                return fn(*a, **k)
            finally:
                set_phase(prev)

        return inner

    return wrap


class _Util(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Mem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _nvml_handle(uuid: str):
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    if lib.nvmlInit_v2() != 0:
        return None, None
    h = ctypes.c_void_p()
    if lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(h)) != 0:
        return None, None
    return lib, h


def _sample(lib, h) -> tuple[int, int, float, float]:
    u, m, p = _Util(), _Mem(), ctypes.c_uint()
    lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(u))
    lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m))
    lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(p))
    return u.gpu, u.memory, m.used / 2**20, p.value / 1000.0


_started: dict = {}


def _uuid(device: int) -> str:
    import torch

    u = str(torch.cuda.get_device_properties(device).uuid)
    return u if u.startswith("GPU-") else "GPU-" + u


def _run_sampler(key, devices, names, log) -> list | None:
    """One daemon thread sampling every device in `devices` (visible indices) into <dir>/<name>.csv each."""
    d = os.environ.get("SN56_TIMELINE_DIR")
    if not d or key in _started:
        return _started.get(key)
    try:
        lib, hs = None, []
        for dev in devices:
            uid = _uuid(dev)
            lib, h = _nvml_handle(uid)
            if lib is None:
                raise RuntimeError(f"NVML has no device {uid}")
            hs.append(h)
        os.makedirs(d, exist_ok=True)
        every = float(os.environ.get("SN56_TIMELINE_S", "2"))
        paths = [os.path.join(d, f"{n}.csv") for n in names]
        fs = [open(p, "a", buffering=1) for p in paths]
        for f in fs:
            f.write("t,phase,sm,mem_util,mem_mib,power_w\n")

        def run():
            while True:
                for f, h in zip(fs, hs):
                    try:
                        sm, mu, mm, pw = _sample(lib, h)
                        f.write(f"{time.time():.1f},{phase()},{sm},{mu},{mm:.0f},{pw:.0f}\n")
                    except Exception:  # noqa: BLE001  (a sampler must never take the run down)
                        pass
                time.sleep(every)

        threading.Thread(target=run, name=f"sn56-timeline-{key}", daemon=True).start()
        _started[key] = paths
        if log:
            log(f"timeline: {', '.join(names)} every {every:g} s -> {d}")
        return paths
    except Exception as e:  # noqa: BLE001
        if log:
            log(f"timeline off ({type(e).__name__}: {e})")
        return None


def start_all(log=None) -> list | None:
    """Rank 0 from second 0: EVERY visible GPU (timeline_gpu<k>.csv), tagged with rank 0's phase, so GPU 1 is covered
    before rank 1 exists and while it waits."""
    try:
        import torch

        n = torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        n = 0
    if n == 0:
        if log and os.environ.get("SN56_TIMELINE_DIR"):
            log("timeline off (no CUDA device)")
        return None
    return _run_sampler("all", list(range(n)), [f"timeline_gpu{k}" for k in range(n)], log)


def start(rank: int, device: int = 0, log=None) -> str | None:
    """A rank's own sampler for CUDA device `device` with its own phase tags (timeline_rank<r>.csv)."""
    p = _run_sampler(f"rank{rank}", [device], [f"timeline_rank{rank}"], log)
    return p[0] if p else None
