"""SN56_PROFILE=1: record a few training steps with torch.profiler and log where the time goes. The GPU-busy share of
the wall time separates host stalls (launch overhead, syncs, Python) from slow kernels; the op table names the kernels.
    SN56_PROFILE_AT=first,last   steps to record (default 20,26 in train(), 100,106 in the block-wise stage)"""
import os
import time

import torch


class StepProfiler:
    def __init__(self, stage: str, default: tuple, log):
        self.on = os.environ.get("SN56_PROFILE", "0") == "1"
        at = os.environ.get("SN56_PROFILE_AT")
        self.first, self.last = (int(x) for x in at.split(",")) if at else default
        self.stage, self.log, self.p, self.done = stage, log, None, False

    def step(self, i: int):
        """Call once per step with the number of steps already done."""
        if not self.on or self.done:
            return
        if i == self.first and self.p is None:
            acts = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                acts.append(torch.profiler.ProfilerActivity.CUDA)
                torch.cuda.synchronize()
            self.p = torch.profiler.profile(activities=acts, record_shapes=False)
            self.p.__enter__()
            self.t0 = time.time()
        elif i == self.last and self.p is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall = time.time() - self.t0
            self.p.__exit__(None, None, None)
            self.done = True
            try:
                self.report(wall, self.last - self.first)
            except Exception as e:  # noqa: BLE001 - a diagnostic must never fail the run
                self.log(f"profile {self.stage}: report failed ({type(e).__name__}: {e})")

    def report(self, wall: float, n: int):
        ev = self.p.key_averages()
        cuda = torch.cuda.is_available()
        key = "self_device_time_total" if cuda else "self_cpu_time_total"
        if cuda:  # kernels only: aten ops carry their kernels' device time too and would count it twice
            kern = [e for e in ev if str(getattr(e, "device_type", "")).endswith("CUDA")]
            busy = sum(getattr(e, key, 0.0) for e in kern) / 1e6
        else:
            busy = sum(getattr(e, key, 0.0) for e in ev) / 1e6
        self.log(f"profile {self.stage}: {n} steps, {wall / n * 1e3:.1f} ms/step wall, "
                 + (f"GPU busy {busy / wall:.0%} ({busy / n * 1e3:.1f} ms/step of kernels)" if cuda else f"CPU op time {busy / n * 1e3:.1f} ms/step"))
        if cuda:  # where the kernel time goes, by kind
            cats = {}
            for e in kern:
                nm = e.key.lower()
                c = ("matmul" if any(k in nm for k in ("gemm", "nvjet", "cutlass", "cublas", "xmma", "sm90_")) else
                     "attention" if "flash" in nm or "fmha" in nm or "attention" in nm else
                     "compiled (triton)" if nm.startswith("triton") else
                     "copy/fill" if any(k in nm for k in ("copy", "memcpy", "memset", "fill")) else
                     "index/gather/scatter" if any(k in nm for k in ("index", "gather", "scatter", "embedding")) else
                     "reduction" if any(k in nm for k in ("reduce", "norm", "softmax", "sum")) else
                     "eager elementwise" if "elementwise" in nm else "other")
                cats[c] = cats.get(c, 0.0) + getattr(e, key, 0.0) / 1e3 / n
            self.log("  by kind: " + ", ".join(f"{c} {v:.1f} ms" for c, v in sorted(cats.items(), key=lambda kv: -kv[1])))
        if cuda:  # host side: CUDA runtime calls (syncs, copies, launches) and the costliest ops by their own CPU time
            api = sorted((e for e in ev if e.key.startswith("cuda")), key=lambda e: -e.self_cpu_time_total)[:6]
            self.log("  host, CUDA runtime: " + ", ".join(f"{e.key} {e.self_cpu_time_total / 1e3 / n:.1f} ms ({e.count / n:.0f}x)" for e in api))
            ops = sorted((e for e in ev if not str(getattr(e, "device_type", "")).endswith("CUDA") and not e.key.startswith("cuda")),
                         key=lambda e: -e.self_cpu_time_total)[:8]
            self.log("  host, ops by own CPU time: " + ", ".join(f"{e.key} {e.self_cpu_time_total / 1e3 / n:.1f} ms" for e in ops))
        rows = sorted(kern if cuda else ev, key=lambda e: -getattr(e, key, 0.0))[:30]
        for e in rows:
            t = getattr(e, key, 0.0) / 1e3 / n
            self.log(f"  {t:8.2f} ms/step  {e.count / n:7.0f} calls/step  {e.key[:90]}")
        out = os.environ.get("SN56_PROFILE_TRACE")
        if out:
            self.p.export_chrome_trace(f"{out}.{self.stage}.json")
