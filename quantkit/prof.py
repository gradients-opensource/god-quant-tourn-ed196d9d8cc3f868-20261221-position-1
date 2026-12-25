import os
import time
import torch

class StepProfiler:

    def __init__(self, stage: str, default: tuple, log):
        self.on = os.environ.get('SN56_PROFILE', '0') == '1'
        at = os.environ.get('SN56_PROFILE_AT')
        self.first, self.last = (int(x) for x in at.split(',')) if at else default
        self.stage, self.log, self.p, self.done = (stage, log, None, False)

    def step(self, i: int):
        if not self.on or self.done:
            return
        if i == self.first and self.p is None:
            acts = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                acts.append(torch.profiler.ProfilerActivity.CUDA)
                torch.cuda.synchronize()
            roof = os.environ.get('SN56_PROFILE_ROOF', '0') == '1'
            self.p = torch.profiler.profile(activities=acts, record_shapes=roof, with_flops=roof)
            self.p.__enter__()
            self.kbytes = self._count_triton_bytes() if roof else None
            self.t0 = time.time()
        elif i == self.last and self.p is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall = time.time() - self.t0
            self.p.__exit__(None, None, None)
            if getattr(self, '_unpatch', None):
                self._unpatch()
            self.done = True
            try:
                self.report(wall, self.last - self.first)
            except Exception as e:
                self.log(f'profile {self.stage}: report failed ({type(e).__name__}: {e})')

    def report(self, wall: float, n: int):
        ev = self.p.key_averages()
        cuda = torch.cuda.is_available()
        key = 'self_device_time_total' if cuda else 'self_cpu_time_total'
        if cuda:
            kern = [e for e in ev if str(getattr(e, 'device_type', '')).endswith('CUDA')]
            busy = sum((getattr(e, key, 0.0) for e in kern)) / 1000000.0
        else:
            busy = sum((getattr(e, key, 0.0) for e in ev)) / 1000000.0
        self.log(f'profile {self.stage}: {n} steps, {wall / n * 1000.0:.1f} ms/step wall, ' + (f'GPU busy {busy / wall:.0%} ({busy / n * 1000.0:.1f} ms/step of kernels)' if cuda else f'CPU op time {busy / n * 1000.0:.1f} ms/step'))
        if cuda:
            cats = {}
            for e in kern:
                nm = e.key.lower()
                c = 'matmul' if any((k in nm for k in ('gemm', 'nvjet', 'cutlass', 'cublas', 'xmma', 'sm90_'))) else 'attention' if 'flash' in nm or 'fmha' in nm or 'attention' in nm else 'compiled (triton)' if nm.startswith('triton') else 'copy/fill' if any((k in nm for k in ('copy', 'memcpy', 'memset', 'fill'))) else 'index/gather/scatter' if any((k in nm for k in ('index', 'gather', 'scatter', 'embedding'))) else 'reduction' if any((k in nm for k in ('reduce', 'norm', 'softmax', 'sum'))) else 'eager elementwise' if 'elementwise' in nm else 'other'
                cats[c] = cats.get(c, 0.0) + getattr(e, key, 0.0) / 1000.0 / n
            self.log('  by kind: ' + ', '.join((f'{c} {v:.1f} ms' for c, v in sorted(cats.items(), key=lambda kv: -kv[1]))))
        if cuda:
            api = sorted((e for e in ev if e.key.startswith('cuda')), key=lambda e: -e.self_cpu_time_total)[:6]
            self.log('  host, CUDA runtime: ' + ', '.join((f'{e.key} {e.self_cpu_time_total / 1000.0 / n:.1f} ms ({e.count / n:.0f}x)' for e in api)))
            ops = sorted((e for e in ev if not str(getattr(e, 'device_type', '')).endswith('CUDA') and (not e.key.startswith('cuda'))), key=lambda e: -e.self_cpu_time_total)[:8]
            self.log('  host, ops by own CPU time: ' + ', '.join((f'{e.key} {e.self_cpu_time_total / 1000.0 / n:.1f} ms' for e in ops)))
        rows = sorted(kern if cuda else ev, key=lambda e: -getattr(e, key, 0.0))[:30]
        for e in rows:
            t = getattr(e, key, 0.0) / 1000.0 / n
            self.log(f'  {t:8.2f} ms/step  {e.count / n:7.0f} calls/step  {e.key[:90]}')
        if cuda and os.environ.get('SN56_PROFILE_ROOF', '0') == '1':
            try:
                self.roofline(n)
                self.triton_table(n)
            except Exception as e:
                self.log(f'profile {self.stage}: roofline failed ({type(e).__name__}: {e})')
        out = os.environ.get('SN56_PROFILE_TRACE')
        if out:
            self.p.export_chrome_trace(f'{out}.{self.stage}.json')

    def roofline(self, n: int):
        rows, tot_t, tot_f = ([], 0.0, 0.0)
        for e in self.p.key_averages(group_by_input_shape=True):
            k, sh = (e.key, [list(x) for x in e.input_shapes or []])
            t = getattr(e, 'device_time_total', 0.0) / 1000000.0 / n
            if t <= 0:
                continue
            fl = by = None
            if k in ('aten::mm', 'aten::addmm', 'aten::bmm', 'aten::baddbmm'):
                a, b = (sh[1], sh[2]) if k in ('aten::addmm', 'aten::baddbmm') else (sh[0], sh[1])
                if len(a) >= 2 and len(b) >= 2:
                    bt = a[0] if len(a) == 3 else 1
                    m_, k_, n_ = (a[-2], a[-1], b[-1])
                    fl = 2.0 * bt * m_ * k_ * n_
                    by = 2.0 * bt * (m_ * k_ + k_ * n_ + m_ * n_)
            elif ('flash' in k or 'efficient_attention' in k or 'cudnn_attention' in k) and 'scaled_dot_product' not in k:
                q = sh[0] if sh else []
                if len(q) == 4:
                    b_, h_, s_, d_ = (q[0], q[2], q[1], q[3])
                    if 'cudnn' in k:
                        h_, s_ = (q[1], q[2])
                    fl = 4.0 * b_ * h_ * s_ * s_ * d_ / 2.0 * (2.5 if 'backward' in k else 1.0)
                    by = 2.0 * 4.0 * b_ * h_ * s_ * d_ * (2.0 if 'backward' in k else 1.0)
            if fl is None:
                continue
            fl *= e.count / n
            by *= e.count / n
            rows.append((t, fl, by, e.count / n, k, sh[:3]))
            tot_t, tot_f = (tot_t + t, tot_f + fl)
        rows.sort(key=lambda r: -r[0])
        self.log(f'  roofline: matmul+attention {tot_t * 1000.0:.1f} ms/step, {tot_f / max(tot_t, 1e-09) / 1000000000000.0:.0f} TFLOPS achieved overall')
        for t, fl, by, c, k, sh in rows[:25]:
            self.log(f'  roof {t * 1000.0:8.2f} ms/step {c:5.0f}x  {fl / t / 1000000000000.0:6.0f} TFLOPS {by / t / 1000000000.0:6.0f} GB/s {fl / by:6.0f} FLOP/B  {k} {sh}')

    def _count_triton_bytes(self):
        try:
            from torch._inductor.runtime import triton_heuristics as th
            from torch._inductor.runtime.runtime_utils import get_num_bytes
        except Exception:
            return None
        kb, orig = ({}, th.CachingAutotuner.run)

        def run(at, *args, **kw):
            try:
                nm = at.fn.__name__
                n_io = sum((a.startswith('in_out_ptr') for a in at.fn.arg_names))
                kb[nm] = kb.get(nm, 0) + get_num_bytes(*args, num_in_out_args=n_io)
            except Exception:
                pass
            return orig(at, *args, **kw)
        th.CachingAutotuner.run = run

        def unpatch():
            th.CachingAutotuner.run = orig
        self._unpatch = unpatch
        return kb

    def triton_table(self, n: int):
        kb = getattr(self, 'kbytes', None) or {}
        rows, tt, tb = ([], 0.0, 0.0)
        for e in self.p.key_averages():
            if not str(getattr(e, 'device_type', '')).endswith('CUDA') or not e.key.startswith('triton'):
                continue
            t = getattr(e, 'self_device_time_total', 0.0) / 1000000.0 / n
            b = kb.get(e.key, 0) / n
            rows.append((t, b, e.count / n, e.key))
            tt, tb = (tt + t, tb + b)
        rows.sort(key=lambda r: -r[0])
        self.log(f'  triton: {tt * 1000.0:.1f} ms/step, {tb / 1000000000.0:.2f} GB/step, {tb / max(tt, 1e-09) / 1000000000.0:.0f} GB/s overall')
        for t, b, c, k in rows[:20]:
            self.log(f'  trit {t * 1000.0:8.2f} ms/step {c:5.0f}x {b / 1000000000.0:7.3f} GB {b / max(t, 1e-09) / 1000000000.0:6.0f} GB/s  {k[:110]}')
