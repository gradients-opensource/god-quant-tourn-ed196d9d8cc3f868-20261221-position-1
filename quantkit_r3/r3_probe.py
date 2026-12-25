"""Optional intermediate validation during one uninterrupted freeform QAT run."""
import math
import os
import random
import time

import torch


def interval(task, existing_watch):
    target = task.target
    if (existing_watch or target is None or target.budget_nats is None
            or target.budget_nats > 0.01 or task.is_fixed):
        return 0
    return 180 if os.getenv('SN56_R3_PROBE') == '1' else 0


def make_scout(model, ref, seed):
    # Same rows for the uncompressed teacher and every student comparison.
    from quantkit_r3.qat_run import Reference
    if len(ref.rows) <= 96:
        return ref
    return Reference(model, random.Random(seed).sample(list(ref.rows), 96))


class Probe:
    """Rank zero runs this in the existing between-step eval hook.

    Only the real publisher can replace a file. It checks actual encoded size
    and buffered loss against the last accepted file, including the final step.
    """
    def __init__(self, scout, full, measure_mb, save, left, seconds, reserve,
                 knee, cap, curvature, log, clock=time.monotonic):
        self.scout, self.full = scout, full
        self.measure_mb, self.save = measure_mb, save
        self.left, self.reserve = left, reserve
        self.knee, self.cap, self.curvature = knee, cap, curvature
        self.log, self.clock = log, clock
        self.allowance = min(100., seconds * 0.05)
        self.used = 0.
        self.checks = self.writes = 0
        self.best_estimate = math.inf
        self.disabled = False

    @torch.no_grad()
    def __call__(self):
        from quantkit_r3.qat import overlap_sync
        from quantkit_r3.qat_run import effective_size
        if (self.disabled or self.left() <= self.reserve + 90 or
                self.used >= self.allowance or self.writes >= 2):
            return
        started = self.clock()
        try:
            overlap_sync()
            self.checks += 1
            rough = self.scout()
            self.log(f'R3 probe {self.checks}: scout r {rough:.6f}, cap {self.cap:.6f}')
            # A small sample can filter, never authorise a write.
            if not math.isfinite(rough) or rough > self.cap + 0.03:
                return
            if self.used + self.clock() - started + 10 > self.allowance:
                return
            r = self.full()
            self.log(f'R3 probe {self.checks}: full r {r:.6f}')
            if not math.isfinite(r) or r + 0.002 > self.cap:
                return
            mb = self.measure_mb()
            if not math.isfinite(mb) or mb <= 0:
                return
            score = effective_size(mb, r + 0.002, self.knee, self.cap, self.curvature)
            if (not math.isfinite(score) or score >= self.best_estimate * 0.995
                    or self.left() <= self.reserve + 75
                    or self.used + self.clock() - started + 35 > self.allowance):
                return
            self.writes += 1
            size = self.save(score / mb)
            if size is not None:
                self.best_estimate = score
                self.log(f'R3 probe accepted: {size} bytes, buffered effective {size * score / mb:.0f}')
            else:
                self.log('R3 probe: incumbent retained')
        except (RuntimeError, OSError, ValueError, ArithmeticError) as error:
            self.disabled = True
            if isinstance(error, torch.OutOfMemoryError):
                torch.cuda.empty_cache()
            self.log(f'R3 probe disabled: {type(error).__name__}: {error}')
        finally:
            self.used += self.clock() - started
            self.log(f'R3 probe time {self.used:.1f}s total, {self.writes} encode attempts')
