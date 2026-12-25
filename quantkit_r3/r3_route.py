"""Optional per-task R3 decisions from training progress and calibration only."""
import math
import os


def enabled(task):
    target = getattr(task, 'target', None)
    raw = getattr(target, 'raw', None) or {}
    budget = raw.get('budget_nats')
    return (os.environ.get('SN56_R3_ADAPTIVE') == '1'
            and not getattr(task, 'is_fixed', True)
            and raw.get('penalty_unit') == 'nats'
            and type(budget) in (int, float) and math.isfinite(budget) and budget > .01)


def choose(*, seen, epoch, previous, current, start, sigma, paired, knee, cap,
           available, reserve, banked, shrink):
    """Return a reason as well as the choice so an experiment can be replayed."""
    nums = seen, epoch, previous, current, start, sigma, paired, knee, cap, available, reserve
    if (not all(math.isfinite(x) for x in nums) or min(epoch, start, previous, current) <= 0
            or min(seen, sigma, paired, reserve) < 0 or not 1 < knee < cap):
        return False, 'invalid'
    if not banked:
        return False, 'no_saved_result'
    if available <= reserve:
        return False, 'time'
    if seen < .25 * epoch:
        return False, 'coverage'
    worst = max(previous, current)
    if start - worst <= 2 * paired:
        return False, 'weak_recovery'
    if worst >= knee or worst + 2 * sigma >= cap:
        return False, 'quality'
    if shrink and worst + 2 * sigma >= knee:
        return False, 'small_margin'
    return True, 'probe_shrink' if shrink else 'search'


class Progress:
    """Seen tokens and usable epoch size on the evaluating rank, per training segment."""
    def __init__(self, log):
        self.log = log
        self.seen = self.epoch = 0
        self.allow = False
        self.last = None

    def observe(self, seen, epoch):
        self.seen, self.epoch = seen, epoch

    def check(self, curve, sigma, paired, target, left, reserve, banked, shrink=False, gap=0.):
        if len(curve) < 3 or curve[-2][0] >= curve[-1][0]:
            self.allow = False
            return False
        a, b = curve[-2][1], curve[-1][1]
        self.allow, reason = choose(
            seen=self.seen, epoch=self.epoch, previous=a+gap, current=b+gap, start=curve[0][1]+gap,
            sigma=sigma, paired=paired, knee=target.knee, cap=target.cap,
            available=left, reserve=reserve, banked=banked, shrink=shrink)
        if self.last != reason:
            self.log(f'R3 adaptive {reason} tokens={self.seen}/{self.epoch} r={a:.6f},{b:.6f} '
                     f'start={curve[0][1]:.6f} sigma={sigma:.6f} paired={paired:.6f} '
                     f'knee={target.knee:.6f} cap={target.cap:.6f} gap={gap:.6f} left={left:.0f} reserve={reserve:.0f}')
            self.last = reason
        return self.allow
