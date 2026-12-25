"""Timing hints only. No model ID, future events or test loss in the decision."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Signal:
    elapsed: int
    remaining: int
    since_save: int
    since_best: int
    reads: int
    headroom: float
    drift: float
    recovery: float

def ready(s, knobs):
    quiet, stale, reads, slack, max_recovery, min_drift = knobs
    if not all(map(isfinite, (s.headroom, s.drift, s.recovery))):
        return False
    return (s.remaining >= 600 and s.since_save >= quiet and s.since_best >= stale
            and s.reads >= reads and s.headroom >= slack
            and s.recovery <= max_recovery and s.drift >= min_drift)

def stream(events, limit, knee, cap, budget):
    if budget <= .01:
        return
    saved=None
    values=[]
    best=float('inf')
    improved=None
    for evt in events:
        t,kind,*fields=evt
        if kind=='finish':return
        if kind=='save':
            if fields[0]<2:continue
            saved=t
            values=[]
            best=float('inf')
            continue
        if kind=='reset':
            values=[]
            best=float('inf')
            continue
        if kind!='read' or saved is None:continue
        step,r,sigma=fields
        if values and step<=values[-1][0]:
            values=[]
            best=float('inf')
        if not all(map(isfinite,(r,sigma))) or r<=0 or sigma<0:
            values=[]
            best=float('inf')
            continue
        if r < best:
            best,improved=r,t
        values.append((step,r,sigma))
        if len(values)<2:continue
        prev=values[-2]
        se=max(prev[2],sigma,1e-5)
        worst=max(prev[1],r)
        if worst+2*se>=cap or worst>=knee:continue
        yield Signal(t,limit-t,t-saved,t-improved,len(values),
                     (knee-worst)/se,(r-best)/se,(prev[1]-r)/se)


class EarlyProbe:
    """Single advisory trigger per job, evaluated after a verified R3 save."""
    knobs = (600, 900, 8, 0, .5, 0)

    def __init__(self):
        self.label = None
        self.done = False
        self.history = []

    def check(self, now, left, step, ratio, sigma, knee, cap, budget, label, allowed):
        if self.done or not label:
            return False
        if self.label != label:
            self.label = label
            self.history = [(now, 'save', 2)]
            return False
        self.history.append((now, 'read', step, ratio, sigma))
        if not allowed:
            return False
        signals = list(stream(self.history, now + left, knee, cap, budget))
        if not signals or signals[-1].elapsed != now or not ready(signals[-1], self.knobs):
            return False
        self.done = True
        return True
