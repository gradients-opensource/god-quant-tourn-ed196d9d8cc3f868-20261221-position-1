"""Opt-in rate control for an R3 segment. Only rank zero reads calibration."""
import math
from dataclasses import dataclass


@dataclass
class Pressure:
    rate: float = 0.0
    last: float | None = None

    def observe(self, curve, fraction, aim, gap=0.0):
        # One curve per alpha. Leave the last 15% of the segment for recovery.
        if (not 0.25 <= fraction < 0.85 or len(curve) < 4
                or not math.isfinite(aim) or aim <= 1 or not math.isfinite(gap)):
            self.rate = 0.0
            self.last = None
            return self.rate
        points = curve[1:][-6:]
        if any(step <= 0 or not math.isfinite(v) or v <= 0 for step, v in points):
            self.rate = 0.0
            self.last = None
            return self.rate
        xs = [math.log(step) for step, _ in points]
        ys = [math.log(max(1e-6, v + gap - 1)) for _, v in points]
        xbar, ybar = sum(xs)/len(xs), sum(ys)/len(ys)
        denom = sum((x - xbar)**2 for x in xs)
        slope = sum((x-xbar)*(y-ybar) for x,y in zip(xs,ys))/max(denom, 1e-12)
        excess = (points[-1][1]+points[-2][1])/2 + gap - 1
        predicted = excess * fraction**min(1.5, max(0., -slope))
        rising = self.last is not None and self.rate > 0 and excess > 1.15*max(0., self.last)
        self.last = excess
        if rising or max(points[-1][1]+gap-1, excess, predicted) >= aim - 1:
            self.rate *= 0.25
            if self.rate < 0.00005:
                self.rate = 0.0
        elif fraction < 0.75:
            self.rate = min(0.0003, max(0.0002, self.rate*1.5))
        return self.rate
