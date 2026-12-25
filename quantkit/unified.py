"""Fixed W2/W3 QAT policy. No task IDs or model names enter the recipe."""
import math
import os


def recipe_bits(task):
    spec = task.spec
    if (not task.is_fixed or spec is None or spec.weight_bits not in (2, 3)
            or os.environ.get('SN56_FIXED_AUTOROUND', '1') != '1'
            or spec.weight_bits > int(os.environ.get('SN56_AR_MAX_BITS', '3'))):
        return 0
    return spec.weight_bits


def defaults(bits):
    if bits not in (2, 3):
        return {}
    return {
        **({'SN56_GEN_AUTO_MULTS': '1,1,1', 'SN56_GEN_TOKENS': '3200000'} if bits == 3 else {}),
        'SN56_SEED': '1',
        'SN56_QAT_FP32_HEAD': '1',
        'SN56_EMA_HALF': '200',
        'SN56_EMA_FROM': '0.5',
        'SN56_EMA_EVERY': '4',
        'SN56_EMA_USE': '200',
    }


def ar_peak(inits, log):
    """Median over individual quantization groups, including small tensors."""
    import torch
    parts = [g.scale.detach().reshape(-1) for g in inits.values()]
    if not parts:
        raise ValueError('no AutoRound scales')
    with torch.no_grad():
        values = torch.cat([p.to(parts[0].device, dtype=torch.float32) for p in parts])
        median = float(values.median())
    if not math.isfinite(median) or median <= 0:
        raise ValueError('invalid AR scale median')
    peak = .004 * median
    log(f'AutoLR post-AR: groups={values.numel()} median={median:.10g} coefficient=0.004 peak={peak:.10g}')
    return peak


class LatentGain:
    """Use the four 50-step CE means. Only the latent weight group gets a ramp."""

    def __init__(self, log):
        self.log = log
        self.ce = []
        self.gain = 1.0

    def observe(self, step, ce):
        if step not in (50, 100, 150, 200):
            return
        if math.isfinite(ce) and ce >= 0:
            self.ce.append(float(ce))
        if step == 200:
            if len(self.ce) != 4:
                self.log('LatentGain: incomplete CE history, keeping AutoLR')
                return
            avg = sum(self.ce) / 4
            self.gain = 1 + min(1 / 3, max(0., avg - math.log(2.)))
            self.log(f'LatentGain at=200 ce={avg:.9f} gain={self.gain:.9f}')

    def apply(self, step, mult):
        return mult * (1 + (self.gain - 1) * min(1., max(0, step - 200) / 200.))
