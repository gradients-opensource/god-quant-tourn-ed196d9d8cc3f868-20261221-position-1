"""W2 confidence-weighted forward KL and W3 skew KL, both with conditional non-target KL."""
import torch
from torch.nn import functional as F

from quantkit.heads import apply


def reduce_losses(ce, kl, labels, weights, low_confidence=None):
    if low_confidence is not None:
        # The outer objective uses 0.1 CE and 0.9 KL. Move only ordinary
        # answers to 0.2 CE and 0.8 KL, preserving the short-answer boost.
        adjust = (labels == 1) & low_confidence
        ce = torch.where(adjust, 2. * ce, ce)
        kl = torch.where(adjust, (8. / 9.) * kl, kl)
        active = adjust.sum().float()
    else:
        active = ce.new_full((), float(ce.shape[0]))
    ce = ce * labels if labels.is_floating_point() else torch.where(labels, ce, 0.)
    return (weights * ce).sum(), (weights * kl).sum(), active


def eager(bits, Ws, Wt, hs, ht, targets, weights, scale, cap, _ce_nll, labels, _want_positions):
    """Same objective when the BF16 Triton head is unavailable."""
    s = apply(F.linear(hs, Ws).float(), scale, cap)
    with torch.no_grad():
        t = F.linear(ht, Wt)
        teacher = apply(t.float(), scale, cap)
        lse = torch.logsumexp(teacher, dim=1)
        lt = teacher - lse[:, None]
        p = lt.exp()
    ls = s.log_softmax(-1)
    ce = -ls.gather(1, targets[:, None]).squeeze(1)
    lp = lt.gather(1, targets[:, None]).squeeze(1)
    py = lp.exp()
    a = (1. - py).clamp_min(1.e-7)
    b = (1. - (-ce).exp()).clamp_min(1.e-7)
    binary = py * (lp + ce) + a * (a.log() - b.log())
    gain = torch.where((a >= 1.e-4) & (b >= 1.e-4), .5 * py / a.clamp_min(.1), 0.)
    full = (p * (lt - ls)).sum(1)
    if bits == 2:
        base = full
    elif bits == 3:
        base = (p * (lt - (.1 * p + .9 * ls.exp()).clamp_min(1.e-30).log())).sum(1)
    else:
        raise ValueError(bits)
    kl = base + gain * (full - binary)
    low_confidence = p.amax(1) < .5 if bits == 2 else None
    return reduce_losses(ce, kl, labels, weights, low_confidence)


def w2(*args):
    return eager(2, *args)


def w3(*args):
    return eager(3, *args)
