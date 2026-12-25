import os
import torch
K = int(os.environ.get('SN56_E8_K', '63'))

def nearest(V: torch.Tensor) -> torch.Tensor:
    o, i = V.shape
    if o % 8:
        return nearest(torch.cat([V.float(), V.new_zeros(8 - o % 8, i, dtype=torch.float32)], 0))[:o]
    x = V.float().reshape(o // 8, 8, i)

    def d8(y):
        r = torch.round(y)
        odd = torch.remainder(r.sum(1, keepdim=True), 2) != 0
        d = y - r
        k = d.abs().argmax(1, keepdim=True)
        alt = r.gather(1, k) + torch.where(d.gather(1, k) >= 0, 1.0, -1.0)
        return torch.where(odd, r.scatter(1, k, alt), r)
    a, b = (d8(x), d8(x - 0.5) + 0.5)
    use_b = ((x - b) ** 2).sum(1, keepdim=True) < ((x - a) ** 2).sum(1, keepdim=True)
    return torch.where(use_b, b, a).reshape(o, i)

def quantise(V: torch.Tensor) -> torch.Tensor:
    return nearest(V.float().clamp(-(K - 1), K - 1))

def split(P: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    o, i = P.shape
    x = P.float().reshape(o // 8, 8, i)
    h = (x[:, 0] != torch.round(x[:, 0])).to(torch.int64)
    lab = torch.round(x - 0.5 * h[:, None]).to(torch.int64)
    par = lab[:, :7].sum(1) & 1
    m = (lab[:, 7] - par) // 2
    if not torch.equal(m * 2 + par, lab[:, 7]):
        raise ValueError('not an E8 matrix (a stripe has an odd sum or mixed cosets)')
    lab[:, 7] = m
    return (lab.reshape(o, i).to(torch.int8), h.to(torch.int8))

def join(L: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    o, i = L.shape
    lab = L.to(torch.int64).reshape(o // 8, 8, i).clone()
    par = lab[:, :7].sum(1) & 1
    lab[:, 7] = lab[:, 7] * 2 + par
    return (lab.float() + 0.5 * H.to(torch.float32)[:, None]).reshape(o, i)

def dequant(P: torch.Tensor, step: torch.Tensor, col: torch.Tensor | None) -> torch.Tensor:
    t = P.float() * step.to(torch.bfloat16).float().reshape(-1, 1)
    if col is not None:
        t = t * col.to(torch.bfloat16).float().reshape(1, -1)
    return t.to(torch.bfloat16)

def doubled(P: torch.Tensor) -> torch.Tensor:
    return torch.round(P.float() * 2).to(torch.int8 if K <= 63 else torch.int16)

def wanted(shape) -> bool:
    return os.environ.get('SN56_E8', '0') == '1' and len(shape) == 2 and (shape[0] % 8 == 0)

class STE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, w, S):
        V = w.float() / S
        ctx.save_for_backward(V.abs() <= K - 0.5)
        return (quantise(V) * S).to(w.dtype)

    @staticmethod
    def backward(ctx, g):
        inside, = ctx.saved_tensors
        return (g * inside.to(g.dtype), None)
PARITY_SAVING = 0.67

def size_bits(P: torch.Tensor) -> float:
    from quantkit_r3.rdq import entropy_bits
    D = doubled(P)
    if D.dtype != torch.int8:
        _, c = torch.unique(D, return_counts=True)
        p = c.double() / c.sum()
        return float(-(p * p.log2()).sum() * c.sum()) - PARITY_SAVING * P.numel() / 8
    return entropy_bits(D) - PARITY_SAVING * P.numel() / 8

def pad8(o: int) -> int:
    return -(-o // 8) * 8

def complete8(D: torch.Tensor) -> torch.Tensor:
    o, i = D.shape
    if o % 8 == 0:
        return D
    s0, m = (o - o % 8, 8 - o % 8)
    t = D[s0:].long()
    odd = torch.remainder(t, 2) != 0
    if not bool((odd.all(0) | (~odd).all(0)).all()):
        raise ValueError('complete8: the last partial stripe mixes cosets')
    base = odd[0].long()
    S = t.sum(0) + (m - 1) * base
    last = torch.where(odd[0], torch.where(torch.remainder(S + 1, 4) == 0, 1, -1), torch.where(torch.remainder(S, 4) == 0, 0, 2))
    pad = torch.cat([base[None].expand(m - 1, i), last[None]], 0).to(D.dtype)
    return torch.cat([D, pad.to(D.device)], 0)
