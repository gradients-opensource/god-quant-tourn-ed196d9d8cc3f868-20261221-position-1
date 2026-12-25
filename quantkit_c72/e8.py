"""E8 lattice levels for freeform matrices.

A matrix W [o, i] with row steps a [o] and column steps b [i] is stored as W ~ (P * a[:, None]) * b[None, :] with P on
the E8 lattice along the rows: every column's stripe of eight rows (8s..8s+7) is one E8 point, i.e. either eight
integers or eight half-integers (one half flag per stripe and column) whose sum is even. At the same point density as
integer levels E8 has a smaller mean squared rounding error (normalised second moment 0.0717 against 1/12), which
dev/ffbench.py measured as a better calibration r at equal coded size.

Coding: D = 2 P in the coder's E8 mode (decoder/q4.c q8x_enc, kind e8x; q8_enc / q8w_enc for older payloads): per stripe its coset flag, then the coordinates
with models per coset (half-coset coordinates are never zero, so they carry a sign and no zero flag) and the eighth
coordinate's known residue left out. split()/join() (labels + half flags) are the plain-coder alternative, kept for
comparison (dev/ffbench.py measured them 0.07 bits per weight worse than the E8 mode's static bound)."""

import os

import torch

K = int(os.environ.get("SN56_E8_K", "63"))  # |label| bound (int8 storage, as the scalar levels); larger only for benchmarks


def nearest(V: torch.Tensor) -> torch.Tensor:
    """Nearest E8 point to every stripe of eight rows of V [o, i] (o a multiple of 8). E8 = D8 u (D8 + 1/2), D8 the
    integer vectors of even sum: the nearest D8 point is the rounded vector, its worst-rounded coordinate rounded the
    other way when the sum is odd (Conway & Sloane)."""
    o, i = V.shape
    x = V.float().reshape(o // 8, 8, i)

    def d8(y):
        r = torch.round(y)
        odd = torch.remainder(r.sum(1, keepdim=True), 2) != 0
        d = y - r
        k = d.abs().argmax(1, keepdim=True)
        alt = r.gather(1, k) + torch.where(d.gather(1, k) >= 0, 1.0, -1.0)
        return torch.where(odd, r.scatter(1, k, alt), r)

    a, b = d8(x), d8(x - 0.5) + 0.5
    use_b = ((x - b) ** 2).sum(1, keepdim=True) < ((x - a) ** 2).sum(1, keepdim=True)
    return torch.where(use_b, b, a).reshape(o, i)


def quantise(V: torch.Tensor) -> torch.Tensor:
    """E8 points for V with every label inside [-K-1, K] (the input is clipped first, so the result stays on E8)."""
    return nearest(V.float().clamp(-(K - 1), K - 1))


def split(P: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E8 matrix -> (coded labels int8 [o, i], half flags int8 [o/8, i]); the eighth row of every stripe holds m."""
    o, i = P.shape
    x = P.float().reshape(o // 8, 8, i)
    h = (x[:, 0] != torch.round(x[:, 0])).to(torch.int64)  # [s, i]
    lab = torch.round(x - 0.5 * h[:, None]).to(torch.int64)
    par = lab[:, :7].sum(1) & 1
    m = (lab[:, 7] - par) // 2
    if not torch.equal(m * 2 + par, lab[:, 7]):
        raise ValueError("not an E8 matrix (a stripe has an odd sum or mixed cosets)")
    lab[:, 7] = m
    return lab.reshape(o, i).to(torch.int8), h.to(torch.int8)


def join(L: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Inverse of split: float32 E8 matrix (exact: integers and halves)."""
    o, i = L.shape
    lab = L.to(torch.int64).reshape(o // 8, 8, i).clone()
    par = lab[:, :7].sum(1) & 1
    lab[:, 7] = lab[:, 7] * 2 + par
    return (lab.float() + 0.5 * H.to(torch.float32)[:, None]).reshape(o, i)


def dequant(P: torch.Tensor, step: torch.Tensor, col: torch.Tensor | None) -> torch.Tensor:
    """What the decoder writes: ((P * row step) * column step) in float32, then bf16 (steps as stored, bf16)."""
    t = P.float() * step.to(torch.bfloat16).float().reshape(-1, 1)
    if col is not None:
        t = t * col.to(torch.bfloat16).float().reshape(1, -1)
    return t.to(torch.bfloat16)


def doubled(P: torch.Tensor) -> torch.Tensor:
    """int8 D = 2 P (exact: E8 points are integers or halves, |P| <= 63.5)."""
    return torch.round(P.float() * 2).to(torch.int8 if K <= 63 else torch.int16)


def wanted(shape) -> bool:
    """SN56_E8=1 (off by default until validator-scored on GPU) and a matrix whose rows split into stripes of eight."""
    return os.environ.get("SN56_E8", "0") == "1" and len(shape) == 2 and shape[0] % 8 == 0


class STE(torch.autograd.Function):
    """Fake quantisation onto E8 x steps S [o, i] (broadcastable): forward the E8 point's weight, backward the gradient
    straight through inside the level range (the steps are frozen in freeform training, so they get none)."""

    @staticmethod
    def forward(ctx, w, S):
        V = w.float() / S
        ctx.save_for_backward(V.abs() <= K - 0.5)
        return (quantise(V) * S).to(w.dtype)

    @staticmethod
    def backward(ctx, g):
        (inside,) = ctx.saved_tensors
        return g * inside.to(g.dtype), None


PARITY_SAVING = 0.67  # bits per stripe the coder's E8 mode saves on the eighth coordinate (measured, dev/ffbench.py)


def size_bits(P: torch.Tensor) -> float:
    """Controller estimate of the coded size: zeroth-order entropy of D = 2 P less the eighth coordinates' saving."""
    from quantkit_c72.rdq import entropy_bits

    D = doubled(P)
    if D.dtype != torch.int8:  # SN56_E8_K > 63 (benchmarks): entropy over the values that occur
        _, c = torch.unique(D, return_counts=True)
        p = c.double() / c.sum()
        return float(-(p * p.log2()).sum() * c.sum()) - PARITY_SAVING * P.numel() / 8
    return entropy_bits(D) - PARITY_SAVING * P.numel() / 8
