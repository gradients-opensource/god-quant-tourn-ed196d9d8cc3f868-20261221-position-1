import os
from dataclasses import dataclass
import torch

@dataclass
class GroupQuant:
    q: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor | None
    bits: int
    group_size: int

    def dequant(self) -> torch.Tensor:
        out, inn = self.q.shape
        g = inn // self.group_size
        q = self.q.float().view(out, g, self.group_size)
        if self.zero is not None:
            q = q - self.zero.float().view(out, g, 1)
        return (q * self.scale.float().view(out, g, 1)).view(out, inn)

def bf16_round(x: torch.Tensor) -> torch.Tensor:
    b = x.detach().float().contiguous().view(torch.int32)
    return (b + (32767 + (b >> 16 & 1)) & -65536).view(torch.float32).view(x.shape)

def bf16_round_ste(x: torch.Tensor) -> torch.Tensor:
    return x + (bf16_round(x) - x).detach()

def _qrange(bits: int) -> tuple[int, int]:
    return (-(1 << bits - 1), (1 << bits - 1) - 1)

def _quantize_with(wg: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor | None, bits: int) -> torch.Tensor:
    qmin, qmax = _qrange(bits)
    x = wg / scale
    if zero is not None:
        x = x + zero
    return torch.clamp(torch.round(x), qmin, qmax)

def _asym_params(lo: torch.Tensor, hi: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    qmin, qmax = _qrange(bits)
    scale = ((hi - lo) / (qmax - qmin)).clamp_min(1e-08)
    scale = scale.to(torch.bfloat16).float().clamp_min(1e-08)
    zero = torch.clamp(torch.round(qmin - lo / scale), qmin, qmax)
    return (scale, zero)

def quantize_rtn(w: torch.Tensor, bits: int, group_size: int, symmetric: bool=False, clip_grid: tuple[float, ...]=(1.0,)) -> GroupQuant:
    out, inn = w.shape
    if inn % group_size:
        raise ValueError(f'in_features {inn} is not a multiple of group size {group_size}')
    g = inn // group_size
    wg = w.float().reshape(out, g, group_size)
    lo0 = wg.amin(-1, keepdim=True)
    hi0 = wg.amax(-1, keepdim=True)
    best_err = None
    best = None
    qmin, qmax = _qrange(bits)
    for ratio in clip_grid:
        if symmetric:
            amax = torch.maximum(lo0.abs(), hi0.abs()) * ratio
            scale = (amax / ((qmax - qmin) / 2)).clamp_min(1e-08).to(torch.bfloat16).float().clamp_min(1e-08)
            zero = None
        else:
            scale, zero = _asym_params(lo0 * ratio, hi0 * ratio, bits)
        q = _quantize_with(wg, scale, zero, bits)
        deq = (q - zero) * scale if zero is not None else q * scale
        err = (deq - wg).pow(2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best = (err, (q, scale, zero))
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            q0, s0, z0 = best
            best = (torch.where(take, q, q0), torch.where(take, scale, s0), None if zero is None else torch.where(take, zero, z0))
    q, scale, zero = best
    return GroupQuant(q=q.reshape(out, inn).to(torch.int8), scale=scale.reshape(out, g).to(torch.bfloat16), zero=None if zero is None else zero.reshape(out, g).to(torch.int8), bits=bits, group_size=group_size)
DEFAULT_CLIP_GRID = (1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.79, 0.76)

def sdpa_ctx(knob: str):
    import contextlib
    if os.environ.get(knob, '') != 'cudnn' or not torch.cuda.is_available():
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    order = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    return sdpa_kernel(order, set_priority=True)
