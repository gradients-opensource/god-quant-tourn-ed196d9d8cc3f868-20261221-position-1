import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
_TILE = 1024

@triton.jit
def _logits(x, scale: tl.constexpr, cap: tl.constexpr):
    y = x * scale
    if cap > 0.0:
        y = cap * libdevice.tanh(y / cap)
    return y

@triton.jit
def _statistics(S, T, P, width: tl.constexpr, tiles: tl.constexpr, block: tl.constexpr, scale: tl.constexpr, cap: tl.constexpr):
    row, tile = (tl.program_id(0), tl.program_id(1))
    cols = tile * block + tl.arange(0, block)
    valid = cols < width
    index = row * width + cols
    s = tl.load(S + index, valid, 0).to(tl.float32)
    t = tl.load(T + index, valid, 0).to(tl.float32)
    s = tl.where(valid, _logits(s, scale, cap), float('-inf'))
    t = tl.where(valid, _logits(t, scale, cap), float('-inf'))
    sm, tm = (tl.max(s, 0), tl.max(t, 0))
    te = tl.exp(t - tm)
    delta = tl.where(valid, t - s, 0.0)
    offset = (row * tiles + tile) * 5
    tl.store(P + offset, sm)
    tl.store(P + offset + 1, tl.sum(tl.exp(s - sm), 0))
    tl.store(P + offset + 2, tm)
    tl.store(P + offset + 3, tl.sum(te, 0))
    tl.store(P + offset + 4, tl.sum(te * delta, 0))

@triton.jit
def _finish(S, P, Y, LS, LT, CE, KL, width: tl.constexpr, tiles: tl.constexpr, block: tl.constexpr, scale: tl.constexpr, cap: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, block)
    off = (row * tiles + i) * 5
    sm = tl.load(P + off, i < tiles, float('-inf'))
    se = tl.load(P + off + 1, i < tiles, 0.0)
    tm = tl.load(P + off + 2, i < tiles, float('-inf'))
    te = tl.load(P + off + 3, i < tiles, 0.0)
    weighted_delta = tl.load(P + off + 4, i < tiles, 0.0)
    smx, tmx = (tl.max(sm, 0), tl.max(tm, 0))
    t_factor = tl.exp(tm - tmx)
    t_sum = tl.sum(te * t_factor, 0)
    slse = smx + tl.log(tl.sum(se * tl.exp(sm - smx), 0))
    tlse = tmx + tl.log(t_sum)
    label = tl.load(Y + row)
    label_logit = tl.load(S + row * width + label).to(tl.float32)
    tl.store(LS + row, slse)
    tl.store(LT + row, tlse)
    tl.store(CE + row, slse - _logits(label_logit, scale, cap))
    tl.store(KL + row, tl.sum(weighted_delta * t_factor, 0) / t_sum + (slse - tlse))

@triton.jit
def _gradient(S, T, Y, LS, LT, GCE, GKL, G, width: tl.constexpr, block: tl.constexpr, scale: tl.constexpr, cap: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    off = row * width + col
    s = tl.load(S + off, col < width, 0).to(tl.float32)
    t = tl.load(T + off, col < width, 0).to(tl.float32)
    sp = tl.exp(_logits(s, scale, cap) - tl.load(LS + row))
    tp = tl.exp(_logits(t, scale, cap) - tl.load(LT + row))
    gce, gkl = (tl.load(GCE + row), tl.load(GKL + row))
    dz = (gce + gkl) * sp - gkl * tp - tl.where(col == tl.load(Y + row), gce, 0.0)
    if cap > 0.0:
        tnh = libdevice.tanh(s * scale / cap)
        dz *= 1.0 - tnh * tnh
    tl.store(G + off, dz * scale, col < width)

@torch.library.custom_op('sn56_head_loss::stats', mutates_args=())
def _stats(s: torch.Tensor, t: torch.Tensor, targets: torch.Tensor, scale: float, cap: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, width = s.shape
    tiles = triton.cdiv(width, _TILE)
    partial = s.new_empty((rows, tiles, 5), dtype=torch.float32)
    ce, kl, ls, lt = (s.new_empty((rows,), dtype=torch.float32) for _ in range(4))
    _statistics[rows, tiles](s, t, partial, width, tiles, _TILE, scale, cap, num_warps=4)
    _finish[rows,](s, partial, targets, ls, lt, ce, kl, width, tiles, triton.next_power_of_2(tiles), scale, cap, num_warps=4)
    return (ce, kl, ls, lt)

@_stats.register_fake
def _stats_fake(s, t, targets, scale, cap):
    return tuple((s.new_empty((s.shape[0],), dtype=torch.float32) for _ in range(4)))

@torch.library.custom_op('sn56_head_loss::gradient', mutates_args=())
def _backward(s: torch.Tensor, t: torch.Tensor, targets: torch.Tensor, ls: torch.Tensor, lt: torch.Tensor, gce: torch.Tensor, gkl: torch.Tensor, scale: float, cap: float) -> torch.Tensor:
    rows, width = s.shape
    out = torch.empty_like(s)
    _gradient[rows, triton.cdiv(width, _TILE)](s, t, targets, ls, lt, gce.contiguous(), gkl.contiguous(), out, width, _TILE, scale, cap, num_warps=4)
    return out

@_backward.register_fake
def _backward_fake(s, t, targets, ls, lt, gce, gkl, scale, cap):
    return torch.empty_like(s)

def _save(ctx, inputs, output):
    s, t, targets, ctx.scale, ctx.cap = inputs
    _, _, ls, lt = output
    ctx.mark_non_differentiable(ls, lt)
    ctx.save_for_backward(s, t, targets, ls, lt)

def _grad(ctx, gce, gkl, _dls, _dlt):
    result = _backward(*ctx.saved_tensors, gce, gkl, ctx.scale, ctx.cap)
    return (result, None, None, None, None)
_stats.register_autograd(_grad, setup_context=_save)

def chunk_losses(Ws, Wt, hs, ht, targets, weights, logit_scale, softcap, _ce_nll, labels, _want_positions):
    from quantkit_r3.qat import _CE_LABELS_ONLY
    s = F.linear(hs, Ws)
    with torch.no_grad():
        t = F.linear(ht, Wt)
    ce, kl, _, _ = _stats(s, t, targets, logit_scale, softcap or 0.0)
    if _CE_LABELS_ONLY and labels is not None:
        ce = ce * labels if labels.is_floating_point() else torch.where(labels, ce, torch.zeros_like(ce))
    ce = (weights * ce).sum()
    return (ce, (weights * kl).sum(), ce.detach() * 0)
