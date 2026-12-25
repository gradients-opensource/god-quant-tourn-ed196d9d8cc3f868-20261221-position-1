"""W2 forward KL and W3 skew KL with a shared conditional non-target term."""
from quantkit.distill import reduce_losses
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
    # Subtract finite padded logits before masking the two reductions.
    s = _logits(s, scale, cap)
    t = _logits(t, scale, cap)
    delta = t - s
    s = tl.where(valid, s, float('-inf'))
    t = tl.where(valid, t, float('-inf'))
    sm = tl.max(s, 0)
    tm = tl.max(t, 0)
    te = tl.exp(t - tm)
    offset = (row * tiles + tile) * 5
    tl.store(P + offset, sm)
    tl.store(P + offset + 1, tl.sum(tl.exp(s - sm), 0))
    tl.store(P + offset + 2, tm)
    tl.store(P + offset + 3, tl.sum(te, 0))
    tl.store(P + offset + 4, tl.sum(te * delta, 0))

@triton.jit
def _finish(S, T, P, Y, LS, LT, CE, KL, META, bits: tl.constexpr, width: tl.constexpr, tiles: tl.constexpr, block: tl.constexpr, scale: tl.constexpr, cap: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, block)
    off = (row * tiles + i) * 5
    sm = tl.load(P + off, i < tiles, float('-inf'))
    se = tl.load(P + off + 1, i < tiles, 0.0)
    tm = tl.load(P + off + 2, i < tiles, float('-inf'))
    te = tl.load(P + off + 3, i < tiles, 0.0)
    weighted_delta = tl.load(P + off + 4, i < tiles, 0.0)
    smx = tl.max(sm, 0)
    tmx = tl.max(tm, 0)
    t_factor = tl.exp(tm - tmx)
    t_sum = tl.sum(te * t_factor, 0)
    slse = smx + tl.log(tl.sum(se * tl.exp(sm - smx), 0))
    tlse = tmx + tl.log(t_sum)
    label = tl.load(Y + row)
    label_logit = tl.load(S + row * width + label).to(tl.float32)
    tl.store(LS + row, slse)
    tl.store(LT + row, tlse)
    tl.store(CE + row, slse - _logits(label_logit, scale, cap))
    # The binary KL of the observed token leaves the conditional KL
    # over the other tokens weighted by the remaining teacher mass.
    full = tl.sum(weighted_delta * t_factor, 0) / t_sum + (slse - tlse)
    top = label
    lp = _logits(tl.load(T + row * width + top).to(tl.float32), scale, cap) - tlse
    lq = _logits(tl.load(S + row * width + top).to(tl.float32), scale, cap) - slse
    p = tl.exp(lp)
    a = tl.maximum(1.0 - p, 1.e-7)
    b = tl.maximum(1.0 - tl.exp(lq), 1.e-7)
    binary = p * (lp - lq) + a * (tl.log(a) - tl.log(b))
    # Skip near-deterministic FP32 cancellations. Bound the amplification
    # relative to the ordinary teacher contribution on non-top logits.
    gain = tl.where((a >= 0.0001) & (b >= 0.0001), 0.5 * p / tl.maximum(0.1, a), 0.0)
    nt = gain * (full - binary)
    if bits == 2:
        tl.store(KL + row, full + nt)
        # Teacher top probability is 1/t_sum. Reuse the softmax normalizer.
        tl.store(META + row * 4 + 3, t_sum)
    else:
        tl.store(KL + row, nt)
    tl.store(META + row * 4, top)
    tl.store(META + row * 4 + 1, gain * a / b)
    tl.store(META + row * 4 + 2, gain)

@triton.jit
def _skew_tiles(S,T,LS,LT,P,width: tl.constexpr,tiles: tl.constexpr,block: tl.constexpr,scale: tl.constexpr,cap: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    i = tile * block + tl.arange(0,block)
    idx = row * width + i
    s = tl.load(S+idx, i<width, 0).to(tl.float32)
    t = tl.load(T+idx, i<width, 0).to(tl.float32)
    lt = _logits(t,scale,cap)-tl.load(LT+row)
    ls = _logits(s,scale,cap)-tl.load(LS+row)
    p = tl.exp(lt)
    q = tl.exp(ls)
    m = tl.maximum(.1*p+.9*q,1.e-30)
    off = (row*tiles+tile)*5
    tl.store(P+off,tl.sum(tl.where(i<width,p*(lt-tl.log(m)),0.),0))
    tl.store(P+off+1,tl.sum(tl.where(i<width,p*(.9*q/m),0.),0))

@triton.jit
def _skew_sum(P,KL,META,tiles: tl.constexpr,block: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0,block)
    off = (row*tiles+i)*5
    k = tl.load(P+off,i<tiles,0.)
    h = tl.load(P+off+1,i<tiles,0.)
    tl.store(KL+row,tl.load(KL+row)+tl.sum(k,0))
    tl.store(META+row*4+3,tl.sum(h,0))

@triton.jit
def _gradient(S, T, Y, LS, LT, META, GCE, GKL, G, bits: tl.constexpr, width: tl.constexpr, block: tl.constexpr, scale: tl.constexpr, cap: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    off = row * width + col
    s = tl.load(S + off, col < width, 0).to(tl.float32)
    t = tl.load(T + off, col < width, 0).to(tl.float32)
    sp = tl.exp(_logits(s, scale, cap) - tl.load(LS + row))
    tp = tl.exp(_logits(t, scale, cap) - tl.load(LT + row))
    gce, gkl = (tl.load(GCE + row), tl.load(GKL + row))
    if bits == 2:
        dz = gce * sp + gkl * (sp - tp)
    else:
        w = tp * (.9 * sp / tl.maximum(.1 * tp + .9 * sp, 1.e-30))
        dz = gce * sp + gkl * (sp * tl.load(META + row * 4 + 3) - w)
    dz -= tl.where(col == tl.load(Y + row), gce, 0.0)
    top = tl.load(META + row * 4).to(tl.int32)
    gs = tl.load(META + row * 4 + 1)
    gt = tl.load(META + row * 4 + 2)
    dz += tl.where(col != top, gkl * (gs * sp - gt * tp), 0.0)
    if cap > 0.0:
        tnh = libdevice.tanh(s * scale / cap)
        dz *= 1.0 - tnh * tnh
    tl.store(G + off, dz * scale, col < width)

@torch.library.custom_op('sn56_distill::stats', mutates_args=())
def _stats(s: torch.Tensor, t: torch.Tensor, targets: torch.Tensor, scale: float, cap: float, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, width = s.shape
    tiles = triton.cdiv(width, _TILE)
    meta = s.new_empty((rows,4), dtype=torch.float32)
    partial = s.new_empty((rows, tiles, 5), dtype=torch.float32)
    ce, kl, ls, lt = (s.new_empty((rows,), dtype=torch.float32) for _ in range(4))
    _statistics[rows, tiles](s, t, partial, width, tiles, _TILE, scale, cap, num_warps=4)
    _finish[rows,](s, t, partial, targets, ls, lt, ce, kl, meta, bits, width, tiles, triton.next_power_of_2(tiles), scale, cap, num_warps=4)
    if bits == 3:
        _skew_tiles[rows,tiles](s,t,ls,lt,partial,width,tiles,_TILE,scale,cap,num_warps=4)
        _skew_sum[rows,](partial,kl,meta,tiles,triton.next_power_of_2(tiles),num_warps=4)
    return (ce, kl, ls, lt, meta)

@_stats.register_fake
def _stats_fake(s, t, targets, scale, cap, bits):
    return tuple((s.new_empty((s.shape[0],), dtype=torch.float32) for _ in range(4))) + (s.new_empty((s.shape[0],4), dtype=torch.float32),)

@torch.library.custom_op('sn56_distill::gradient', mutates_args=())
def _backward(s: torch.Tensor, t: torch.Tensor, targets: torch.Tensor, ls: torch.Tensor, lt: torch.Tensor, meta: torch.Tensor, gce: torch.Tensor, gkl: torch.Tensor, scale: float, cap: float, bits: int) -> torch.Tensor:
    rows, width = s.shape
    out = torch.empty_like(s)
    _gradient[rows, triton.cdiv(width, _TILE)](s, t, targets, ls, lt, meta, gce.contiguous(), gkl.contiguous(), out, bits, width, _TILE, scale, cap, num_warps=4)
    return out

@_backward.register_fake
def _backward_fake(s, t, targets, ls, lt, meta, gce, gkl, scale, cap, bits):
    return torch.empty_like(s)

def _save(ctx, inputs, output):
    s, t, targets, ctx.scale, ctx.cap, ctx.bits = inputs
    _, _, ls, lt, meta = output
    ctx.mark_non_differentiable(ls, lt, meta)
    ctx.save_for_backward(s, t, targets, ls, lt, meta)

def _grad(ctx, gce, gkl, _dls, _dlt, _dmeta):
    result = _backward(*ctx.saved_tensors, gce, gkl, ctx.scale, ctx.cap, ctx.bits)
    return (result, None, None, None, None, None)
_stats.register_autograd(_grad, setup_context=_save)

def chunk_losses(bits, Ws, Wt, hs, ht, targets, weights, logit_scale, softcap, _ce_nll, labels, _want_positions):
    s = F.linear(hs, Ws)
    with torch.no_grad():
        t = F.linear(ht, Wt)
    ce, kl, _, _, meta = _stats(s, t, targets, logit_scale, softcap or 0.0, bits)
    low_confidence = meta[:, 3] > 2. if bits == 2 else None
    return reduce_losses(ce, kl, labels, weights, low_confidence)


def w2(*args):
    return chunk_losses(2, *args)


def w3(*args):
    return chunk_losses(3, *args)
