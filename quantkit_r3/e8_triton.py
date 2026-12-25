import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
if triton is not None:
    _MAGIC = tl.constexpr(12582912.0)

    @triton.jit
    def _rint8(x):
        return x + _MAGIC - _MAGIC

    @triton.jit
    def _bf16r(x):
        b = x.to(tl.uint32, bitcast=True)
        b = b + 32767 + (b >> 16 & 1) & 4294901760
        return b.to(tl.float32, bitcast=True)

    @triton.jit
    def _d8(y, ARGMAX: tl.constexpr):
        r = _rint8(y)
        ssum = tl.sum(r, axis=0)
        odd = ssum - 2.0 * tl.floor(ssum * 0.5) != 0
        d = y - r
        ad = tl.abs(d)
        rowi = tl.arange(0, 8)[:, None]
        if ARGMAX:
            k = tl.argmax(ad, axis=0, tie_break_left=True)
        else:
            mx = tl.max(ad, axis=0)
            k = tl.min(tl.where(ad == mx[None, :], rowi, 8), axis=0)
        hit = (rowi == k[None, :]) & odd[None, :]
        return tl.where(hit, r + tl.where(d >= 0, 1.0, -1.0), r)

    @triton.jit
    def _e8_requant_kernel(X, S0, SC, COL, Q, n, unit, lim, has_col: tl.constexpr, BLOCK: tl.constexpr, ARGMAX: tl.constexpr):
        s = tl.program_id(0)
        k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        km = k < n
        rows = s * 8 + tl.arange(0, 8)
        msk = (rows[:, None] >= 0) & km[None, :]
        idx = rows[:, None] * n + k[None, :]
        xq = tl.load(X + idx, mask=msk, other=0).to(tl.float32)
        s0 = tl.load(S0 + rows)
        sb = _bf16r(tl.load(SC + rows))
        if has_col:
            col = tl.load(COL + k, mask=km, other=1.0)[None, :]
            base = s0[:, None] * col * unit
            t = sb[:, None] * col
        else:
            base = s0[:, None] * unit + tl.zeros([8, BLOCK], tl.float32)
            t = sb[:, None] + tl.zeros([8, BLOCK], tl.float32)
        x = tl.minimum(tl.maximum(xq * base / t, -lim), lim)
        a = _d8(x, ARGMAX)
        b = _d8(x - 0.5, ARGMAX) + 0.5
        da = tl.sum((x - a) * (x - a), axis=0)
        db = tl.sum((x - b) * (x - b), axis=0)
        P = tl.where((db < da)[None, :], b, a)
        tl.store(Q + idx, _bf16r(P * t).to(tl.bfloat16), mask=msk)

    @triton.jit
    def _e8_fq_kernel(W, SB, COL, OUT, n, lim, has_col: tl.constexpr, BLOCK: tl.constexpr, ARGMAX: tl.constexpr):
        s = tl.program_id(0)
        k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        km = k < n
        rows = s * 8 + tl.arange(0, 8)
        msk = (rows[:, None] >= 0) & km[None, :]
        idx = rows[:, None] * n + k[None, :]
        w = tl.load(W + idx, mask=msk, other=0.0)
        sb = _bf16r(tl.load(SB + rows))
        if has_col:
            t = sb[:, None] * tl.load(COL + k, mask=km, other=1.0)[None, :]
        else:
            t = sb[:, None] + tl.zeros([8, BLOCK], tl.float32)
        x = tl.minimum(tl.maximum(w / t, -lim), lim)
        a = _d8(x, ARGMAX)
        b = _d8(x - 0.5, ARGMAX) + 0.5
        da = tl.sum((x - a) * (x - a), axis=0)
        db = tl.sum((x - b) * (x - b), axis=0)
        P = tl.where((db < da)[None, :], b, a)
        tl.store(OUT + idx, _bf16r(P * t).to(tl.bfloat16), mask=msk)

def e8_fq(W: torch.Tensor, scale: torch.Tensor, col, lim: float=62.0, block: int=128, argmax: bool=False) -> torch.Tensor:
    o, n = W.shape
    out = torch.empty(o, n, dtype=torch.bfloat16, device=W.device)
    has_col = col is not None and col.numel() > 1
    colv = col.reshape(-1).contiguous().float() if has_col else scale.new_ones(1).float()
    grid = (o // 8, triton.cdiv(n, block))
    _e8_fq_kernel[grid](W.contiguous().float(), scale.reshape(-1).contiguous().float(), colv, out, n, float(lim), has_col=has_col, BLOCK=block, ARGMAX=argmax)
    return out

def e8_requant(X: torch.Tensor, s0: torch.Tensor, scale: torch.Tensor, col: torch.Tensor, unit: float, weight: torch.Tensor, lim: float=62.0, block: int=0, argmax: bool | None=None) -> None:
    o = X.shape[0]
    n = X.numel() // o
    has_col = col.numel() > 1
    colv = col.reshape(-1).contiguous().float() if has_col else col.float()
    import os
    block = block or int(os.environ.get('SN56_E8_BLOCK', '128'))
    argmax = os.environ.get('SN56_E8_ARGMAX', '0') == '1' if argmax is None else argmax
    grid = (o // 8, triton.cdiv(n, block))
    _e8_requant_kernel[grid](X, s0.reshape(-1).contiguous().float(), scale.reshape(-1).contiguous().float(), colv, weight, n, float(unit), float(lim), has_col=has_col, BLOCK=block, ARGMAX=argmax, num_warps=int(os.environ.get('SN56_E8_WARPS', '4')))
