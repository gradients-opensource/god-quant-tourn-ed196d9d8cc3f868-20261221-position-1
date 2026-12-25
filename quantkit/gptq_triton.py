import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
if triton is not None:
    _MAGIC = tl.constexpr(12582912.0)

    @triton.jit
    def _rint(x):
        return x + _MAGIC - _MAGIC

    @triton.jit
    def _bf16r(x):
        b = x.to(tl.uint32, bitcast=True)
        b = b + 32767 + (b >> 16 & 1) & 4294901760
        return b.to(tl.float32, bitcast=True)

    @triton.jit
    def _gptq_block_kernel(W, HI, Q, D, E, S, Z, R, rows, NCLIP: tl.constexpr, QMIN: tl.constexpr, QMAX: tl.constexpr, MODE_CT: tl.constexpr, N: tl.constexpr, GROUP: tl.constexpr, BR: tl.constexpr):
        b = tl.program_id(0)
        r0 = tl.program_id(1) * BR
        ri = r0 + tl.arange(0, BR)
        ci = tl.arange(0, N)
        rmask = ri < rows
        off = b * rows * N + ri[:, None] * N + ci[None, :]
        tile = tl.load(W + off, mask=rmask[:, None], other=0.0)
        qt = tl.zeros([BR, N], dtype=tl.float32)
        dt = tl.zeros([BR, N], dtype=tl.float32)
        et = tl.zeros([BR, N], dtype=tl.float32)
        scale = tl.zeros([BR], dtype=tl.float32)
        zero = tl.zeros([BR], dtype=tl.float32)
        G: tl.constexpr = N // GROUP
        hb = HI + b * N * N
        for i in range(N):
            if i % GROUP == 0:
                gm = (ci[None, :] >= i) & (ci[None, :] < i + GROUP)
                lo0 = tl.min(tl.where(gm, tile, float('inf')), axis=1)
                hi0 = tl.max(tl.where(gm, tile, float('-inf')), axis=1)
                best_e = tl.full([BR], float('inf'), tl.float32)
                best_s = tl.zeros([BR], dtype=tl.float32)
                best_z = tl.zeros([BR], dtype=tl.float32)
                for c in range(NCLIP):
                    ratio = tl.load(R + c)
                    if MODE_CT:
                        lo = tl.minimum(lo0 * ratio, 0.0)
                        hi = tl.maximum(hi0 * ratio, 0.0)
                        s = _bf16r(tl.maximum((hi - lo) / (QMAX - QMIN), 1e-08))
                        s = tl.maximum(s, 1e-08)
                        z = tl.minimum(tl.maximum(_rint(QMIN - lo / s), QMIN), QMAX)
                        q = tl.minimum(tl.maximum(_rint(tile / s[:, None] + z[:, None]), QMIN), QMAX)
                        dq = (q - z[:, None]) * s[:, None]
                    else:
                        mid = (lo0 + hi0) / 2
                        lo = mid + (lo0 - mid) * ratio
                        hi = mid + (hi0 - mid) * ratio
                        z = lo.to(tl.float16).to(tl.float32)
                        s = ((hi - z) / (QMAX * 1.0)).to(tl.float16).to(tl.float32)
                        safe = tl.where(s > 0, s, 1.0)
                        q = tl.minimum(tl.maximum(_rint((tile - z[:, None]) / safe[:, None]), 0.0), QMAX)
                        dq = q * s[:, None] + z[:, None]
                    err = tl.sum(tl.where(gm, (dq - tile) * (dq - tile), 0.0), axis=1)
                    take = err < best_e
                    best_e = tl.where(take, err, best_e)
                    best_s = tl.where(take, s, best_s)
                    best_z = tl.where(take, z, best_z)
                scale = best_s
                zero = best_z
                gi = i // GROUP
                tl.store(S + b * rows * G + ri * G + gi, scale, mask=rmask)
                tl.store(Z + b * rows * G + ri * G + gi, zero, mask=rmask)
            sel = ci[None, :] == i
            w = tl.sum(tl.where(sel, tile, 0.0), axis=1)
            if MODE_CT:
                q = tl.minimum(tl.maximum(_rint(w / scale + zero), QMIN), QMAX)
                dq = (q - zero) * scale
            else:
                safe = tl.where(scale > 0, scale, 1.0)
                q = tl.minimum(tl.maximum(_rint((w - zero) / safe), 0.0), QMAX)
                dq = q * scale + zero
            d = tl.load(hb + i * N + i)
            e = (w - dq) / d
            hrow = tl.load(hb + i * N + ci)
            tile = tile - tl.where(ci[None, :] >= i, e[:, None] * hrow[None, :], 0.0)
            qt = tl.where(sel, q[:, None], qt)
            dt = tl.where(sel, dq[:, None], dt)
            et = tl.where(sel, e[:, None], et)
        tl.store(Q + off, qt, mask=rmask[:, None])
        tl.store(D + off, dt, mask=rmask[:, None])
        tl.store(E + off, et, mask=rmask[:, None])

def gptq_block(W1: torch.Tensor, Hinv1: torch.Tensor, group: int, bits: int, mode: str, clip_grid, br: int=16):
    B, rows, n = W1.shape
    W1 = W1.contiguous().float()
    Hinv1 = Hinv1.contiguous().float()
    Q1, D1, E1 = (torch.empty_like(W1), torch.empty_like(W1), torch.empty_like(W1))
    S1 = torch.empty(B, rows, n // group, device=W1.device)
    Z1 = torch.empty_like(S1)
    ratios = torch.tensor([float(r) for r in clip_grid], device=W1.device, dtype=torch.float32)
    if mode == 'ct':
        qmin, qmax = (-(1 << bits - 1), (1 << bits - 1) - 1)
    else:
        qmin, qmax = (0, (1 << bits) - 1)
    grid = (B, triton.cdiv(rows, br))
    _gptq_block_kernel[grid](W1, Hinv1, Q1, D1, E1, S1, Z1, ratios, rows, NCLIP=len(clip_grid), QMIN=float(qmin), QMAX=float(qmax), MODE_CT=mode == 'ct', N=n, GROUP=group, BR=br)
    return (Q1, D1, S1, Z1, E1)
