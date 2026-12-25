import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
if triton is not None:
    V_MIN_LOG2, V_PER_OCTAVE = (tl.constexpr(-60.0), tl.constexpr(5.0))
    _MAGIC = tl.constexpr(12582912.0)

    @triton.jit
    def _rint(x):
        return x + _MAGIC - _MAGIC

    @triton.jit
    def _bf16(x):
        b = x.to(tl.uint32, bitcast=True)
        b = b + 32767 + (b >> 16 & 1) & 4294901760
        return b.to(tl.float32, bitcast=True)

    @triton.jit
    def _spike(SG, NG, FUSE: tl.constexpr):
        sg = tl.load(SG)
        if FUSE:
            sg = tl.minimum(sg, 1.0 / (tl.load(NG) + 1e-06))
        return sg

    @triton.jit(do_not_specialize=['seed'])
    def _update_kernel(X, M, V, Q, Gr, S, SM, SV, S0, Z, COL, DC, DR, LR, LRS, C1, C2, SG, NG, seed, n, lo, hi, b1, b2, unit, has_col: tl.constexpr, BLOCK: tl.constexpr, NCH: tl.constexpr, FUSE: tl.constexpr, WRITE_Q: tl.constexpr=True, SKIP_SCALE: tl.constexpr=False, V32: tl.constexpr=False, GL=None, HAS_GL: tl.constexpr=False, RHO=0.0, HAS_SAM: tl.constexpr=False):
        row = tl.program_id(0)
        lr, lrs, c1, c2 = (tl.load(LR), tl.load(LRS), tl.load(C1), tl.load(C2))
        if HAS_GL:
            fg = tl.load(GL + row)
            lr = lr * fg
            lrs = lrs * fg
        sg = _spike(SG, NG, FUSE)
        s, sm, sv, s0, z = (tl.load(S + row), tl.load(SM + row), tl.load(SV + row), tl.load(S0 + row), tl.load(Z + row))
        if FUSE:
            dr = tl.rand(seed, n + row)
        else:
            dr = tl.load(DR + row)
        sb = _bf16(s)
        base0 = s0 * unit
        offs = tl.arange(0, BLOCK)
        gs = 0.0
        for c in tl.static_range(0 if SKIP_SCALE else NCH):
            k = c * BLOCK + offs
            msk = k < n
            col = tl.load(COL + k, mask=msk, other=1.0) if has_col else 1.0
            xq = tl.load(X + row * n + k, mask=msk, other=0).to(tl.float32)
            g = tl.load(Gr + row * n + k, mask=msk, other=0.0).to(tl.float32) * sg
            W = xq * (s0 * col * unit)
            t = sb * col
            x = W / t + z
            r = tl.minimum(tl.maximum(_rint(x), lo), hi)
            inside = (x >= lo - 0.5) & (x <= hi + 0.5)
            gs += tl.sum(tl.where(msk, g * tl.where(inside, r - x, r - z) * col, 0.0), axis=0)
        if SKIP_SCALE:
            sm2, sv2, s2 = (sm, sv, s)
        else:
            sm2 = sm * b1 + gs * (1 - b1)
            sv2 = sv * b2 + gs * gs * (1 - b2)
            s2 = tl.maximum(s - lrs * (sm2 / c1) / (tl.sqrt(sv2 / c2) + 1e-08), 1e-07)
        t2b = _bf16(s2)
        for c in tl.static_range(NCH):
            k = c * BLOCK + offs
            msk = k < n
            col = tl.load(COL + k, mask=msk, other=1.0) if has_col else 1.0
            xq = tl.load(X + row * n + k, mask=msk, other=0).to(tl.float32)
            g = tl.load(Gr + row * n + k, mask=msk, other=0.0).to(tl.float32) * sg
            m = tl.load(M + row * n + k, mask=msk, other=0.0).to(tl.float32)
            v = tl.load(V + row * n + k, mask=msk, other=0).to(tl.float32)
            if FUSE:
                dc = tl.rand(seed, k)
            else:
                dc = tl.load(DC + k, mask=msk, other=0.0)
            d = dc + dr
            dither = d - tl.floor(d) - 0.5
            base = s0 * col * unit
            W = xq * base
            t = sb * col
            x = W / t + z
            inside = (x >= lo - 0.5) & (x <= hi + 0.5)
            gw = g * inside.to(tl.float32)
            mn = m * b1 + gw * (1 - b1)
            old = v if V32 else tl.where(v == 0, 0.0, tl.exp2(v * (1.0 / V_PER_OCTAVE) + V_MIN_LOG2))
            vn = old * b2 + gw * gw * (1 - b2)
            W2 = W - lr * (mn / c1) / (tl.sqrt(vn / c2) + 1e-08)
            X2 = tl.minimum(tl.maximum(_rint(W2 / base + dither), -32767.0), 32767.0)
            t2 = t2b * col
            r2 = tl.minimum(tl.maximum(_rint(X2 * base / t2 + z), lo), hi)
            qn = (r2 - z) * t2
            if HAS_SAM:
                qn = qn + RHO * t2 * tl.minimum(tl.maximum(mn / c1 / (tl.sqrt(vn / c2) + 1e-08), -1.0), 1.0)
            vmin = tl.exp2(V_MIN_LOG2)
            venc = tl.minimum(tl.maximum(_rint((tl.log2(tl.maximum(vn, vmin)) - V_MIN_LOG2) * V_PER_OCTAVE - dither), 1.0), 255.0)
            venc = tl.where(vn < vmin, 0.0, venc)
            tl.store(X + row * n + k, X2.to(tl.int16), mask=msk)
            tl.store(M + row * n + k, _bf16(mn).to(tl.bfloat16), mask=msk)
            if V32:
                tl.store(V + row * n + k, vn, mask=msk)
            else:
                tl.store(V + row * n + k, venc.to(tl.uint8), mask=msk)
            if WRITE_Q:
                tl.store(Q + row * n + k, _bf16(qn).to(tl.bfloat16), mask=msk)
        tl.store(S + row, s2)
        tl.store(SM + row, sm2)
        tl.store(SV + row, sv2)

    @triton.jit(do_not_specialize=['seed'])
    def _update_rows_kernel(X, M, V, Q, Gr, S, SM, SV, S0, Z, COL, DC, DR, LR, LRS, C1, C2, SG, NG, seed, nrows, n, lo, hi, b1, b2, unit, has_col: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr, FUSE: tl.constexpr, WRITE_Q: tl.constexpr=True, V32: tl.constexpr=False, GL=None, HAS_GL: tl.constexpr=False, RHO=0.0, HAS_SAM: tl.constexpr=False, IR=None, SAM_L2: tl.constexpr=False):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        rm = rows < nrows
        k = tl.arange(0, BLOCK)
        km = k < n
        msk = rm[:, None] & km[None, :]
        idx = rows[:, None] * n + k[None, :]
        lr, lrs, c1, c2 = (tl.load(LR), tl.load(LRS), tl.load(C1), tl.load(C2))
        sg = _spike(SG, NG, FUSE)
        s = tl.load(S + rows, mask=rm, other=1.0)
        sm = tl.load(SM + rows, mask=rm, other=0.0)
        sv = tl.load(SV + rows, mask=rm, other=0.0)
        s0 = tl.load(S0 + rows, mask=rm, other=1.0)
        z = tl.load(Z + rows, mask=rm, other=0.0)
        if FUSE:
            dr = tl.rand(seed, n + rows)
        else:
            dr = tl.load(DR + rows, mask=rm, other=0.0)
        col = tl.load(COL + k, mask=km, other=1.0)[None, :] if has_col else 1.0
        sb = _bf16(s)
        xq = tl.load(X + idx, mask=msk, other=0).to(tl.float32)
        g = tl.load(Gr + idx, mask=msk, other=0.0).to(tl.float32) * sg
        m = tl.load(M + idx, mask=msk, other=0.0).to(tl.float32)
        v = tl.load(V + idx, mask=msk, other=0).to(tl.float32)
        base = s0[:, None] * col * unit
        W = xq * base
        t = sb[:, None] * col
        zz = z[:, None]
        x = W / t + zz
        r = tl.minimum(tl.maximum(_rint(x), lo), hi)
        inside = (x >= lo - 0.5) & (x <= hi + 0.5)
        gs = tl.sum(tl.where(msk, g * tl.where(inside, r - x, r - zz) * col, 0.0), axis=1)
        sm2 = sm * b1 + gs * (1 - b1)
        sv2 = sv * b2 + gs * gs * (1 - b2)
        fg = tl.load(GL + rows, mask=rm, other=1.0) if HAS_GL else 1.0
        s2 = tl.maximum(s - lrs * fg * (sm2 / c1) / (tl.sqrt(sv2 / c2) + 1e-08), 1e-07)
        if FUSE:
            dcol = tl.rand(seed, k)
        else:
            dcol = tl.load(DC + k, mask=km, other=0.0)
        d = dcol[None, :] + dr[:, None]
        dither = d - tl.floor(d) - 0.5
        gw = g * inside.to(tl.float32)
        mn = m * b1 + gw * (1 - b1)
        old = v if V32 else tl.where(v == 0, 0.0, tl.exp2(v * (1.0 / V_PER_OCTAVE) + V_MIN_LOG2))
        vn = old * b2 + gw * gw * (1 - b2)
        lrw = (lr * fg)[:, None] if HAS_GL else lr
        W2 = W - lrw * (mn / c1) / (tl.sqrt(vn / c2) + 1e-08)
        X2 = tl.minimum(tl.maximum(_rint(W2 / base + dither), -32767.0), 32767.0)
        t2 = _bf16(s2)[:, None] * col
        r2 = tl.minimum(tl.maximum(_rint(X2 * base / t2 + zz), lo), hi)
        qn = (r2 - zz) * t2
        if HAS_SAM:
            if SAM_L2:
                graw = tl.load(Gr + idx, mask=msk, other=0.0).to(tl.float32) * inside.to(tl.float32)
                qn = qn + RHO * t2 * tl.minimum(tl.maximum(graw * tl.load(IR), -3.0), 3.0)
            else:
                qn = qn + RHO * t2 * tl.minimum(tl.maximum(mn / c1 / (tl.sqrt(vn / c2) + 1e-08), -1.0), 1.0)
        vmin = tl.exp2(V_MIN_LOG2)
        venc = tl.minimum(tl.maximum(_rint((tl.log2(tl.maximum(vn, vmin)) - V_MIN_LOG2) * V_PER_OCTAVE - dither), 1.0), 255.0)
        venc = tl.where(vn < vmin, 0.0, venc)
        tl.store(X + idx, X2.to(tl.int16), mask=msk)
        tl.store(M + idx, _bf16(mn).to(tl.bfloat16), mask=msk)
        if V32:
            tl.store(V + idx, vn, mask=msk)
        else:
            tl.store(V + idx, venc.to(tl.uint8), mask=msk)
        if WRITE_Q:
            tl.store(Q + idx, _bf16(qn).to(tl.bfloat16), mask=msk)
        tl.store(S + rows, s2, mask=rm)
        tl.store(SM + rows, sm2, mask=rm)
        tl.store(SV + rows, sv2, mask=rm)

    @triton.jit(do_not_specialize=['seed'])
    def _uniforms_kernel(OUT, seed, total, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(OUT + i, tl.rand(seed, i), mask=i < total)

    @triton.jit
    def _sumsq_kernel(G, OUT, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        g = tl.load(G + i, mask=i < n, other=0.0).to(tl.float32)
        tl.store(OUT + tl.program_id(0), tl.sum(g * g, axis=0))

def grad_norm(g: torch.Tensor) -> torch.Tensor:
    flat = g.reshape(-1)
    BLOCK = 8192
    nb = triton.cdiv(flat.numel(), BLOCK)
    part = torch.empty(nb, device=g.device, dtype=torch.float32)
    _sumsq_kernel[nb,](flat, part, flat.numel(), BLOCK=BLOCK, num_warps=8)
    return part.sum().sqrt()
ROWS = int(__import__('os').environ.get('SN56_TRITON_ROWS', '8'))
WARPS = int(__import__('os').environ.get('SN56_TRITON_WARPS', '4'))

def step_triton(X, m, v, q, g, s, sm, sv, s0, z, col, d_col, d_row, lo, hi, lr, lrs, b1, b2, c1, c2, sg, unit, n_g=None, seed=None, write_q=True, frozen_steps=False, gl=None, sam=0.0, sam_ir=None):
    o, G, n = X.shape
    fuse = seed is not None
    has_col = col.numel() > 1
    colv = col.reshape(-1).contiguous() if has_col else col
    as0 = lambda t: t.reshape(()) if torch.is_tensor(t) else torch.tensor(float(t), device=X.device)
    sg0 = as0(sg)
    ng = as0(n_g) if fuse else sg0
    dc = sg0 if fuse else d_col.reshape(-1).contiguous()
    dr = sg0 if fuse else d_row.reshape(-1).contiguous()
    sd = int(seed) if fuse else 0
    if n <= 256:
        BLOCK = triton.next_power_of_2(n)
        _update_rows_kernel[triton.cdiv(o * G, ROWS),](X, m, v, q, g.contiguous(), s, sm, sv, s0, z, colv, dc, dr, as0(lr), as0(lrs), as0(c1), as0(c2), sg0, ng, sd, o * G, n, float(lo), float(hi), float(b1), float(b2), float(unit), has_col=has_col, ROWS=ROWS, BLOCK=BLOCK, FUSE=fuse, WRITE_Q=write_q, V32=v.dtype == torch.float32, num_warps=WARPS, GL=gl if gl is not None else sg0, HAS_GL=gl is not None, RHO=float(sam), HAS_SAM=sam > 0, IR=as0(sam_ir) if sam_ir is not None else sg0, SAM_L2=sam_ir is not None)
        return
    if sam_ir is not None:
        raise NotImplementedError('SN56_SAM_L2: fixed formats (groups <= 256) only')
    BLOCK = min(triton.next_power_of_2(n), 2048)
    _update_kernel[o * G,](X, m, v, q, g.contiguous(), s, sm, sv, s0, z, colv, dc, dr, as0(lr), as0(lrs), as0(c1), as0(c2), sg0, ng, sd, n, float(lo), float(hi), float(b1), float(b2), float(unit), has_col=has_col, BLOCK=BLOCK, NCH=triton.cdiv(n, BLOCK), FUSE=fuse, WRITE_Q=write_q, SKIP_SCALE=bool(frozen_steps), V32=v.dtype == torch.float32, num_warps=4 if BLOCK <= 256 else 8, GL=gl if gl is not None else sg0, HAS_GL=gl is not None, RHO=float(sam), HAS_SAM=sam > 0)

def uniforms(seed: int, total: int, device) -> torch.Tensor:
    out = torch.empty(total, dtype=torch.float32, device=device)
    _uniforms_kernel[triton.cdiv(total, 1024),](out, int(seed), total, BLOCK=1024)
    return out
