"""The in-place update (quantkit_c72.inplace._step) as one hand-written Triton kernel: one program per (row, group).

Same arithmetic as _step, in the same order. Where a group fits one block (every fixed format: groups of 32-128), each
input is read once and the scale gradient's reduction stays in registers: ~14 bytes per weight moved (int16 latent r/w,
bf16 moment r/w, uint8 second moment r/w, bf16 gradient r, bf16 weight w) where the compiled version moved ~18 and ran
at 2.03 TB/s on an H100 (dev/update_bench.py). Freeform's one-group-per-row tensors take a two-pass loop over the row.

Opt-in (SN56_TRITON_UPDATE=1) until a GPU benchmark shows it faster. Rounding is round-half-to-even through the 1.5 * 2^23
trick (exact for |x| < 2^22; every rounded value here is far smaller), so the CPU interpreter (TRITON_INTERPRET=1)
checks it against _step."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs without triton: the compiled _step is used
    triton = None

if triton is not None:
    # Globals a @triton.jit function reads must be constexpr (the CPU interpreter does not enforce this; the compiler does).
    V_MIN_LOG2, V_PER_OCTAVE = tl.constexpr(-60.0), tl.constexpr(5.0)
    _MAGIC = tl.constexpr(12582912.0)  # 1.5 * 2**23

    @triton.jit
    def _rint(x):
        return (x + _MAGIC) - _MAGIC

    @triton.jit
    def _bf16(x):
        """fp32 -> nearest bf16 (ties to even) as fp32, by bit arithmetic: exact on GPU and in the CPU interpreter, so
        the later cast to bfloat16 is lossless whatever its rounding mode."""
        b = x.to(tl.uint32, bitcast=True)
        b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
        return b.to(tl.float32, bitcast=True)

    @triton.jit
    def _spike(SG, NG, FUSE: tl.constexpr):
        """The step's gradient scale: the lagged clip coefficient, and with FUSE the layer's own spike cap
        min(sg, 1 / (norm + 1e-6)) here instead of in three small torch kernels."""
        sg = tl.load(SG)
        if FUSE:
            sg = tl.minimum(sg, 1.0 / (tl.load(NG) + 1e-6))
        return sg

    @triton.jit(do_not_specialize=["seed"])
    def _update_kernel(X, M, V, Q, Gr, S, SM, SV, S0, Z, COL, DC, DR, LR, LRS, C1, C2, SG, NG, seed,
                       n, lo, hi, b1, b2, unit, has_col: tl.constexpr, BLOCK: tl.constexpr, NCH: tl.constexpr, FUSE: tl.constexpr,
                       WRITE_Q: tl.constexpr = True, SKIP_SCALE: tl.constexpr = False):
        row = tl.program_id(0)
        lr, lrs, c1, c2 = tl.load(LR), tl.load(LRS), tl.load(C1), tl.load(C2)
        sg = _spike(SG, NG, FUSE)
        s, sm, sv, s0, z = tl.load(S + row), tl.load(SM + row), tl.load(SV + row), tl.load(S0 + row), tl.load(Z + row)
        if FUSE:  # the dither's uniforms from Philox (offsets 0..n-1: columns, n + row: rows), not from two torch.rand
            dr = tl.rand(seed, n + row)
        else:
            dr = tl.load(DR + row)
        sb = _bf16(s)
        base0 = s0 * unit
        offs = tl.arange(0, BLOCK)
        # pass 1: the scale's LSQ gradient over the group (kept in registers when the group is one block). SKIP_SCALE
        # (frozen steps, lr of the steps 0, as freeform trains): the step stays, its moments are not touched, and the
        # second read of the latent and the gradient is saved.
        gs = 0.0
        for c in tl.static_range(0 if SKIP_SCALE else NCH):
            k = c * BLOCK + offs
            msk = k < n
            col = tl.load(COL + k, mask=msk, other=1.0) if has_col else 1.0
            xq = tl.load(X + row * n + k, mask=msk, other=0).to(tl.float32)
            g = tl.load(Gr + row * n + k, mask=msk, other=0.0).to(tl.float32) * sg
            W = xq * ((s0 * col) * unit)
            t = sb * col
            x = W / t + z
            r = tl.minimum(tl.maximum(_rint(x), lo), hi)
            inside = (x >= lo - 0.5) & (x <= hi + 0.5)
            gs += tl.sum(tl.where(msk, g * tl.where(inside, r - x, r - z) * col, 0.0), axis=0)
        if SKIP_SCALE:
            sm2, sv2, s2 = sm, sv, s
        else:
            sm2 = sm * b1 + gs * (1 - b1)
            sv2 = sv * b2 + gs * gs * (1 - b2)
            s2 = tl.maximum(s - lrs * (sm2 / c1) / (tl.sqrt(sv2 / c2) + 1e-8), 1e-7)
        t2b = _bf16(s2)
        # pass 2: Adam on the latent, dithered requantisation, the new levels' weight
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
            dither = (d - tl.floor(d)) - 0.5  # (a + b) % 1.0 - 0.5, a and b in [0, 1)
            base = (s0 * col) * unit
            W = xq * base
            t = sb * col
            x = W / t + z
            inside = (x >= lo - 0.5) & (x <= hi + 0.5)
            gw = g * inside.to(tl.float32)
            mn = m * b1 + gw * (1 - b1)
            old = tl.where(v == 0, 0.0, tl.exp2(v * (1.0 / V_PER_OCTAVE) + V_MIN_LOG2))
            vn = old * b2 + gw * gw * (1 - b2)
            W2 = W - lr * (mn / c1) / (tl.sqrt(vn / c2) + 1e-8)
            X2 = tl.minimum(tl.maximum(_rint(W2 / base + dither), -32767.0), 32767.0)
            t2 = t2b * col
            r2 = tl.minimum(tl.maximum(_rint((X2 * base) / t2 + z), lo), hi)
            qn = (r2 - z) * t2
            vmin = tl.exp2(V_MIN_LOG2)
            venc = tl.minimum(tl.maximum(_rint((tl.log2(tl.maximum(vn, vmin)) - V_MIN_LOG2) * V_PER_OCTAVE - dither), 1.0), 255.0)
            venc = tl.where(vn < vmin, 0.0, venc)
            tl.store(X + row * n + k, X2.to(tl.int16), mask=msk)
            tl.store(M + row * n + k, _bf16(mn).to(tl.bfloat16), mask=msk)
            tl.store(V + row * n + k, venc.to(tl.uint8), mask=msk)
            if WRITE_Q:  # E8 layers: quantkit_c72/e8_triton.py writes the weights right after
                tl.store(Q + row * n + k, _bf16(qn).to(tl.bfloat16), mask=msk)
        tl.store(S + row, s2)
        tl.store(SM + row, sm2)
        tl.store(SV + row, sv2)


    @triton.jit(do_not_specialize=["seed"])
    def _update_rows_kernel(X, M, V, Q, Gr, S, SM, SV, S0, Z, COL, DC, DR, LR, LRS, C1, C2, SG, NG, seed,
                            nrows, n, lo, hi, b1, b2, unit, has_col: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr, FUSE: tl.constexpr,
                            WRITE_Q: tl.constexpr = True):
        """ROWS whole groups per program (a [ROWS, BLOCK] tile, BLOCK >= n): every input read once."""
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        rm = rows < nrows
        k = tl.arange(0, BLOCK)
        km = k < n
        msk = rm[:, None] & km[None, :]
        idx = rows[:, None] * n + k[None, :]
        lr, lrs, c1, c2 = tl.load(LR), tl.load(LRS), tl.load(C1), tl.load(C2)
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
        base = (s0[:, None] * col) * unit
        W = xq * base
        t = sb[:, None] * col
        zz = z[:, None]
        x = W / t + zz
        r = tl.minimum(tl.maximum(_rint(x), lo), hi)
        inside = (x >= lo - 0.5) & (x <= hi + 0.5)
        gs = tl.sum(tl.where(msk, g * tl.where(inside, r - x, r - zz) * col, 0.0), axis=1)
        sm2 = sm * b1 + gs * (1 - b1)
        sv2 = sv * b2 + gs * gs * (1 - b2)
        s2 = tl.maximum(s - lrs * (sm2 / c1) / (tl.sqrt(sv2 / c2) + 1e-8), 1e-7)
        if FUSE:
            dcol = tl.rand(seed, k)
        else:
            dcol = tl.load(DC + k, mask=km, other=0.0)
        d = dcol[None, :] + dr[:, None]
        dither = (d - tl.floor(d)) - 0.5
        gw = g * inside.to(tl.float32)
        mn = m * b1 + gw * (1 - b1)
        old = tl.where(v == 0, 0.0, tl.exp2(v * (1.0 / V_PER_OCTAVE) + V_MIN_LOG2))
        vn = old * b2 + gw * gw * (1 - b2)
        W2 = W - lr * (mn / c1) / (tl.sqrt(vn / c2) + 1e-8)
        X2 = tl.minimum(tl.maximum(_rint(W2 / base + dither), -32767.0), 32767.0)
        t2 = _bf16(s2)[:, None] * col
        r2 = tl.minimum(tl.maximum(_rint((X2 * base) / t2 + zz), lo), hi)
        qn = (r2 - zz) * t2
        vmin = tl.exp2(V_MIN_LOG2)
        venc = tl.minimum(tl.maximum(_rint((tl.log2(tl.maximum(vn, vmin)) - V_MIN_LOG2) * V_PER_OCTAVE - dither), 1.0), 255.0)
        venc = tl.where(vn < vmin, 0.0, venc)
        tl.store(X + idx, X2.to(tl.int16), mask=msk)
        tl.store(M + idx, _bf16(mn).to(tl.bfloat16), mask=msk)
        tl.store(V + idx, venc.to(tl.uint8), mask=msk)
        if WRITE_Q:
            tl.store(Q + idx, _bf16(qn).to(tl.bfloat16), mask=msk)
        tl.store(S + rows, s2, mask=rm)
        tl.store(SM + rows, sm2, mask=rm)
        tl.store(SV + rows, sv2, mask=rm)


    @triton.jit(do_not_specialize=["seed"])
    def _uniforms_kernel(OUT, seed, total, BLOCK: tl.constexpr):
        """The fused kernels' uniforms at offsets 0..total-1 (for checks against _step)."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(OUT + i, tl.rand(seed, i), mask=i < total)

    @triton.jit
    def _sumsq_kernel(G, OUT, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        g = tl.load(G + i, mask=i < n, other=0.0).to(tl.float32)
        tl.store(OUT + tl.program_id(0), tl.sum(g * g, axis=0))


def grad_norm(g: torch.Tensor) -> torch.Tensor:
    """float32 L2 norm of a bf16 gradient (per-block partial sums, then their sum). Not used: on an H100 it was slower than
    g.norm(dtype=float32) (8.1 vs 6.1 ms per 8B step); kept for reference."""
    flat = g.reshape(-1)
    BLOCK = 8192
    nb = triton.cdiv(flat.numel(), BLOCK)
    part = torch.empty(nb, device=g.device, dtype=torch.float32)
    _sumsq_kernel[(nb,)](flat, part, flat.numel(), BLOCK=BLOCK, num_warps=8)
    return part.sum().sqrt()


ROWS = int(__import__("os").environ.get("SN56_TRITON_ROWS", "8"))  # H100 bench: 8 x 4 warps 1.25 ms per 8B layer (2.8 TB/s); 16: 1.32, 32: 1.46
WARPS = int(__import__("os").environ.get("SN56_TRITON_WARPS", "4"))


def step_triton(X, m, v, q, g, s, sm, sv, s0, z, col, d_col, d_row, lo, hi, lr, lrs, b1, b2, c1, c2, sg, unit, n_g=None, seed=None, write_q=True,
                frozen_steps=False):
    """Drop-in for inplace._step (same arguments, same in-place results). Fused form (n_g and seed given, d_col/d_row
    None): sg is the lagged clip coefficient and the kernel applies the layer's spike cap from its norm n_g itself, and
    draws the dither's uniforms from Philox(seed) - five fewer launches per layer (two rand, three scalar ops)."""
    o, G, n = X.shape
    fuse = seed is not None
    has_col = col.numel() > 1
    colv = col.reshape(-1).contiguous() if has_col else col
    as0 = lambda t: t.reshape(()) if torch.is_tensor(t) else torch.tensor(float(t), device=X.device)  # noqa: E731
    sg0 = as0(sg)
    ng = as0(n_g) if fuse else sg0
    dc = sg0 if fuse else d_col.reshape(-1).contiguous()
    dr = sg0 if fuse else d_row.reshape(-1).contiguous()
    sd = int(seed) if fuse else 0
    if n <= 256:  # fixed formats: ROWS groups per program, inputs read once
        BLOCK = triton.next_power_of_2(n)
        _update_rows_kernel[(triton.cdiv(o * G, ROWS),)](
            X, m, v, q, g.contiguous(), s, sm, sv, s0, z, colv, dc, dr,
            as0(lr), as0(lrs), as0(c1), as0(c2), sg0, ng, sd, o * G, n, float(lo), float(hi), float(b1), float(b2), float(unit),
            has_col=has_col, ROWS=ROWS, BLOCK=BLOCK, FUSE=fuse, WRITE_Q=write_q, num_warps=WARPS)
        return
    BLOCK = min(triton.next_power_of_2(n), 2048)
    _update_kernel[(o * G,)](
        X, m, v, q, g.contiguous(), s, sm, sv, s0, z, colv, dc, dr,
        as0(lr), as0(lrs), as0(c1), as0(c2), sg0, ng, sd, n, float(lo), float(hi), float(b1), float(b2), float(unit),
        has_col=has_col, BLOCK=BLOCK, NCH=triton.cdiv(n, BLOCK), FUSE=fuse, WRITE_Q=write_q, SKIP_SCALE=bool(frozen_steps),
        num_warps=4 if BLOCK <= 256 else 8)


def uniforms(seed: int, total: int, device) -> torch.Tensor:
    """tl.rand(seed, 0..total-1) as the fused kernels draw them."""
    out = torch.empty(total, dtype=torch.float32, device=device)
    _uniforms_kernel[(triton.cdiv(total, 1024),)](out, int(seed), total, BLOCK=1024)
    return out
