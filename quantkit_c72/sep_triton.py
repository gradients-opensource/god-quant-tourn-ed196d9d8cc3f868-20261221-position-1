"""E8 rounding inside the error feedback, one column block at a time, as one Triton kernel (quantkit_c72.sep).

A problem is W [rows, n] (rows a multiple of 8) with separable steps S[i, j] = a[i] x b[j] and U, the upper Cholesky
factor of its input Gram's inverse. For a block of BN columns, one program owns one stripe of eight rows: it keeps the
stripe's block [8, BN] in registers and walks the columns in order: x = w / s, P = the nearest E8 point of the eight
values (quantkit_c72.e8's rules: the nearer of D8 and D8 + 1/2; D8 = round half to even, and with an odd sum the worst
coordinate, first on ties, the other way), err = (w - P s) / U[i, i], and the later columns of the stripe take
err x U[i, i:]. No clipping: the codes may be as wide as the steps make them. The caller applies the block's error to
the columns after it (one matmul) and moves to the next block.

fb_e8_block_ref is the same arithmetic in torch (the CPU path and the reference of tests/test_sep.py, which runs the
kernel in the CPU interpreter, TRITON_INTERPRET=1)."""

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs
    triton = None

if triton is not None:
    _MAGIC = tl.constexpr(12582912.0)  # 1.5 * 2**23: round half to even for |x| < 2**22

    @triton.jit
    def _rnd(x):
        return (x + _MAGIC) - _MAGIC

    @triton.jit
    def _bf16_rne(x):
        """x rounded to the nearest bf16 value (ties to even), still float32: the cast after it is exact on every backend
        (the CPU interpreter truncates in .to(tl.bfloat16); torch rounds to nearest even)."""
        b = x.to(tl.uint32, bitcast=True)
        b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
        return b.to(tl.float32, bitcast=True)

    @triton.jit
    def _d8_col(y):
        """Nearest D8 point of the 8-vector y."""
        r = _rnd(y)
        ssum = tl.sum(r, axis=0)
        odd = (ssum - 2.0 * tl.floor(ssum * 0.5)) != 0
        d = y - r
        ad = tl.abs(d)
        rowi = tl.arange(0, 8)
        mx = tl.max(ad, axis=0)
        k = tl.min(tl.where(ad == mx, rowi, 8), axis=0)
        flip = tl.where(rowi == k, r + tl.where(d >= 0, 1.0, -1.0), r)
        return tl.where(odd, flip, r)

    @triton.jit
    def _fb_e8_kernel(W, U, A, B, P2, E, WO, rows, n_out, col0, BN: tl.constexpr, WRITE_W: tl.constexpr):
        b = tl.program_id(1)
        s0 = tl.program_id(0) * 8
        ri = s0 + tl.arange(0, 8)
        ci = tl.arange(0, BN)
        off = b * rows * BN + ri[:, None] * BN + ci[None, :]
        tile = tl.load(W + off)
        a = tl.load(A + b * rows + ri)
        bcol = tl.load(B + b * BN + ci)
        pt = tl.zeros([8, BN], dtype=tl.float32)
        et = tl.zeros([8, BN], dtype=tl.float32)
        ub = U + b * BN * BN
        for i in range(BN):
            sel = ci[None, :] == i
            w = tl.sum(tl.where(sel, tile, 0.0), axis=1)
            bi = tl.sum(tl.where(ci == i, bcol, 0.0), axis=0)
            s = a * bi
            x = w / s
            pa = _d8_col(x)
            pb = _d8_col(x - 0.5) + 0.5
            da = tl.sum((x - pa) * (x - pa), axis=0)
            db = tl.sum((x - pb) * (x - pb), axis=0)
            p = tl.where(db < da, pb, pa)
            e = (w - p * s) / tl.load(ub + i * BN + i)
            hrow = tl.load(ub + i * BN + ci)
            tile = tile - tl.where(ci[None, :] >= i, e[:, None] * hrow[None, :], 0.0)
            pt = tl.where(sel, 2.0 * p[:, None], pt)
            et = tl.where(sel, e[:, None], et)
        tl.store(P2 + off, pt)
        tl.store(E + off, et)
        if WRITE_W:  # the decoded bf16 weight, (P x row) x column as the decoder computes it, into [B, rows, n_out]
            wv = (0.5 * pt * a[:, None]) * bcol[None, :]
            wo = b * rows * n_out + ri[:, None] * n_out + (col0 + ci)[None, :]
            tl.store(WO + wo, _bf16_rne(wv).to(tl.bfloat16))


def fb_e8_block_ref(W1: torch.Tensor, U1: torch.Tensor, a: torch.Tensor, b1: torch.Tensor):
    """Torch reference: W1 [B, rows, BN], U1 [B, BN, BN], a [B, rows], b1 [B, BN] -> (2P [B, rows, BN], err)."""
    from quantkit_c72.e8 import nearest

    W1 = W1.float().clone()
    Bt, rows, bn = W1.shape
    P2, E = torch.zeros_like(W1), torch.zeros_like(W1)
    for k in range(Bt):
        for i in range(bn):
            s = a[k] * b1[k, i]
            w = W1[k, :, i]
            p = nearest((w / s).reshape(rows, 1)).reshape(rows)
            e = (w - p * s) / U1[k, i, i]
            W1[k, :, i:] -= e[:, None] * U1[k, i, i:][None, :]
            P2[k, :, i], E[k, :, i] = 2.0 * p, e
    return P2, E


def fb_e8_block(W1: torch.Tensor, U1: torch.Tensor, a: torch.Tensor, b1: torch.Tensor, wout: torch.Tensor | None = None, col0: int = 0):
    """One block of every problem of a batch: the kernel on CUDA (or in the interpreter), else the torch reference.
    wout [B, rows, n] bf16: the kernel also writes the block's decoded weights into columns col0.. of it."""
    if triton is None or not (W1.is_cuda or _interpreting()):
        P2, E = fb_e8_block_ref(W1, U1, a, b1)
        if wout is not None:
            wout[:, :, col0 : col0 + W1.shape[2]] = ((0.5 * P2 * a[:, :, None]) * b1[:, None, :]).to(torch.bfloat16)
        return P2, E
    Bt, rows, bn = W1.shape
    W1, U1 = W1.contiguous().float(), U1.contiguous().float()
    a, b1 = a.contiguous().float(), b1.contiguous().float()
    P2, E = torch.empty_like(W1), torch.empty_like(W1)
    wo = wout if wout is not None else P2  # unused when WRITE_W is off
    # Triton launches on the CURRENT device and stream, not the tensors': with the Grams on a second GPU (8B,
    # SEP_AUX_GPU) the kernel ran on cuda:0's stream on cuda:1 memory, unordered with cuda:1's stream (the torch.empty
    # outputs read before written, the error feedback's matmul racing the kernel): NaN / garbage codes, r = nan.
    with torch.cuda.device(W1.device) if W1.is_cuda else _nullctx():
        _fb_e8_kernel[(rows // 8, Bt)](W1, U1, a, b1, P2, E, wo, rows, wo.shape[2], col0, BN=bn, WRITE_W=wout is not None)
    return P2, E


def _nullctx():
    import contextlib

    return contextlib.nullcontext()


def _interpreting() -> bool:
    import os

    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def fb_e8(W: torch.Tensor, U: torch.Tensor, a: torch.Tensor, b: torch.Tensor, block: int = 64, tf32: bool = True, wt: torch.Tensor | None = None,
          wout: torch.Tensor | None = None) -> torch.Tensor:
    """E8 with error feedback for a batch of problems of one shape: W [B, rows, n], U [B, n, n] (upper factor of the
    inverse Gram), a [B, rows] row steps, b [B, n] column steps (alpha folded in). Returns 2P [B, rows, n] (float32, exact
    integers). Blocks of `block` columns (n a multiple of it); the update of the later columns is one batched matmul
    (TF32 on CUDA when tf32)."""
    # columns-major copy Wt [B, n, rows]: the later columns of every block are then one contiguous slice per problem and
    # the update is one in-place baddbmm into it (the strided `W[:, :, i2:] -= ...` was 42% of a rounding on an L40).
    # wt: that copy given by the caller (consumed: updated in place); W may then be None.
    Wt = wt if wt is not None else W.float().transpose(1, 2).contiguous()
    Bt, n, rows = Wt.shape
    out = torch.empty(Bt, rows, n, device=Wt.device, dtype=torch.float32)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        P2, E = fb_e8_block(Wt[:, i1:i2, :].transpose(1, 2), U[:, i1:i2, i1:i2], a, b[:, i1:i2], wout, i1)
        out[:, :, i1:i2] = P2
        if i2 < n:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = tf32 and Wt.is_cuda
            try:
                Wt[:, i2:, :].baddbmm_(U[:, i1:i2, i2:].float().transpose(1, 2), E.transpose(1, 2), alpha=-1.0)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
    return out


# ---- RDOQ (rate-distortion optimised rounding, 11-28): inside the error feedback, each E8 point is chosen
# by D + lam x R instead of nearest: D the squared error in code units (the plan's steps equalise the loss weight of a
# code unit), R the coded bits under the matrix's per-coset code tables (the E8 coder codes a coset flag per stripe and
# the coordinates with one model per coset: -log2 of each frequency). Candidates: the nearest point of each coset (D8,
# D8 + 1/2) and, per coset, every coordinate moved one step toward zero with the parity fixed by the cheapest +-1 move of
# one other coordinate (2 + 2 x 8 x 7 = 114 points per vector).

def _d8_rows(y: torch.Tensor) -> torch.Tensor:
    """Nearest D8 point of every row of y [V, 8]."""
    r = torch.round(y)
    odd = torch.remainder(r.sum(1, keepdim=True), 2) != 0
    d = y - r
    k = d.abs().argmax(1, keepdim=True)
    alt = r.gather(1, k) + torch.where(d.gather(1, k) >= 0, 1.0, -1.0)
    return torch.where(odd, r.scatter(1, k, alt), r)


def _rdoq_candidates(x: torch.Tensor) -> tuple:
    """x [V, 8] -> (candidate E8 points [V, 130, 8], valid [V, 130]): the 2 nearest coset points, then per coset the
    8 x 8 (k, j) moves (k toward zero, parity by +-1 on j); j == k and a coordinate k already at 0 are invalid, which
    leaves the 114 distinct moves. Vectorised (a few kernels per column, not a Python loop over the moves)."""
    V = x.shape[0]
    eye = torch.eye(8, device=x.device, dtype=x.dtype)
    offdiag = ~torch.eye(8, device=x.device, dtype=torch.bool)
    out = []
    ok = [torch.ones(V, 2, dtype=torch.bool, device=x.device)]
    for p in (_d8_rows(x), _d8_rows(x - 0.5) + 0.5):
        out.append(p[:, None])
    moves, okm = [], []
    for p in (out[0][:, 0], out[1][:, 0]):
        base = p[:, None, :] - torch.sign(p)[:, :, None] * eye  # [V, k, 8]: coordinate k one step toward zero
        up = (x[:, None, :] - (base + 1.0)).abs() <= (x[:, None, :] - (base - 1.0)).abs()  # [V, k, j]
        delta = torch.where(up, 1.0, -1.0).to(x.dtype)
        moves.append((base[:, :, None, :] + delta[:, :, :, None] * eye).reshape(V, 64, 8))  # [V, k, j, 8]
        okm.append(((p != 0)[:, :, None] & offdiag).reshape(V, 64))
    return torch.cat(out + moves, 1), torch.cat(ok + okm, 1)


def rdoq_tables(P2: torch.Tensor, K: int = 4096) -> dict:
    """Per-coset code tables from a rounding's codes D = 2P [rows, n]: bits of each D value within its coset (Laplace-
    smoothed counts) and the coset flag's bits. A stripe's coset: its first coordinate odd (half) or even (integer)."""
    D = P2.round().long()
    x = D.reshape(-1, 8, D.shape[1])
    half = (x[:, 0] % 2 != 0)  # [s, n]
    hv = x.permute(0, 2, 1)[half]  # [m, 8]
    iv = x.permute(0, 2, 1)[~half]
    out = {}
    for name, v in (("int", iv), ("half", hv)):
        c = torch.bincount(v.reshape(-1).clamp(-K, K) + K, minlength=2 * K + 1).double() + 0.5
        out[name] = (-torch.log2(c / c.sum())).float()
    ph = float(half.float().mean().clamp(1e-6, 1 - 1e-6))
    out["flag_half"], out["flag_int"] = -math.log2(ph), -math.log2(1 - ph)
    out["K"] = K
    return out


def fb_e8_rdoq_ref(W: torch.Tensor, U: torch.Tensor, a: torch.Tensor, b: torch.Tensor, lam: float, tables: dict | None,
                   block: int = 128) -> torch.Tensor:
    """One problem (W [rows, n], U [n, n] upper factor of the inverse Gram, steps a [rows] x b [n]) rounded with the
    error feedback, each E8 point by D + lam R (lam 0 or no tables: nearest). Returns 2P [rows, n]. The torch reference
    (CPU measurements; the CUDA kernel follows the same rule)."""
    from quantkit_c72.e8 import nearest

    Wt = W.float().clone()
    rows, n = Wt.shape
    out = torch.empty(rows, n, dtype=torch.float32, device=W.device)
    if lam > 0 and tables is not None:
        K = tables["K"]
        li, lh = tables["int"].to(W.device), tables["half"].to(W.device)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        E = torch.empty(rows, i2 - i1, dtype=torch.float32, device=W.device)
        for i in range(i1, i2):
            s = a * b[i]
            w = Wt[:, i]
            x = (w / s).reshape(-1, 8)
            if lam > 0 and tables is not None:
                C, ok = _rdoq_candidates(x)
                d = torch.where(ok, (x[:, None, :] - C).pow(2).sum(-1), torch.inf)
                Di = (2.0 * C).round().long().clamp(-K, K) + K
                hf = (Di[..., 0] - K) % 2 != 0
                rt = torch.where(hf, lh[Di].sum(-1) + tables["flag_half"], li[Di].sum(-1) + tables["flag_int"])
                p = C.gather(1, (d + lam * rt).argmin(1)[:, None, None].expand(-1, 1, 8))[:, 0].reshape(rows)
            else:
                p = nearest(x.reshape(rows, 1)).reshape(rows)
            e = (w - p * s) / U[i, i]
            Wt[:, i:i2] -= e[:, None] * U[i, i:i2][None, :]
            out[:, i], E[:, i - i1] = 2.0 * p, e
        if i2 < n:
            Wt[:, i2:] -= E @ U[i1:i2, i2:]
    return out


def fb_e8_rdoq(W: torch.Tensor, U: torch.Tensor, a: torch.Tensor, b: torch.Tensor, lam: float, tables: list,
               block: int = 128) -> torch.Tensor:
    """fb_e8_rdoq_ref for a batch of problems of one shape (W [B, rows, n], U [B, n, n], a [B, rows], b [B, n]; tables:
    one rdoq_tables dict per problem, the same K), vectorised over the batch (CPU or CUDA). Returns 2P [B, rows, n]."""
    Wt = W.float().clone()
    Bt, rows, n = Wt.shape
    K = tables[0]["K"]
    li = torch.stack([t["int"] for t in tables]).to(W.device)  # [B, 2K + 1]
    lh = torch.stack([t["half"] for t in tables]).to(W.device)
    fi = torch.tensor([t["flag_int"] for t in tables], device=W.device)[:, None, None]
    fh = torch.tensor([t["flag_half"] for t in tables], device=W.device)[:, None, None]
    out = torch.empty(Bt, rows, n, dtype=torch.float32, device=W.device)
    V = rows // 8
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        E = torch.empty(Bt, rows, i2 - i1, dtype=torch.float32, device=W.device)
        for i in range(i1, i2):
            s = a * b[:, i : i + 1]  # [B, rows]
            w = Wt[:, :, i]
            x = (w / s).reshape(Bt * V, 8)
            C, ok = _rdoq_candidates(x)
            d = torch.where(ok, (x[:, None, :] - C).pow(2).sum(-1), torch.inf).reshape(Bt, V, -1)
            Di = ((2.0 * C).round().long().clamp(-K, K) + K).reshape(Bt, V, -1, 8)
            hf = (Di[..., 0] - K) % 2 != 0
            ri = torch.gather(li[:, None, None, :].expand(-1, V, Di.shape[2], -1), 3, Di).sum(-1) + fi
            rh = torch.gather(lh[:, None, None, :].expand(-1, V, Di.shape[2], -1), 3, Di).sum(-1) + fh
            cost = d + lam * torch.where(hf, rh, ri)
            k = cost.reshape(Bt * V, -1).argmin(1)
            p = C.gather(1, k[:, None, None].expand(-1, 1, 8))[:, 0].reshape(Bt, rows)
            e = (w - p * s) / U[:, i, i][:, None]
            Wt[:, :, i:i2] -= e[:, :, None] * U[:, i, i:i2][:, None, :]
            out[:, :, i], E[:, :, i - i1] = 2.0 * p, e
        if i2 < n:
            Wt[:, :, i2:] -= torch.bmm(E, U[:, i1:i2, i2:])
    return out


def rdoq_plain(X: torch.Tensor, lam: float, tables: dict, chunk: int = 1 << 16) -> torch.Tensor:
    """RDOQ without error feedback (a matrix with no Gram group: the embedding): X [rows, n] in code units (W / S), each
    stripe of eight rows at one column chosen by D + lam R among the _rdoq_candidates (D the squared error in code
    units, R the bits under `tables`). Returns 2P [rows, n] (float32, exact integers). Chunks of `chunk` vectors bound
    the candidate tensors."""
    rows, n = X.shape
    K = tables["K"]
    li, lh = tables["int"].to(X.device), tables["half"].to(X.device)
    v = X.float().reshape(rows // 8, 8, n).permute(0, 2, 1).reshape(-1, 8)
    out = torch.empty_like(v)
    for c0 in range(0, v.shape[0], chunk):
        x = v[c0 : c0 + chunk]
        C, ok = _rdoq_candidates(x)
        d = torch.where(ok, (x[:, None, :] - C).pow(2).sum(-1), torch.inf)
        Di = (2.0 * C).round().long().clamp(-K, K) + K
        hf = (Di[..., 0] - K) % 2 != 0
        rt = torch.where(hf, lh[Di].sum(-1) + tables["flag_half"], li[Di].sum(-1) + tables["flag_int"])
        out[c0 : c0 + chunk] = C.gather(1, (d + lam * rt).argmin(1)[:, None, None].expand(-1, 1, 8))[:, 0]
        del C, ok, d, Di, hf, rt
    return 2.0 * out.reshape(rows // 8, n, 8).permute(0, 2, 1).reshape(rows, n)
