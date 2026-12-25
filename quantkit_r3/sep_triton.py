import math
import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
SC_MAX_I = 83
SC_NT_I = 2 * SC_MAX_I + 1
if triton is not None:
    _MAGIC = tl.constexpr(12582912.0)
    SC_MAX = tl.constexpr(float(SC_MAX_I))
    SC_NT = tl.constexpr(SC_NT_I)

    @triton.jit
    def _rnd(x):
        return x + _MAGIC - _MAGIC

    @triton.jit
    def _bf16_rne(x):
        b = x.to(tl.uint32, bitcast=True)
        b = b + 32767 + (b >> 16 & 1) & 4294901760
        return b.to(tl.float32, bitcast=True)

    @triton.jit
    def _d8_col(y):
        r = _rnd(y)
        ssum = tl.sum(r, axis=0)
        odd = ssum - 2.0 * tl.floor(ssum * 0.5) != 0
        d = y - r
        ad = tl.abs(d)
        rowi = tl.arange(0, 8)
        mx = tl.max(ad, axis=0)
        k = tl.min(tl.where(ad == mx, rowi, 8), axis=0)
        flip = tl.where(rowi == k, r + tl.where(d >= 0, 1.0, -1.0), r)
        return tl.where(odd, flip, r)

    @triton.jit
    def _fb_e8_kernel(W, U, A, B, P2, E, WO, rows, n_out, col0, SC, RT, lam, BN: tl.constexpr, WRITE_W: tl.constexpr, HAS_SC: tl.constexpr=False, RDO: tl.constexpr=False):
        b = tl.program_id(1)
        s0 = tl.program_id(0) * 8
        ri = s0 + tl.arange(0, 8)
        ci = tl.arange(0, BN)
        off = b * rows * BN + ri[:, None] * BN + ci[None, :]
        tile = tl.load(W + off)
        a = tl.load(A + b * rows + ri)
        bcol = tl.load(B + b * BN + ci)
        if HAS_SC:
            scr = tl.load(SC + b * rows + ri)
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
            if HAS_SC:
                q = tl.minimum(tl.maximum(_rnd(x), -SC_MAX), SC_MAX)
                if RDO:
                    qz = q - tl.where(q > 0, 1.0, tl.where(q < 0, -1.0, 0.0))
                    rq = tl.load(RT + b * SC_NT + (q + SC_MAX).to(tl.int32))
                    rz = tl.load(RT + b * SC_NT + (qz + SC_MAX).to(tl.int32))
                    cq = (x - q) * (x - q) + lam * rq
                    cz = (x - qz) * (x - qz) + lam * rz
                    q = tl.where(cz < cq, qz, q)
                p = tl.where(scr > 0, q, p)
            e = (w - p * s) / tl.load(ub + i * BN + i)
            hrow = tl.load(ub + i * BN + ci)
            tile = tile - tl.where(ci[None, :] >= i, e[:, None] * hrow[None, :], 0.0)
            pt = tl.where(sel, 2.0 * p[:, None], pt)
            et = tl.where(sel, e[:, None], et)
        tl.store(P2 + off, pt)
        tl.store(E + off, et)
        if WRITE_W:
            wv = 0.5 * pt * a[:, None] * bcol[None, :]
            wo = b * rows * n_out + ri[:, None] * n_out + (col0 + ci)[None, :]
            tl.store(WO + wo, _bf16_rne(wv).to(tl.bfloat16))

def sc_round(x: torch.Tensor, rt: torch.Tensor | None=None, lam: float=0.0) -> torch.Tensor:
    q = torch.round(x).clamp(-SC_MAX_I, SC_MAX_I)
    if rt is None or lam <= 0:
        return q
    qz = q - torch.sign(q)
    rt = rt.to(x.device).float()
    cq = (x - q) * (x - q) + lam * rt[(q + SC_MAX_I).long()]
    cz = (x - qz) * (x - qz) + lam * rt[(qz + SC_MAX_I).long()]
    return torch.where(cz < cq, qz, q)

def fb_e8_block_ref(W1: torch.Tensor, U1: torch.Tensor, a: torch.Tensor, b1: torch.Tensor, sc: torch.Tensor | None=None, rt: torch.Tensor | None=None, lam: float=0.0):
    from quantkit_r3.e8 import nearest
    W1 = W1.float().clone()
    Bt, rows, bn = W1.shape
    P2, E = (torch.zeros_like(W1), torch.zeros_like(W1))
    for k in range(Bt):
        m = sc[k] > 0 if sc is not None else None
        for i in range(bn):
            s = a[k] * b1[k, i]
            w = W1[k, :, i]
            p = nearest((w / s).reshape(rows, 1)).reshape(rows)
            if m is not None and bool(m.any()):
                p = torch.where(m, sc_round(w / s, None if rt is None else rt[k], lam), p)
            e = (w - p * s) / U1[k, i, i]
            W1[k, :, i:] -= e[:, None] * U1[k, i, i:][None, :]
            P2[k, :, i], E[k, :, i] = (2.0 * p, e)
    return (P2, E)

def fb_e8_block(W1: torch.Tensor, U1: torch.Tensor, a: torch.Tensor, b1: torch.Tensor, wout: torch.Tensor | None=None, col0: int=0, sc: torch.Tensor | None=None, rt: torch.Tensor | None=None, lam: float=0.0):
    rdo = sc is not None and rt is not None and (lam > 0)
    if triton is None or not (W1.is_cuda or _interpreting()):
        P2, E = fb_e8_block_ref(W1, U1, a, b1, sc, rt if rdo else None, lam)
        if wout is not None:
            wout[:, :, col0:col0 + W1.shape[2]] = (0.5 * P2 * a[:, :, None] * b1[:, None, :]).to(torch.bfloat16)
        return (P2, E)
    Bt, rows, bn = W1.shape
    W1, U1 = (W1.contiguous().float(), U1.contiguous().float())
    a, b1 = (a.contiguous().float(), b1.contiguous().float())
    P2, E = (torch.empty_like(W1), torch.empty_like(W1))
    wo = wout if wout is not None else P2
    scp = sc.contiguous().float() if sc is not None else a
    rtp = rt.contiguous().float() if rdo else a
    with torch.cuda.device(W1.device) if W1.is_cuda else _nullctx():
        _fb_e8_kernel[rows // 8, Bt](W1, U1, a, b1, P2, E, wo, rows, wo.shape[2], col0, scp, rtp, float(lam), BN=bn, WRITE_W=wout is not None, HAS_SC=sc is not None, RDO=rdo)
    return (P2, E)

def _nullctx():
    import contextlib
    return contextlib.nullcontext()

def _interpreting() -> bool:
    import os
    return os.environ.get('TRITON_INTERPRET', '0') == '1'

def fb_e8(W: torch.Tensor, U: torch.Tensor, a: torch.Tensor, b: torch.Tensor, block: int=64, tf32: bool=True, wt: torch.Tensor | None=None, wout: torch.Tensor | None=None, sc: torch.Tensor | None=None, rt: torch.Tensor | None=None, lam: float=0.0, err: torch.Tensor | None=None) -> torch.Tensor:
    Wt = wt if wt is not None else W.float().transpose(1, 2).contiguous()
    Bt, n, rows = Wt.shape
    if rows % 8:
        pad = 8 - rows % 8
        Wp = torch.cat([Wt, Wt.new_zeros(Bt, n, pad)], 2)
        ap = torch.cat([a.float(), a.new_ones(Bt, pad, dtype=torch.float32)], 1)
        scp = None if sc is None else torch.cat([sc.float(), sc.new_zeros(Bt, pad, dtype=torch.float32)], 1)
        wop = None if wout is None else torch.cat([wout, wout.new_zeros(Bt, pad, wout.shape[2])], 1)
        ep = None if err is None else torch.zeros(Bt, rows + pad, device=err.device, dtype=err.dtype)
        P2 = fb_e8(None, U, ap, b, block=block, tf32=tf32, wt=Wp, wout=wop, sc=scp, rt=rt, lam=lam, err=ep)
        if wout is not None:
            wout.copy_(wop[:, :rows])
        if err is not None:
            err.add_(ep[:, :rows])
        return P2[:, :rows].contiguous()
    out = torch.empty(Bt, rows, n, device=Wt.device, dtype=torch.float32)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        P2, E = fb_e8_block(Wt[:, i1:i2, :].transpose(1, 2), U[:, i1:i2, i1:i2], a, b[:, i1:i2], wout, i1, sc, rt, lam)
        out[:, :, i1:i2] = P2
        if err is not None:
            err.add_(E.pow(2).sum(2))
        if i2 < n:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = tf32 and Wt.is_cuda
            try:
                Wt[:, i2:, :].baddbmm_(U[:, i1:i2, i2:].float().transpose(1, 2), E.transpose(1, 2), alpha=-1.0)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
    return out

def _d8_rows(y: torch.Tensor) -> torch.Tensor:
    r = torch.round(y)
    odd = torch.remainder(r.sum(1, keepdim=True), 2) != 0
    d = y - r
    k = d.abs().argmax(1, keepdim=True)
    alt = r.gather(1, k) + torch.where(d.gather(1, k) >= 0, 1.0, -1.0)
    return torch.where(odd, r.scatter(1, k, alt), r)

def _rdoq_candidates(x: torch.Tensor) -> tuple:
    V = x.shape[0]
    eye = torch.eye(8, device=x.device, dtype=x.dtype)
    offdiag = ~torch.eye(8, device=x.device, dtype=torch.bool)
    out = []
    ok = [torch.ones(V, 2, dtype=torch.bool, device=x.device)]
    for p in (_d8_rows(x), _d8_rows(x - 0.5) + 0.5):
        out.append(p[:, None])
    moves, okm = ([], [])
    for p in (out[0][:, 0], out[1][:, 0]):
        base = p[:, None, :] - torch.sign(p)[:, :, None] * eye
        up = (x[:, None, :] - (base + 1.0)).abs() <= (x[:, None, :] - (base - 1.0)).abs()
        delta = torch.where(up, 1.0, -1.0).to(x.dtype)
        moves.append((base[:, :, None, :] + delta[:, :, :, None] * eye).reshape(V, 64, 8))
        okm.append(((p != 0)[:, :, None] & offdiag).reshape(V, 64))
    return (torch.cat(out + moves, 1), torch.cat(ok + okm, 1))

def rdoq_tables(P2: torch.Tensor, K: int=4096) -> dict:
    D = P2.round().long()
    x = D.reshape(-1, 8, D.shape[1])
    half = x[:, 0] % 2 != 0
    hv = x.permute(0, 2, 1)[half]
    iv = x.permute(0, 2, 1)[~half]
    out = {}
    for name, v in (('int', iv), ('half', hv)):
        c = torch.bincount(v.reshape(-1).clamp(-K, K) + K, minlength=2 * K + 1).double() + 0.5
        out[name] = (-torch.log2(c / c.sum())).float()
    ph = float(half.float().mean().clamp(1e-06, 1 - 1e-06))
    out['flag_half'], out['flag_int'] = (-math.log2(ph), -math.log2(1 - ph))
    out['K'] = K
    return out

def fb_e8_rdoq_ref(W: torch.Tensor, U: torch.Tensor, a: torch.Tensor, b: torch.Tensor, lam: float, tables: dict | None, block: int=128) -> torch.Tensor:
    from quantkit_r3.e8 import nearest
    Wt = W.float().clone()
    rows, n = Wt.shape
    out = torch.empty(rows, n, dtype=torch.float32, device=W.device)
    if lam > 0 and tables is not None:
        K = tables['K']
        li, lh = (tables['int'].to(W.device), tables['half'].to(W.device))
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
                rt = torch.where(hf, lh[Di].sum(-1) + tables['flag_half'], li[Di].sum(-1) + tables['flag_int'])
                p = C.gather(1, (d + lam * rt).argmin(1)[:, None, None].expand(-1, 1, 8))[:, 0].reshape(rows)
            else:
                p = nearest(x.reshape(rows, 1)).reshape(rows)
            e = (w - p * s) / U[i, i]
            Wt[:, i:i2] -= e[:, None] * U[i, i:i2][None, :]
            out[:, i], E[:, i - i1] = (2.0 * p, e)
        if i2 < n:
            Wt[:, i2:] -= E @ U[i1:i2, i2:]
    return out

def fb_e8_rdoq(W: torch.Tensor, U: torch.Tensor, a: torch.Tensor, b: torch.Tensor, lam: float, tables: list, block: int=128) -> torch.Tensor:
    Wt = W.float().clone()
    Bt, rows, n = Wt.shape
    K = tables[0]['K']
    li = torch.stack([t['int'] for t in tables]).to(W.device)
    lh = torch.stack([t['half'] for t in tables]).to(W.device)
    fi = torch.tensor([t['flag_int'] for t in tables], device=W.device)[:, None, None]
    fh = torch.tensor([t['flag_half'] for t in tables], device=W.device)[:, None, None]
    out = torch.empty(Bt, rows, n, dtype=torch.float32, device=W.device)
    V = rows // 8
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        E = torch.empty(Bt, rows, i2 - i1, dtype=torch.float32, device=W.device)
        for i in range(i1, i2):
            s = a * b[:, i:i + 1]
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
            out[:, :, i], E[:, :, i - i1] = (2.0 * p, e)
        if i2 < n:
            Wt[:, :, i2:] -= torch.bmm(E, U[:, i1:i2, i2:])
    return out

def rdoq_plain(X: torch.Tensor, lam: float, tables: dict, chunk: int=1 << 16) -> torch.Tensor:
    rows, n = X.shape
    K = tables['K']
    li, lh = (tables['int'].to(X.device), tables['half'].to(X.device))
    v = X.float().reshape(rows // 8, 8, n).permute(0, 2, 1).reshape(-1, 8)
    out = torch.empty_like(v)
    for c0 in range(0, v.shape[0], chunk):
        x = v[c0:c0 + chunk]
        C, ok = _rdoq_candidates(x)
        d = torch.where(ok, (x[:, None, :] - C).pow(2).sum(-1), torch.inf)
        Di = (2.0 * C).round().long().clamp(-K, K) + K
        hf = (Di[..., 0] - K) % 2 != 0
        rt = torch.where(hf, lh[Di].sum(-1) + tables['flag_half'], li[Di].sum(-1) + tables['flag_int'])
        out[c0:c0 + chunk] = C.gather(1, (d + lam * rt).argmin(1)[:, None, None].expand(-1, 1, 8))[:, 0]
        del C, ok, d, Di, hf, rt
    return 2.0 * out.reshape(rows // 8, n, 8).permute(0, 2, 1).reshape(rows, n)
