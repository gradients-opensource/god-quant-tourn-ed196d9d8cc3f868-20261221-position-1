import math
import os
import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
NXT = (3, 1, 6, 7, 7, 6, 1, 3, 4, 0, 5, 2, 2, 4, 0, 5)
S = 8
BIG = 1e+30
KM = 40
SEG = int(os.environ.get('SEP_TCQ_SEG', '256'))
LAM = float(os.environ.get('SEP_TCQ_LAMBDA', '0'))
BATCH = int(os.environ.get('SEP_TCQ_BATCH', '8'))

def _preds():
    out = [-1] * 16
    for s in range(S):
        for p in (0, 1):
            ns = NXT[2 * s + p]
            assert out[2 * ns + p] == -1, 'trellis table: two predecessors with one parity'
            out[2 * ns + p] = s
    assert -1 not in out
    return tuple(out)
PRED = _preds()

def recon(k: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    return torch.where(q1, 2 * k - torch.sign(k), 2 * k)

def levels_of(D: torch.Tensor, seg: int) -> tuple:
    D = D.to(torch.int64)
    rows, cols = D.shape
    k = torch.empty_like(D)
    q1 = torch.empty(rows, cols, dtype=torch.bool, device=D.device)
    st = torch.zeros(cols, dtype=torch.int64, device=D.device)
    nxt = torch.tensor(NXT, device=D.device)
    for i in range(rows):
        if seg and i % seg == 0:
            st.zero_()
        d = D[i]
        q = st >= 4
        odd = d.remainder(2) != 0
        if bool((q & ~odd & (d != 0)).any()) or bool((~q & odd).any()):
            raise ValueError(f'not a TCQ code sequence at row {i}')
        kk = torch.where(q, torch.where(d > 0, (d + 1) // 2, torch.where(d < 0, (d - 1) // 2, d)), d // 2)
        k[i], q1[i] = (kk, q)
        st = nxt[2 * st + (kk & 1)]
    return (k, q1)

def lanes(bounds: list, seg: int) -> list:
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        step = seg if seg > 0 else b - a
        for r0 in range(a, b, step):
            out.append((r0, min(step, b - r0)))
    return out

def rate_tables(k: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    tab = torch.zeros(2, KM + 1, dtype=torch.float32)
    a = k.abs().clamp_max(KM).reshape(-1).cpu()
    q = q1.reshape(-1).cpu()
    for j in (0, 1):
        c = torch.bincount(a[q == bool(j)], minlength=KM + 1).double() + 0.5
        p = c / c.sum()
        tab[j] = (-torch.log2(p) + (torch.arange(KM + 1) > 0).double()).float()
    return tab

def _qcost(x, lam, rt, q1: bool):
    kc = torch.floor(x * 0.5)

    def cost(k):
        r = torch.where(k > 0, 2 * k - 1, torch.where(k < 0, 2 * k + 1, k)) if q1 else 2 * k
        d = x - r
        c = d * d
        if rt is not None:
            c = c + lam * rt.gather(1, k.abs().clamp_max(KM).long()[:, None])[:, 0]
        return c
    ka, kb = (kc, kc - 1)
    ca, cb = (cost(ka), cost(kb))
    c2, c3 = (cost(kc + 2), cost(kc + 1))
    ka = torch.where(c2 < ca, kc + 2, ka)
    ca = torch.minimum(ca, c2)
    kb = torch.where(c3 < cb, kc + 1, kb)
    cb = torch.minimum(cb, c3)
    pe = kc - 2.0 * torch.floor(kc * 0.5) == 0
    c_e, k_e = (torch.where(pe, ca, cb), torch.where(pe, ka, kb))
    c_o, k_o = (torch.where(pe, cb, ca), torch.where(pe, kb, ka))
    z = torch.zeros_like(x)
    c0 = cost(z)
    k_e = torch.where(c0 < c_e, z, k_e)
    c_e = torch.minimum(c_e, c0)
    return (c_e, k_e, c_o, k_o)

def viterbi_ref(t: torch.Tensor, base: torch.Tensor, n: torch.Tensor, seg: int, lam: float=0.0, rates: torch.Tensor | None=None, rb: torch.Tensor | None=None) -> tuple:
    L = base.numel()
    dev = t.device
    steps = torch.arange(seg, device=dev)
    idx = (base[:, None] + steps[None, :]).clamp_max(t.numel() - 1)
    valid = steps[None, :] < n[:, None]
    X = torch.where(valid, t[idx], torch.zeros((), device=dev))
    r0 = r1 = None
    if lam > 0:
        r0, r1 = (rates[rb, 0], rates[rb, 1])
    inf = torch.tensor(BIG, device=dev)
    J = [torch.zeros(L, device=dev)] + [inf.expand(L).clone() for _ in range(S - 1)]
    BP = torch.empty(seg, S, L, dtype=torch.int32, device=dev)
    zero = torch.zeros(L, device=dev)
    one = torch.ones(L, device=dev)
    for i in range(seg):
        x = X[:, i]
        c0e, k0e, c0o, k0o = _qcost(x, lam, r0, False)
        c1e, k1e, c1o, k1o = _qcost(x, lam, r1, True)
        v = valid[:, i]
        c0e, c0o, c1e, c1o = (torch.where(v, c, zero) for c in (c0e, c0o, c1e, c1o))
        k0e, k1e = (torch.where(v, k0e, zero), torch.where(v, k1e, zero))
        k0o, k1o = (torch.where(v, k0o, one), torch.where(v, k1o, one))
        Jn = []
        for ns in range(S):
            se, so = (PRED[2 * ns], PRED[2 * ns + 1])
            ce, ke = (c1e, k1e) if se >= 4 else (c0e, k0e)
            co, ko = (c1o, k1o) if so >= 4 else (c0o, k0o)
            a, b = (J[se] + ce, J[so] + co)
            Jn.append(torch.where(a <= b, a, b))
            BP[i, ns] = torch.where(a <= b, ke, ko).to(torch.int32)
        J = Jn
    Js = torch.stack(J)
    st = Js.argmin(0)
    pred = torch.tensor(PRED, device=dev)
    lane = torch.arange(L, device=dev)
    D = torch.zeros_like(t)
    Q = torch.zeros(t.shape, dtype=torch.bool, device=dev)
    for i in range(seg - 1, -1, -1):
        k = BP[i, st, lane].long()
        prev = pred[2 * st + (k & 1)]
        q1 = prev >= 4
        rec = torch.where(q1, 2 * k - torch.sign(k), 2 * k).float()
        v = valid[:, i]
        pos = base[v] + i
        D[pos] = rec[v]
        Q[pos] = q1[v]
        st = prev
    return (D, Q)
if triton is not None:

    @triton.jit
    def _cost(x, k, lam, rt_ptr, Q1: tl.constexpr, RATE: tl.constexpr, mask):
        if Q1:
            r = tl.where(k > 0, 2.0 * k - 1.0, tl.where(k < 0, 2.0 * k + 1.0, k))
        else:
            r = 2.0 * k
        d = x - r
        c = d * d
        if RATE:
            a = tl.minimum(tl.abs(k), 40.0).to(tl.int32)
            c = c + lam * tl.load(rt_ptr + a, mask=mask, other=0.0)
        return c

    @triton.jit
    def _qc(x, lam, rt_ptr, Q1: tl.constexpr, RATE: tl.constexpr, mask):
        kc = tl.floor(x * 0.5)
        ka = kc
        kb = kc - 1.0
        ca = _cost(x, ka, lam, rt_ptr, Q1, RATE, mask)
        cb = _cost(x, kb, lam, rt_ptr, Q1, RATE, mask)
        c2 = _cost(x, kc + 2.0, lam, rt_ptr, Q1, RATE, mask)
        c3 = _cost(x, kc + 1.0, lam, rt_ptr, Q1, RATE, mask)
        ka = tl.where(c2 < ca, kc + 2.0, ka)
        ca = tl.minimum(ca, c2)
        kb = tl.where(c3 < cb, kc + 1.0, kb)
        cb = tl.minimum(cb, c3)
        pe = kc - 2.0 * tl.floor(kc * 0.5) == 0
        c_e = tl.where(pe, ca, cb)
        k_e = tl.where(pe, ka, kb)
        c_o = tl.where(pe, cb, ca)
        k_o = tl.where(pe, kb, ka)
        z = x * 0.0
        c0 = _cost(x, z, lam, rt_ptr, Q1, RATE, mask)
        k_e = tl.where(c0 < c_e, z, k_e)
        c_e = tl.minimum(c_e, c0)
        return (c_e, k_e, c_o, k_o)

    @triton.jit
    def _pick(a, b, ke, ko):
        return (tl.where(a <= b, a, b), tl.where(a <= b, ke, ko))

    @triton.jit
    def _viterbi_kernel(T, BASE, N, RB, R, PRED, BP, D, Q, L, lam, SEGC: tl.constexpr, BL: tl.constexpr, RATE: tl.constexpr):
        lane = tl.program_id(0) * BL + tl.arange(0, BL)
        lm = lane < L
        base = tl.load(BASE + lane, mask=lm, other=0)
        n = tl.load(N + lane, mask=lm, other=0)
        rb = tl.load(RB + lane, mask=lm, other=0)
        r0 = R + rb * 82
        r1 = r0 + 41
        inf = 1e+30
        z = tl.zeros([BL], dtype=tl.float32)
        J0 = z
        J1 = z + inf
        J2 = z + inf
        J3 = z + inf
        J4 = z + inf
        J5 = z + inf
        J6 = z + inf
        J7 = z + inf
        one = z + 1.0
        for i in range(SEGC):
            v = lm & (i < n)
            x = tl.load(T + base + i, mask=v, other=0.0)
            c0e, k0e, c0o, k0o = _qc(x, lam, r0, False, RATE, v)
            c1e, k1e, c1o, k1o = _qc(x, lam, r1, True, RATE, v)
            c0e = tl.where(v, c0e, z)
            c0o = tl.where(v, c0o, z)
            c1e = tl.where(v, c1e, z)
            c1o = tl.where(v, c1o, z)
            k0e = tl.where(v, k0e, z)
            k1e = tl.where(v, k1e, z)
            k0o = tl.where(v, k0o, one)
            k1o = tl.where(v, k1o, one)
            n0, b0 = _pick(J7 + c1e, J4 + c1o, k1e, k1o)
            n1, b1 = _pick(J3 + c0e, J0 + c0o, k0e, k0o)
            n2, b2 = _pick(J6 + c1e, J5 + c1o, k1e, k1o)
            n3, b3 = _pick(J0 + c0e, J3 + c0o, k0e, k0o)
            n4, b4 = _pick(J4 + c1e, J6 + c1o, k1e, k1o)
            n5, b5 = _pick(J5 + c1e, J7 + c1o, k1e, k1o)
            n6, b6 = _pick(J1 + c0e, J2 + c0o, k0e, k0o)
            n7, b7 = _pick(J2 + c0e, J1 + c0o, k0e, k0o)
            J0, J1, J2, J3, J4, J5, J6, J7 = (n0, n1, n2, n3, n4, n5, n6, n7)
            bp = BP + i * 8 * L + lane
            tl.store(bp, b0.to(tl.int32), mask=lm)
            tl.store(bp + L, b1.to(tl.int32), mask=lm)
            tl.store(bp + 2 * L, b2.to(tl.int32), mask=lm)
            tl.store(bp + 3 * L, b3.to(tl.int32), mask=lm)
            tl.store(bp + 4 * L, b4.to(tl.int32), mask=lm)
            tl.store(bp + 5 * L, b5.to(tl.int32), mask=lm)
            tl.store(bp + 6 * L, b6.to(tl.int32), mask=lm)
            tl.store(bp + 7 * L, b7.to(tl.int32), mask=lm)
        m = J0
        st = tl.zeros([BL], dtype=tl.int32)
        st = tl.where(J1 < m, 1, st)
        m = tl.minimum(m, J1)
        st = tl.where(J2 < m, 2, st)
        m = tl.minimum(m, J2)
        st = tl.where(J3 < m, 3, st)
        m = tl.minimum(m, J3)
        st = tl.where(J4 < m, 4, st)
        m = tl.minimum(m, J4)
        st = tl.where(J5 < m, 5, st)
        m = tl.minimum(m, J5)
        st = tl.where(J6 < m, 6, st)
        m = tl.minimum(m, J6)
        st = tl.where(J7 < m, 7, st)
        for j in range(SEGC):
            i = SEGC - 1 - j
            k = tl.load(BP + (i * 8 + st) * L + lane, mask=lm, other=0)
            prev = tl.load(PRED + 2 * st + (k & 1), mask=lm, other=0)
            q1 = prev >= 4
            sg = tl.where(k > 0, 1, tl.where(k < 0, -1, 0))
            rec = tl.where(q1, 2 * k - sg, 2 * k)
            v = lm & (i < n)
            tl.store(D + base + i, rec.to(tl.float32), mask=v)
            tl.store(Q + base + i, q1.to(tl.int8), mask=v)
            st = prev

def _interpreting() -> bool:
    return os.environ.get('TRITON_INTERPRET', '0') == '1'
_PRED_DEV: dict = {}

def viterbi(t, base, n, seg, lam=0.0, rates=None, rb=None, force_ref: bool=False):
    if force_ref or triton is None or (not (t.is_cuda or _interpreting())):
        return viterbi_ref(t, base, n, seg, lam, rates, rb)
    dev = t.device
    L = base.numel()
    if dev not in _PRED_DEV:
        _PRED_DEV[dev] = torch.tensor(PRED, dtype=torch.int32, device=dev)
    R = rates.contiguous().float() if lam > 0 and rates is not None else torch.zeros(1, 2, KM + 1, device=dev)
    rbt = rb.to(torch.int32) if rb is not None else torch.zeros(L, dtype=torch.int32, device=dev)
    BP = torch.empty(seg * S * L, dtype=torch.int32, device=dev)
    D = torch.zeros_like(t)
    Q = torch.zeros(t.shape, dtype=torch.int8, device=dev)
    BL = 32
    with torch.cuda.device(dev) if t.is_cuda else _nullctx():
        _viterbi_kernel[triton.cdiv(L, BL),](t, base.to(torch.int32), n.to(torch.int32), rbt, R, _PRED_DEV[dev], BP, D, Q, L, float(lam), SEGC=seg, BL=BL, RATE=bool(lam > 0 and rates is not None), num_warps=1)
    return (D, Q.bool())

def _nullctx():
    import contextlib
    return contextlib.nullcontext()

def fb_tcq(W: torch.Tensor | None, U: torch.Tensor, a: torch.Tensor, b: torch.Tensor, bounds: list, seg: int=SEG, block: int=64, lam: float=0.0, rates: torch.Tensor | None=None, tf32: bool=True, wt: torch.Tensor | None=None, force_ref: bool=False, want_q: bool=False):
    Wt = wt if wt is not None else W.float().transpose(1, 2).contiguous()
    Bt, n, rows = Wt.shape
    dev = Wt.device
    seg = int(seg) if seg and seg > 0 else rows
    ln = [(bi * rows + r0, m, bi) for bi in range(Bt) for r0, m in lanes(list(bounds[bi]), seg)]
    base = torch.tensor([x[0] for x in ln], dtype=torch.int64, device=dev)
    nl = torch.tensor([x[1] for x in ln], dtype=torch.int64, device=dev)
    rb = torch.tensor([x[2] for x in ln], dtype=torch.int64, device=dev)
    segc = max((x[1] for x in ln))
    out = torch.empty(Bt, rows, n, device=dev, dtype=torch.float32)
    qout = torch.empty(Bt, rows, n, device=dev, dtype=torch.bool) if want_q else None
    err = torch.zeros(Bt, rows, device=dev, dtype=torch.float32)
    half = 0.5 * a.float()
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        E = torch.empty(Bt, i2 - i1, rows, device=dev, dtype=torch.float32)
        for j in range(i1, i2):
            w = Wt[:, j, :]
            s = half * b[:, j:j + 1].float()
            t = (w / s).reshape(-1).contiguous()
            D, Q = viterbi(t, base, nl, segc, lam, rates, rb, force_ref=force_ref)
            D = D.view(Bt, rows)
            e = (w - D * s) / U[:, j, j:j + 1].float()
            if j + 1 < i2:
                Wt[:, j + 1:i2, :].addcmul_(U[:, j, j + 1:i2, None].float(), e[:, None, :], value=-1.0)
            out[:, :, j] = D
            if want_q:
                qout[:, :, j] = Q.view(Bt, rows)
            E[:, j - i1, :] = e
            err.add_(e * e)
        if i2 < n:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = tf32 and Wt.is_cuda
            try:
                Wt[:, i2:, :].baddbmm_(U[:, i1:i2, i2:].float().transpose(1, 2), E, alpha=-1.0)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
    return (out, err, qout) if want_q else (out, err)

def fb_tcq_rd(W, U, a, b, bounds, seg: int=SEG, block: int=64, lam: float=LAM, tf32: bool=True, force_ref: bool=False):
    if not lam > 0:
        return fb_tcq(W, U, a, b, bounds, seg, block, 0.0, None, tf32, force_ref=force_ref)
    D, _, Q = fb_tcq(W, U, a, b, bounds, seg, block, 0.0, None, tf32, force_ref=force_ref, want_q=True)
    tabs = []
    for bi in range(D.shape[0]):
        Dk = D[bi].to(torch.int64)
        k = torch.where(Q[bi], torch.where(Dk > 0, (Dk + 1) // 2, torch.where(Dk < 0, (Dk - 1) // 2, Dk)), Dk // 2)
        tabs.append(rate_tables(k, Q[bi]))
    del D, Q
    R = torch.stack(tabs).to(W.device if W is not None else U.device)
    return fb_tcq(W, U, a, b, bounds, seg, block, lam, R, tf32, force_ref=force_ref)

def code_bits(D: torch.Tensor) -> float:
    _, c = torch.unique(D.to(torch.int32), return_counts=True)
    p = c.double() / c.sum()
    nz = float((D != 0).sum())
    return max(0.0, float(-(p * p.log2()).sum() * c.sum()) - nz)
