"""GPTQ (Frantar et al. 2022) for group-wise quantisation without activation reordering.

Columns are quantised in natural order (the fixed format has act_order false, so no g_idx), and each group's
parameters are chosen when the sweep reaches the group, from the weights as already updated by the error
feedback, with an MSE search over clipping ratios. Two parameterisations:
  "ct": compressed-tensors int (signed q, integer zero point, bf16 scale)  -> fixed track
  "ff": QKF1 (unsigned q, fp16 scale and fp16 min)                         -> freeform track

The layer driver runs the model one decoder layer at a time on cached inputs: layer i sees the outputs of the
already-quantised layers < i (sequential GPTQ), and its linears' Hessians H = 2/n sum x x^T come from hooks.
"""

import math
from dataclasses import dataclass

import torch


@dataclass
class GPTQResult:
    q: torch.Tensor  # [out, in]  ct: int8 signed, ff: uint8
    scale: torch.Tensor  # [out, groups]  ct: bf16, ff: fp16
    zero: torch.Tensor  # [out, groups]  ct: int8 zero point, ff: fp16 min
    deq: torch.Tensor  # [out, in] float32 dequantised


def _group_params(wg: torch.Tensor, bits: int, mode: str, clip_grid):
    """wg: [out, group] float32. Returns (scale, zero) [out, 1] minimising the group's MSE over clip_grid."""
    lo0 = wg.amin(1, keepdim=True)
    hi0 = wg.amax(1, keepdim=True)
    best = None
    for ratio in clip_grid:
        if mode == "ct":
            qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            lo, hi = torch.minimum(lo0 * ratio, torch.zeros_like(lo0)), torch.maximum(hi0 * ratio, torch.zeros_like(hi0))
            scale = ((hi - lo) / (qmax - qmin)).clamp_min(1e-8).to(torch.bfloat16).float().clamp_min(1e-8)
            zero = torch.clamp(torch.round(qmin - lo / scale), qmin, qmax)
            q = torch.clamp(torch.round(wg / scale + zero), qmin, qmax)
            deq = (q - zero) * scale
        else:
            levels = (1 << bits) - 1
            mid = (lo0 + hi0) / 2
            lo, hi = mid + (lo0 - mid) * ratio, mid + (hi0 - mid) * ratio
            zero = lo.to(torch.float16).float()
            scale = ((hi - zero) / levels).to(torch.float16).float()
            safe = torch.where(scale > 0, scale, torch.ones_like(scale))
            q = torch.clamp(torch.round((wg - zero) / safe), 0, levels)
            deq = q * scale + zero
        err = (deq - wg).pow(2).sum(1, keepdim=True)
        if best is None:
            best = [err, scale, zero]
        else:
            take = err < best[0]
            best = [torch.where(take, err, best[0]), torch.where(take, scale, best[1]), torch.where(take, zero, best[2])]
    return best[1], best[2]


def _quant_col(w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int, mode: str):
    if mode == "ct":
        qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        q = torch.clamp(torch.round(w / scale + zero), qmin, qmax)
        return q, (q - zero) * scale
    levels = (1 << bits) - 1
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round((w - zero) / safe), 0, levels)
    return q, q * scale + zero


def gptq(W: torch.Tensor, H: torch.Tensor, bits: int, group: int, mode: str, clip_grid=(1.0,), blocksize: int = 128,
         percdamp: float = 0.01) -> GPTQResult:
    W = W.float().clone()
    H = H.float().clone()
    rows, cols = W.shape
    if cols % group or blocksize % group:
        raise ValueError(f"cols {cols} / blocksize {blocksize} must be multiples of group {group}")
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    damp = percdamp * torch.mean(torch.diag(H))
    H += torch.eye(cols, device=H.device) * damp
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    G = cols // group
    Q = torch.zeros(rows, cols, device=W.device)
    D = torch.zeros(rows, cols, device=W.device)
    S = torch.zeros(rows, G, device=W.device)
    Z = torch.zeros(rows, G, device=W.device)
    scale = zero = None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                scale, zero = _group_params(W1[:, i : i + group], bits, mode, clip_grid)
                S[:, col // group : col // group + 1] = scale
                Z[:, col // group : col // group + 1] = zero
            w = W1[:, i : i + 1]
            q, deq = _quant_col(w, scale, zero, bits, mode)
            Q[:, col : col + 1] = q
            D[:, col : col + 1] = deq
            err = (w - deq) / Hinv1[i, i]
            W1[:, i:] -= err @ Hinv1[i : i + 1, i:]
            E1[:, i : i + 1] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    if mode == "ct":
        return GPTQResult(Q.to(torch.int8), S.to(torch.bfloat16), Z.to(torch.int8), D)
    return GPTQResult(Q.to(torch.uint8), S.to(torch.float16), Z.to(torch.float16), D)


class _Stop(Exception):
    pass


def _decoder_layers(model):
    for path in ("model.layers", "model.model.layers", "transformer.h"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj, path
        except AttributeError:
            continue
    raise ValueError("cannot find the decoder layers")


@torch.no_grad()
def quantise_model(model, samples: list[torch.Tensor], choose, on_result, log=print, percdamp: float = 0.01, robust: float = 0.0) -> None:
    """Sequential GPTQ over every Linear inside the decoder layers.

    samples: list of [1, T] input_id tensors. choose(name) -> (bits, group, mode, clip_grid) or None to skip.
    on_result(name, GPTQResult) receives each result and must write the dequantised value into the model, so
    later layers see quantised inputs (or leave the model alone: then every layer sees the bf16 model's inputs).
    Names are full parameter names ("...weight").
    robust > 0: tokens whose input norm exceeds robust x the median token norm are left out of the Hessians. Attention-
    sink tokens carry massive activations in a few channels (Qwen2.5 down_proj of layers 2-3: 1e6 x the median second
    moment); with them in, the error feedback fits those few tokens and the model got much worse (dev/ffbench.py).
    """
    layers, path = _decoder_layers(model)
    dev = next(model.parameters()).device
    cache = []

    def catch(module, args, kwargs):
        h = args[0] if args else kwargs.pop("hidden_states")
        kw = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        cache.append([h, args[1:], kw])
        raise _Stop

    handle = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    for s in samples:
        try:
            model(input_ids=s.to(dev), use_cache=False)
        except _Stop:
            pass
    handle.remove()

    for li, layer in enumerate(layers):
        prefix = f"{path}.{li}."
        linears = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        hess = {n: None for n in linears}
        count = {n: 0 for n in linears}

        def make_hook(n):
            def hook(module, inp):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                if robust > 0:
                    nr = x.norm(dim=1)
                    x = x[nr <= robust * nr.median()]
                k = x.shape[0]
                if k == 0:
                    return
                if hess[n] is None:
                    hess[n] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
                hess[n] *= count[n] / (count[n] + k)
                count[n] += k
                x = x * math.sqrt(2 / count[n])
                hess[n] += x.t() @ x

            return hook

        hooks = [m.register_forward_pre_hook(make_hook(n)) for n, m in linears.items()]
        for h, args, kw in cache:
            layer(h, *args, **kw)
        for hk in hooks:
            hk.remove()
        for n, m in linears.items():
            name = prefix + n + ".weight"
            choice = choose(name)
            if choice is None or hess[n] is None:
                continue
            bits, group, mode, clip = choice
            res = gptq(m.weight.data, hess[n], bits, group, mode, clip, percdamp=percdamp)
            on_result(name, res)  # must write res.deq into the model (CalibScorer.set_weight keeps the original)
            hess[n] = None
        for item in cache:
            out = layer(item[0], *item[1], **item[2])
            item[0] = out[0] if isinstance(out, (tuple, list)) else out
        log(f"gptq layer {li + 1}/{len(layers)} done")


# ---- Batched GPTQ for the teacher-input (non-sequential) start, plan C1 step 1 ----------------------------------------
# The same arithmetic as gptq() with a leading batch dimension: B problems of equal column count run one column loop
# (bmm instead of mm), so a whole stack of layers costs the per-column launches of one matrix. Problems that share an
# input share their Hessian exactly (q/k/v, gate/up): they are stacked along the rows into one problem.

def _group_params_b(wg: torch.Tensor, bits: int, mode: str, clip_grid):
    """_group_params over [B, out, group]: (scale, zero) [B, out, 1]."""
    lo0 = wg.amin(-1, keepdim=True)
    hi0 = wg.amax(-1, keepdim=True)
    best = None
    for ratio in clip_grid:
        if mode == "ct":
            qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            lo, hi = torch.minimum(lo0 * ratio, torch.zeros_like(lo0)), torch.maximum(hi0 * ratio, torch.zeros_like(hi0))
            scale = ((hi - lo) / (qmax - qmin)).clamp_min(1e-8).to(torch.bfloat16).float().clamp_min(1e-8)
            zero = torch.clamp(torch.round(qmin - lo / scale), qmin, qmax)
            q = torch.clamp(torch.round(wg / scale + zero), qmin, qmax)
            deq = (q - zero) * scale
        else:
            levels = (1 << bits) - 1
            mid = (lo0 + hi0) / 2
            lo, hi = mid + (lo0 - mid) * ratio, mid + (hi0 - mid) * ratio
            zero = lo.to(torch.float16).float()
            scale = ((hi - zero) / levels).to(torch.float16).float()
            safe = torch.where(scale > 0, scale, torch.ones_like(scale))
            q = torch.clamp(torch.round((wg - zero) / safe), 0, levels)
            deq = q * scale + zero
        err = (deq - wg).pow(2).sum(-1, keepdim=True)
        if best is None:
            best = [err, scale, zero]
        else:
            take = err < best[0]
            best = [torch.where(take, err, best[0]), torch.where(take, scale, best[1]), torch.where(take, zero, best[2])]
    return best[1], best[2]


def _block(W1, Hinv1, group, bits, mode, clip_grid):
    """One column block of gptq_batch (columns in natural order, a group starting at every multiple of `group`):
    W1 [B, rows, n] (updated in place), Hinv1 [B, n, n] -> (Q1, D1, S1, Z1, E1). Pure tensor code on fixed shapes, so
    it can be captured once in a CUDA graph and replayed for every block (_block_runner)."""
    B, rows, n = W1.shape
    Q1, D1, E1 = torch.empty_like(W1), torch.empty_like(W1), torch.empty_like(W1)
    S1 = torch.empty(B, rows, n // group, device=W1.device)
    Z1 = torch.empty_like(S1)
    scale = zero = None
    for i in range(n):
        if i % group == 0:
            scale, zero = _group_params_b(W1[:, :, i : i + group], bits, mode, clip_grid)
            S1[:, :, i // group : i // group + 1] = scale
            Z1[:, :, i // group : i // group + 1] = zero
        w = W1[:, :, i : i + 1]
        if mode == "ct":
            qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            q = torch.clamp(torch.round(w / scale + zero), qmin, qmax)
            deq = (q - zero) * scale
        else:
            levels = (1 << bits) - 1
            safe = torch.where(scale > 0, scale, torch.ones_like(scale))
            q = torch.clamp(torch.round((w - zero) / safe), 0, levels)
            deq = q * scale + zero
        Q1[:, :, i : i + 1] = q
        D1[:, :, i : i + 1] = deq
        err = (w - deq) / Hinv1[:, i, i].view(B, 1, 1)
        W1[:, :, i:] -= torch.bmm(err, Hinv1[:, i : i + 1, i:])
        E1[:, :, i : i + 1] = err
    return Q1, D1, S1, Z1, E1


def _block_runner(B, rows, n, group, bits, mode, clip_grid, device):
    """A replayable CUDA graph of _block for these shapes (SN56_GPTQ_GRAPH, default on): ~10 launches per column become
    one replay per block. None off CUDA or when disabled; a failed capture falls back to the eager block."""
    import os

    if device.type != "cuda" or os.environ.get("SN56_GPTQ_GRAPH", "1") != "1":
        return None
    Wb = torch.zeros(B, rows, n, device=device)
    Hb = torch.eye(n, device=device).expand(B, n, n).contiguous()
    try:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm-up outside the capture (allocator, cuBLAS handles)
            for _ in range(2):
                _block(Wb.clone(), Hb, group, bits, mode, clip_grid)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = _block(Wb, Hb, group, bits, mode, clip_grid)
    except Exception:  # noqa: BLE001
        return None

    def run(W1, Hinv1):
        Wb.copy_(W1)
        Hb.copy_(Hinv1)
        g.replay()
        return tuple(o.clone() for o in outs)

    return run


def gptq_batch(W: torch.Tensor, H: torch.Tensor, bits: int, group: int, mode: str, clip_grid=(1.0,), blocksize: int = 128,
               percdamp: float = 0.01) -> list[GPTQResult]:
    """gptq() for B problems at once: W [B, rows, cols], H [B, cols, cols] -> B results."""
    W = W.float().clone()
    H = H.float().clone()
    B, rows, cols = W.shape
    if cols % group or blocksize % group:
        raise ValueError(f"cols {cols} / blocksize {blocksize} must be multiples of group {group}")
    diag = torch.diagonal(H, dim1=1, dim2=2)
    dead = diag == 0  # [B, cols]
    diag[dead] = 1.0
    W.masked_fill_(dead.unsqueeze(1), 0.0)
    damp = percdamp * diag.mean(1)  # [B]
    diag += damp.unsqueeze(1)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    G = cols // group
    Q = torch.zeros(B, rows, cols, device=W.device)
    D = torch.zeros(B, rows, cols, device=W.device)
    S = torch.zeros(B, rows, G, device=W.device)
    Z = torch.zeros(B, rows, G, device=W.device)
    import os

    tri = None
    if W.device.type == "cuda" and os.environ.get("SN56_GPTQ_TRITON", "0") == "1" and cols % blocksize == 0 \
            and blocksize & (blocksize - 1) == 0:
        from quantkit_c72.gptq_triton import gptq_block as tri  # one kernel per block (bit-exact with _block)
    run = None if tri is not None or cols % blocksize else _block_runner(B, rows, blocksize, group, bits, mode, tuple(clip_grid), W.device)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        Hinv1 = Hinv[:, i1:i2, i1:i2]
        if tri is not None:
            q1, d1, s1, z1, e1 = tri(W[:, :, i1:i2], Hinv1, group, bits, mode, clip_grid)
        elif run is not None:
            q1, d1, s1, z1, e1 = run(W[:, :, i1:i2], Hinv1)
        else:
            q1, d1, s1, z1, e1 = _block(W[:, :, i1:i2].clone(), Hinv1, group, bits, mode, clip_grid)
        Q[:, :, i1:i2], D[:, :, i1:i2] = q1, d1
        S[:, :, i1 // group : i2 // group], Z[:, :, i1 // group : i2 // group] = s1, z1
        W[:, :, i2:] -= torch.bmm(e1, Hinv[:, i1:i2, i2:])
    if mode == "ct":
        return [GPTQResult(Q[b].to(torch.int8), S[b].to(torch.bfloat16), Z[b].to(torch.int8), D[b]) for b in range(B)]
    return [GPTQResult(Q[b].to(torch.uint8), S[b].to(torch.float16), Z[b].to(torch.float16), D[b]) for b in range(B)]


@torch.no_grad()
def quantise_teacher(model, samples: list[torch.Tensor], choose, on_result, log=print, percdamp: float = 0.01,
                     robust: float = 0.0, chunk: int = 6) -> None:
    """quantise_model for the teacher-input start (on_result must NOT write into the model: every layer sees the bf16
    model's inputs), batched: Linears that read the same input tensor share one Hessian (q/k/v, gate/up) and are
    stacked along the rows into one problem; every `chunk` layers, problems of equal shape and format run as one
    gptq_batch call. The same results as quantise_model with a non-writing on_result (rows of a GPTQ problem are
    independent given H)."""
    import os

    tf32 = os.environ.get("SN56_GPTQ_TF32", "0") == "1"
    buf_tokens = int(os.environ.get("SN56_GPTQ_HBUF", "8192"))  # rows per x^T x GEMM
    layers, path = _decoder_layers(model)
    dev = next(model.parameters()).device
    cache = []

    def catch(module, args, kwargs):
        h = args[0] if args else kwargs.pop("hidden_states")
        kw = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        cache.append([h, args[1:], kw])
        raise _Stop

    handle = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    for s in samples:
        try:
            model(input_ids=s.to(dev), use_cache=False)
        except _Stop:
            pass
    handle.remove()
    pending = []  # (layer index, [member names], [weights], H, choice)

    def flush():
        by = {}
        for li, names, ws, H, choice in pending:
            W = torch.cat(ws, 0)
            by.setdefault((tuple(W.shape), choice), []).append((li, names, ws, W, H))
        for (shape, choice), items in by.items():
            bits, group, mode, clip = choice
            res = gptq_batch(torch.stack([it[3] for it in items]), torch.stack([it[4] for it in items]), bits, group, mode, clip,
                             percdamp=percdamp)
            for (li, names, ws, W, H), r in zip(items, res):
                a = 0
                for n, w in zip(names, ws):
                    b = a + w.shape[0]
                    on_result(n, GPTQResult(r.q[a:b], r.scale[a:b], r.zero[a:b], r.deq[a:b]))
                    a = b
        pending.clear()

    for li, layer in enumerate(layers):
        prefix = f"{path}.{li}."
        linears = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        key_of: dict = {}  # linear -> the first linear that read the same input tensor (its Hessian's owner)
        hess, buf, nbuf = {}, {}, {}

        def make_hook(n):
            def hook(module, inp):
                x0 = inp[0]
                got = seen.get(id(x0))
                if got is not None and got[1] is x0:  # the same tensor an earlier linear of this forward read: share
                    key_of.setdefault(n, got[0])
                    return
                seen[id(x0)] = (n, x0)  # the reference keeps x0 alive, so its id cannot be reused by a later tensor
                key_of.setdefault(n, n)
                x = x0.reshape(-1, x0.shape[-1]).float()
                if robust > 0:  # per sample, as quantise_model: tokens far above this sample's median norm are left out
                    nr = x.norm(dim=1)
                    x = x[nr <= robust * nr.median()]
                if x.shape[0] == 0:
                    return
                # Plain sum of x^T x: GPTQ is invariant to a global scale of H (the damping is a fraction of its mean
                # diagonal), so quantise_model's running 2/n rescale of the whole H after every sample (two full passes
                # over 14336^2 floats per sample for down_proj) is not needed. Rows of several samples go into one GEMM.
                buf.setdefault(n, []).append(x)
                nbuf[n] = nbuf.get(n, 0) + x.shape[0]
                if nbuf[n] >= buf_tokens:
                    _drain(n)

            return hook

        def _drain(n):
            if not buf.get(n):
                return
            x = torch.cat(buf.pop(n))
            nbuf[n] = 0
            if n not in hess:
                hess[n] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
            if tf32:  # SN56_GPTQ_TF32=1: x^T x on TF32 tensor cores (fp32 accumulate); down_proj's 14336^2 dominates
                prev = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = True
                try:
                    hess[n].addmm_(x.t(), x)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev
            else:
                hess[n].addmm_(x.t(), x)

        hooks = [m.register_forward_pre_hook(make_hook(n)) for n, m in linears.items()]
        for item in cache:  # teacher inputs: this forward's output is also the next layer's input (weights unchanged)
            seen: dict = {}
            out = layer(item[0], *item[1], **item[2])
            item[0] = out[0] if isinstance(out, (tuple, list)) else out
        for hk in hooks:
            hk.remove()
        for n in list(buf):
            _drain(n)
        groups: dict = {}
        for n in linears:
            groups.setdefault(key_of.get(n, n), []).append(n)
        for owner, members in groups.items():
            chosen = [(prefix + n + ".weight", linears[n].weight.data) for n in members if choose(prefix + n + ".weight") is not None]
            if not chosen or owner not in hess:
                continue
            choice = choose(chosen[0][0])
            same = [(nm, w) for nm, w in chosen if choose(nm) == choice]
            pending.append((li, [nm for nm, _ in same], [w for _, w in same], hess.pop(owner), choice))
            for nm, w in chosen:  # a member with another format: its own problem on the shared Hessian
                if choose(nm) != choice:
                    pending.append((li, [nm], [w], pending[-1][3], choose(nm)))
        hess.clear()
        if (li + 1) % chunk == 0 or li + 1 == len(layers):
            flush()
            log(f"gptq (batched) through layer {li + 1}/{len(layers)}")


# ---- E8 inside the error feedback (plan C5b, the king's freeform start) ---------------------------------------------
def gptq_e8(W: torch.Tensor, H: torch.Tensor, S: torch.Tensor, blocksize: int = 128, percdamp: float = 0.01) -> torch.Tensor:
    """GPTQ with E8 vector quantisation along the rows: columns in natural order; each column w / S[:, j] is rounded to
    the nearest E8 point of every stripe of eight rows (quantkit_c72.e8, clipped to +-(K-1)), and its error feeds forward to
    the later columns exactly as in gptq(). W [o, i] (o a multiple of 8), S [o, i] steps (row x column), H [i, i].
    Returns the dequantised weight P x S (float32); P = result / S are E8 points."""
    from quantkit_c72.e8 import quantise as e8q

    W = W.float().clone()
    H = H.float().clone()
    S = S.float().expand_as(W)
    rows, cols = W.shape
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += torch.eye(cols, device=H.device) * (percdamp * torch.mean(torch.diag(H)))
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    D = torch.zeros(rows, cols, device=W.device)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            s = S[:, i1 + i : i1 + i + 1]
            w = W1[:, i : i + 1]
            deq = e8q(w / s) * s
            D[:, i1 + i : i1 + i + 1] = deq
            err = (w - deq) / Hinv1[i, i]
            W1[:, i:] -= err @ Hinv1[i : i + 1, i:]
            E1[:, i : i + 1] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return D


@torch.no_grad()
def e8_teacher_start(model, samples: list[torch.Tensor], steps_of, log=print, robust: float = 0.0) -> dict:
    """The freeform E8 start with the error feedback inside (plan C5b): for every Linear that steps_of(name) returns
    steps S [o, i] for (E8 layers), gptq_e8 on its teacher-input Hessian. Walks the layers on the bf16 teacher's
    inputs (the model is not changed), one layer's Hessians at a time. Returns {weight name: dequantised float32 (CPU)}."""
    layers, path = _decoder_layers(model)
    dev = next(model.parameters()).device
    cache = []

    def catch(module, args, kwargs):
        h = args[0] if args else kwargs.pop("hidden_states")
        cache.append([h, args[1:], {k: v for k, v in kwargs.items() if k != "hidden_states"}])
        raise _Stop

    handle = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    for s in samples:
        try:
            model(input_ids=s.to(dev), use_cache=False)
        except _Stop:
            pass
    handle.remove()
    out = {}
    for li, layer in enumerate(layers):
        prefix = f"{path}.{li}."
        linears = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear) and steps_of(prefix + n + ".weight") is not None}
        hess = {n: None for n in linears}

        def make_hook(n):
            def hook(module, inp):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                if robust > 0:
                    nr = x.norm(dim=1)
                    x = x[nr <= robust * nr.median()]
                if x.shape[0] == 0:
                    return
                if hess[n] is None:
                    hess[n] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
                hess[n].addmm_(x.t(), x)  # plain sum: GPTQ is invariant to H's scale

            return hook

        hooks = [m.register_forward_pre_hook(make_hook(n)) for n, m in linears.items()]
        for item in cache:  # teacher inputs: this forward's output is the next layer's input
            o = layer(item[0], *item[1], **item[2])
            item[0] = o[0] if isinstance(o, (tuple, list)) else o
        for h in hooks:
            h.remove()
        for n, m in linears.items():
            name = prefix + n + ".weight"
            if hess[n] is not None:
                out[name] = gptq_e8(m.weight.data, hess[n], steps_of(name).to(m.weight.device)).cpu()
            hess[n] = None
        log(f"E8 error-feedback start: layer {li + 1}/{len(layers)}")
    return out
