"""Separable-step freeform path ("sep"): fixed E8 codes from sensitivity steps and error feedback, then step training.

Stages (each one an mfu.Meter and a timeline phase):
  stats    one pass on the bf16 model's inputs, layer by layer: the input Gram of every group of Linears that read the
           same tensor (q/k/v, gate/up) and, from it, U, the upper Cholesky factor of the Gram's inverse; then a pass with
           gradients for G, the summed squared loss gradient at every Linear's output rows (the head's rows included).
  plan     steps for alpha = 1: row a[i] = (G[i]/T + d mean)^-1/2; column b[j] = U[j, j] sqrt(T) where a Gram exists
           (after error feedback every column then costs about the same), else (X[j]/T + d mean)^-1/2. One global alpha
           scales every matrix: S = bf16(alpha a) x b, the steps the coder stores.
  search   training-free: round every matrix at alpha (E8 inside the error feedback, quantkit_c72.sep_triton, all groups of a
           shape in one batch), put the weights into the model, measure calibration r and the size estimate; a secant
           on ln(r - 1) against ln(alpha) aims at r_aim.
  steps    the codes fixed, per-row and per-column step multipliers (SepLinear) and the norms/biases trained by
           distillation through quantkit_c72.qat.train (teacher cache, compact vocabulary head, label CE switch).
The coded embedding (tied to the head on Qwen) is rounded without feedback, its rows' steps from the head's G with a
cap that keeps every row's codes from vanishing; it is not step-trained."""

import math
import os
import time
from dataclasses import dataclass, field

import torch

from quantkit_c72.heads import logits as _head_logits  # p55: granite logits_scaling / softcap in the stats passes

from quantkit_c72 import timeline

_PAD_MULT = max(1, int(os.environ.get("SN56_PAD_MULT", "8")))  # see qat._PAD_MULT

DAMP = 0.01  # relative damping of G, X and the Gram diagonal
ROW_TAU = float(os.environ.get("SEP_ROW_TAU", "0.75"))  # embedding rows: step <= ROW_TAU x the row rms of W / b (every row keeps a non-zero code)
MULT_LIMIT = (math.exp(-0.2), math.exp(0.2))  # step training: each step within a factor e^0.2 of its rounding step
# Row step floor: every row's step >= max_j |W[i, j] / b[j]| / CODE_PMAX, so |P| <= CODE_PMAX before error feedback.
# The coder and every kept code are int16 D = 2P (|D| <= 32767); trained multipliers (e^+-0.2 on row and column) can
# grow a re-rounding's codes ~1.5x, hence 10000. Llama-8B (af6e 11-29): massive-activation weights of layers.1 down_proj,
# the untied embedding and head reached |2P| 91,922 / 47,851 / 42,715 at the R2 alpha; the int16 copies wrapped around
# (the in-process eval used the float codes: calibration r 1.039, the decoded model test r 3.93).
CODE_PMAX = float(os.environ.get("SEP_CODE_PMAX", "10000"))
D_MAX = 32767


@dataclass
class Group:
    names: list  # member weight names, stacked along the rows in this order
    rows: list
    U: torch.Tensor  # [n, n] float32 upper factor of the inverse Gram
    X: torch.Tensor  # [n] diagonal of the Gram (summed squares of the input)
    tokens: int


@dataclass
class Plan:
    groups: dict = field(default_factory=dict)  # owner -> Group
    a: dict = field(default_factory=dict)  # name -> row steps for alpha 1 [o]
    b: dict = field(default_factory=dict)  # name -> column steps [i]
    owner: dict = field(default_factory=dict)  # name -> group owner (feedback) or None
    cap: dict = field(default_factory=dict)  # name -> row step cap [o] (embedding)
    floor: dict = field(default_factory=dict)  # name -> row step floor [o] (int16 code range, CODE_PMAX)
    seconds: dict = field(default_factory=dict)


# Untied models (separate input embedding and head, the 7-8B ones): row cap UNTIED_TAU x row rms instead of ROW_TAU, and never
# above the row's largest |W / b| / 1.4, so no row can round to all zeros. taf6e 11-30, R2 stage, validator-scored:
# caps 0.75 -> test r 1.0374 at 2,463.0 MB; caps 1.5 -> test r 1.0343 at 2,440.9 MB (embedding 148.8 -> 100.3 MB, head
# 163.7 -> 128.3 MB): about -1.8% at equal r. ROW_TAU stays for the tied table, which is both embedding and head.
UNTIED_TAU = 1.5


def _untied_cap(W: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    rms, top = [], []
    for i in range(0, W.shape[0], 8192):
        x = W[i : i + 8192].float() / b[None, :]
        rms.append(x.pow(2).mean(1).sqrt())
        top.append(x.abs().amax(1))
    rms, top = torch.cat(rms), torch.cat(top)
    cap = tau * rms
    if tau > ROW_TAU:
        cap = torch.minimum(cap, top / 1.4)
    return cap.clamp_min(1e-12)


def _inverse_factor(H: torch.Tensor, damp: float = DAMP) -> torch.Tensor:
    # float32 by default: float64 Cholesky inversions of 28 x 8960^2 Grams took ~50 s on an L40 (slow FP64);
    # SEP_FACTOR_F64=1 for the old path
    damp = float(os.environ.get("SEP_GRAM_DAMP", damp))  # WaterSIC (arXiv 2603.04956) uses 1e-4 with dead features erased
    H = H.double() if os.environ.get("SEP_FACTOR_F64") == "1" else H.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    H += torch.eye(H.shape[0], device=H.device, dtype=H.dtype) * (damp * torch.diag(H).mean())
    L = torch.linalg.cholesky(H)
    return torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True).float()


@torch.no_grad()
def collect_grams(model, samples: list, names: set, log=print, tf32: bool = True) -> dict:
    """Input Grams of every group of `names` (Linears reading one tensor), walking the layers on the bf16 model's own
    inputs; returns {owner: Group} with U and the Gram diagonal. samples: [1, T] token tensors."""
    from quantkit_c72.gptq import _Stop, _decoder_layers

    layers, path = _decoder_layers(model)
    dev = next(model.parameters()).device
    cache = []

    def catch(module, args, kwargs):
        h = args[0] if args else kwargs.pop("hidden_states")
        cache.append([h, args[1:], {k: v for k, v in kwargs.items() if k != "hidden_states"}])
        raise _Stop

    hd = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    for s in samples:
        try:
            model(input_ids=s.to(dev), use_cache=False)
        except _Stop:
            pass
    hd.remove()
    tokens = sum(int(s.numel()) for s in samples)
    out = {}
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        for li, layer in enumerate(layers):
            prefix = f"{path}.{li}."
            lin = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear) and prefix + n + ".weight" in names}
            owner_of, hess, seen = {}, {}, {}

            def make(n):
                def hook(module, inp):
                    x0 = inp[0]
                    got = seen.get(id(x0))
                    if got is not None and got[1] is x0:
                        owner_of.setdefault(n, got[0])
                        return
                    seen[id(x0)] = (n, x0)
                    owner_of.setdefault(n, n)
                    x = x0.reshape(-1, x0.shape[-1]).float()
                    if n not in hess:
                        hess[n] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
                    hess[n].addmm_(x.t(), x)

                return hook

            hooks = [m.register_forward_pre_hook(make(n)) for n, m in lin.items()]
            for item in cache:
                seen.clear()
                o = layer(item[0], *item[1], **item[2])
                item[0] = o[0] if isinstance(o, (tuple, list)) else o
            for h in hooks:
                h.remove()
            members: dict = {}
            for n in lin:
                members.setdefault(owner_of.get(n, n), []).append(n)
            for own, ms in members.items():
                if own not in hess:
                    continue
                H = hess.pop(own)
                key = prefix + own
                out[key] = Group([prefix + m + ".weight" for m in ms], [lin[m].weight.shape[0] for m in ms], _inverse_factor(H), torch.diag(H).clone(), tokens)
                del H
            hess.clear()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    del cache
    log(f"sep stats: Grams of {len(out)} groups from {tokens} tokens")
    return out


def collect_sensitivity(model, batches: list, names: list, log=print) -> tuple:
    """G[name] = summed squared loss gradient at every output row of each Linear in `names` (lm_head included when
    listed), X_head = summed squared inputs of the head, over the label positions' cross-entropy; returns (G, X_head,
    tokens)."""
    import torch.nn.functional as F

    from quantkit_c72.heads import logits as head_logits

    G, mods, hooks, xh = {}, dict(model.named_modules()), [], {}

    def make(n):
        def fh(mod, inp, out):
            if n == "lm_head.weight":
                x = inp[0].detach().float()
                xh["X"] = xh.get("X", 0) + x.pow(2).reshape(-1, x.shape[-1]).sum(0)
            out.register_hook(lambda g: G.__setitem__(n, G.get(n, 0) + g.float().pow(2).reshape(-1, g.shape[-1]).sum(0)))

        return fh

    for n in names:
        hooks.append(mods[n[: -len(".weight")]].register_forward_hook(make(n)))
    for p in model.parameters():
        p.requires_grad_(False)
    e = model.get_input_embeddings().weight
    e.requires_grad_(True)
    tokens = 0
    try:
        for ids, lab, att in batches:
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
            tgt = lab[:, 1:]
            pos = tgt != -100
            logits = _head_logits(model, h[pos])  # the head only at the label positions (as collect_onepass)
            loss = F.cross_entropy(logits, tgt[pos], reduction="sum")
            loss.backward()
            tokens += int(att.sum())
            e.grad = None
            del h, logits, loss
    finally:
        for h in hooks:
            h.remove()
        e.requires_grad_(False)
    return G, xh.get("X"), tokens


def make_plan(model, groups: dict, G: dict, g_tokens: int, x_head, embed_name: str | None, log=print,
              untied_embed: str | None = None) -> Plan:
    """Row and column steps for alpha = 1 of every grouped Linear and of the coded embedding.

    Tied models with SEP_TIED_EF=1 (tie_head_group): embed_name is the member of the head's group ("lm_head", the
    head's input Gram at the label positions), so the shared table gets error feedback like an untied head; its rows
    keep the tied plain path's steps (the head's G) and cap (ROW_TAU x row rms of W / b), b being the group's columns.

    Untied models: the head is a group like the layers (collect_onepass head_gram; rows capped as the tied embedding's:
    every row keeps a non-zero code) and untied_embed (with collect_onepass embed_stats) is coded by plain rounding:
    the summed squared gradient of embedding element (v, j) is s[v, j] = sum over the tokens t = v of g[t, j]^2, taken
    as rank one, rows r[v] x columns c[j] / sum(r); the steps 1 / sqrt(r[v] / T) and 1 / sqrt(c[j] / sum(r)) have the
    layers' units (their step product is sqrt(T / (G X / T)))."""
    pl = Plan(groups=groups)
    tied_ef = embed_name is not None and any(embed_name in g.names for g in groups.values())
    norm = lambda v, t: (v.float() / t + DAMP * (v.float() / t).mean()).rsqrt()
    for own, g in groups.items():
        T = g.tokens
        bcol = (torch.diag(g.U) * math.sqrt(T)).to(torch.bfloat16).float()  # the coder stores column steps as bf16
        for n in g.names:
            pl.a[n] = norm(G[HEAD if n == embed_name else n], g_tokens)  # the tied table's rows: the head's G
            pl.b[n] = bcol
            pl.owner[n] = own
            if n == HEAD and os.environ.get("SEP_HEAD_CAP", "1") == "1":
                W = model.get_parameter(n).detach().float()
                # SEP_HEAD_TAU: the untied head's own cap (default ROW_TAU). taf6e 11-30: the head is 163.7 MB at 2.49 bits
                # per weight and a x1.3 step moves only 4.5 MB of it: nearly every row sits AT the cap.
                pl.cap[n] = _untied_cap(W, bcol.to(W.device), float(os.environ.get("SEP_HEAD_TAU", UNTIED_TAU)))
                del W
            elif n == embed_name:  # tied table with error feedback: the tied cap, on the group's column steps
                W = model.get_parameter(n).detach().float()
                pl.cap[n] = ROW_TAU * (W / bcol.to(W.device)[None, :]).pow(2).mean(1).sqrt().clamp_min(1e-12)
                del W
    if untied_embed is not None and untied_embed + EMB_ROWS in G:
        r, c = G[untied_embed + EMB_ROWS], G[untied_embed + EMB_COLS]
        W = model.get_parameter(untied_embed).detach().float()
        a = norm(r, g_tokens)
        b = norm(c, float(r.sum().clamp_min(1e-30))).to(torch.bfloat16).float()
        pl.a[untied_embed], pl.b[untied_embed], pl.owner[untied_embed] = a, b, None
        # SEP_EMB_TAU: the untied input embedding's cap (default ROW_TAU): 148.8 MB at 2.27 bits, 0.2 MB moved by x1.3
        pl.cap[untied_embed] = _untied_cap(W, b.to(W.device), float(os.environ.get("SEP_EMB_TAU", UNTIED_TAU)))
        del W
    if embed_name is not None and not tied_ef and "lm_head.weight" in G and x_head is not None:
        W = model.get_parameter(embed_name).detach().float()
        a = norm(G["lm_head.weight"], g_tokens)
        b = norm(x_head, g_tokens).to(torch.bfloat16).float()
        pl.a[embed_name], pl.b[embed_name], pl.owner[embed_name] = a, b, None
        pl.cap[embed_name] = ROW_TAU * (W / b[None, :]).pow(2).mean(1).sqrt().clamp_min(1e-12)
    set_floors(model, pl, log=log)
    log(f"sep plan: {len(pl.a)} coded matrices ({sum(1 for n in pl.owner if pl.owner[n]) } with error feedback)")
    return pl


@torch.no_grad()
def set_floors(model, pl: Plan, pmax: float | None = None, log=print) -> None:
    """pl.floor[n] = max_j |W[i, j] / b[j]| / pmax per row: at or above it no code exceeds pmax before feedback."""
    pmax = pmax or CODE_PMAX
    for n in pl.a:
        W = model.get_parameter(n).detach()
        b = pl.b[n].to(W.device).float()
        f = torch.cat([(W[i : i + 8192].float().abs() / b[None, :]).amax(1) for i in range(0, W.shape[0], 8192)]) / pmax
        pl.floor[n] = f.to(pl.a[n].device)


def to_d16(P2: torch.Tensor, name: str = "") -> torch.Tensor:
    """2P as int16, refusing codes beyond the int16 range (the cast would wrap them around silently)."""
    m = float(P2.abs().max()) if P2.numel() else 0.0
    if m > D_MAX:
        raise ValueError(f"sep: {name} |2P| {m:.0f} beyond int16 (row step floors: SEP_CODE_PMAX)")
    return P2.to(torch.int16)


def code_bits(P2: torch.Tensor) -> float:
    """Size estimate of E8 codes D = 2P: zeroth-order entropy of D less the eighth coordinates' saving (as e8.size_bits,
    any width)."""
    from quantkit_c72.e8 import PARITY_SAVING

    _, c = torch.unique(P2.to(torch.int32), return_counts=True)
    p = c.double() / c.sum()
    return float(-(p * p.log2()).sum() * c.sum()) - PARITY_SAVING * P2.numel() / 8


def code_bits_t(P2: torch.Tensor) -> torch.Tensor:
    """code_bits as a GPU scalar, with no host sync (a histogram over the int16 range instead of torch.unique), for
    roundings queued on a side stream while the previous point is measured."""
    from quantkit_c72.e8 import PARITY_SAVING

    c = torch.bincount((P2.reshape(-1).to(torch.int32) + 32768), minlength=65536).double()
    p = c / c.sum()
    h = torch.where(p > 0, -p * torch.log2(p.clamp_min(1e-300)), torch.zeros_like(p)).sum() * c.sum()
    return h - PARITY_SAVING * P2.numel() / 8


def row_steps(pl: Plan, n: str, alpha: float) -> torch.Tensor:
    """The stored row steps at alpha: bf16(alpha a), capped (embedding)."""
    a = alpha * pl.a[n]
    if n in pl.cap:
        a = torch.minimum(a, pl.cap[n].to(a.device))
    if n in pl.floor:  # after the cap: the code range wins over the embedding's non-zero-code cap
        a = torch.maximum(a, pl.floor[n].to(a.device))
    return a.to(torch.bfloat16).float()


RDOQ_LAM = float(os.environ.get("SEP_RDOQ_LAM", "0"))  # > 0: stage-2 rounding by D + lam R (sep_triton.fb_e8_rdoq)
RDOQ_EMB = float(os.environ.get("SEP_RDOQ_EMB", "0"))  # > 0: the embedding (no Gram group) by D + lam R too (rdoq_plain)


# SEP_PRICE_REAL (p49, sep_freeform sets it; empty = the flat SEP_BYTES_RATIO for every matrix, as before): name -> that
# matrix's coder ratio / the flat ratio. round_all weighs each matrix's order-0 bits by it, so the size search prices an
# embedding at its real ~0.54 x order-0 and a v_proj at ~0.85 instead of 0.70 for all.
PRICE: dict = {}


def priced_bits(n: str, nb):
    """nb (order-0 bits of matrix n) weighted by PRICE (the flat ratio's units); unchanged when PRICE is empty."""
    return nb * PRICE[n] if PRICE and n in PRICE else nb


ROW_KEEP: dict = {}  # name -> bool [rows]: only these rows are coded (the others are zero: pruned MLP neurons, kind e8m)
POST_ROT: dict = {}  # name -> (seed, block): the coded matrix is W R (L2, randomized block Hadamard); decode rotates back


def rot_signs(n: int, seed: int) -> torch.Tensor:
    import numpy as np

    return torch.from_numpy((np.random.RandomState(seed).randint(0, 2, n) * 2 - 1).astype(np.float32))


def rot_block(n: int) -> int:
    """The largest power of two dividing n, at most 1024."""
    b = 1
    while n % (2 * b) == 0 and 2 * b <= 1024:
        b *= 2
    return b


def fwht_blocks(x: torch.Tensor, bs: int) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform of every block of bs along the last dim (float32 butterflies: exact IEEE
    adds, the same bits on CPU and GPU; the decoder has the same code)."""
    sh = x.shape
    y = x.float().reshape(-1, sh[-1] // bs, bs)
    h = 1
    while h < bs:
        y = y.reshape(y.shape[0], y.shape[1], bs // (2 * h), 2, h)
        a, b = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = torch.stack((a + b, a - b), 3)
        h *= 2
    return (y.reshape(sh) * torch.tensor(1.0 / math.sqrt(bs), dtype=torch.float32, device=x.device)).reshape(sh)


def rot_fwd(W: torch.Tensor, seed: int, bs: int) -> torch.Tensor:
    """W R, R = diag(signs) blockdiag(H_bs) / sqrt(bs)."""
    return fwht_blocks(W.float() * rot_signs(W.shape[-1], seed).to(W.device), bs)


def rot_inv(Wt: torch.Tensor, seed: int, bs: int) -> torch.Tensor:
    """W = (W R) R^T: the transform, then the signs."""
    return fwht_blocks(Wt.float(), bs) * rot_signs(Wt.shape[-1], seed).to(Wt.device)


PLAIN_MASK: dict = {}  # name -> bool [rows]: rows coded as exact zeros (L5: tokens absent from the task's data)


def nearest_masked(X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """2P of the nearest E8 point of every stripe (8 rows at one column) of X [o, i] with the rows in `mask` fixed at 0:
    stripes without masked rows as e8.nearest; a stripe with a masked row on the integer coset (D8: the half coset has
    no zero coordinate), its parity fixed on the unmasked coordinate rounded worst (all masked: 0)."""
    from quantkit_c72.e8 import nearest

    P2 = 2.0 * nearest(X)
    o, i = X.shape
    ms = mask.reshape(o // 8, 8)
    hit = ms.any(1)
    if not bool(hit.any()):
        return P2
    xs = X.reshape(o // 8, 8, i)[hit].float()  # [h, 8, i]
    m = ms[hit][:, :, None].expand_as(xs)
    r = torch.where(m, torch.zeros_like(xs), torch.round(xs))
    odd = torch.remainder(r.sum(1, keepdim=True), 2) != 0
    d = torch.where(m, torch.full_like(xs, -1.0), (xs - r).abs())
    k = d.argmax(1, keepdim=True)  # the unmasked coordinate rounded worst
    dk = (xs - r).gather(1, k)
    alt = r.gather(1, k) + torch.where(dk >= 0, 1.0, -1.0)
    has = (~ms[hit]).any(1)[:, None, None].expand(-1, 1, i)
    r = torch.where(odd & has, r.scatter(1, k, alt), r)
    r = torch.where(m, torch.zeros_like(r), r)
    out = P2.reshape(o // 8, 8, i)
    out[hit] = 2.0 * r
    return out.reshape(o, i)


PLAIN_FILL: dict = {}  # name -> (keep bool [rows], a multiple of 8; fill [cols]): only kept rows coded, the others = fill


def fill_rows(name: str, keep_frac_rows: torch.Tensor, W: torch.Tensor) -> tuple:
    """(keep, fill) for PLAIN_FILL: the rows in keep_frac_rows, padded to a multiple of 8 with the largest-norm others;
    fill = bf16 mean of the rows left out (as a tied head row it lowers their total probability: exp(mean) <= mean exp)."""
    keep = keep_frac_rows.clone().bool().to(W.device)
    pad = (-int(keep.sum())) % 8
    if pad:
        nrm = W.float().pow(2).sum(1).masked_fill(keep, -1.0)
        keep[nrm.topk(pad).indices] = True
    fill = W[~keep].float().mean(0).to(torch.bfloat16)
    return keep, fill


def attach_fill(fin: dict) -> dict:
    """fin {name: dict(p2, row, col)} for the writer: PLAIN_FILL entries get their keep mask and fill (kind e8m),
    POST_ROT entries their rotation (seed, block)."""
    for n, (keep, fill) in PLAIN_FILL.items():
        if n in fin:
            fin[n]["keep"], fin[n]["fill"] = keep.cpu(), fill.cpu()
    for n, r in POST_ROT.items():
        if n in fin:
            fin[n]["rot"] = list(r)
    for n, km in ROW_KEEP.items():  # pruned rows: kind e8m with a zero fill row (only the bitmap is paid)
        if n in fin:
            fin[n]["keep"], fin[n]["fill"] = km.cpu(), torch.zeros(fin[n]["p2"].shape[1], dtype=torch.bfloat16)
    return fin


def decoded_of(f: dict) -> torch.Tensor:
    """What the decoder outputs for one fin entry (bf16): P x row x col, the left-out rows = fill."""
    t = ((f["p2"].float() * 0.5 * f["row"].float()[:, None]) * f["col"].float()[None, :]).to(torch.bfloat16)
    if "rot" in f:
        t = rot_inv(t, *f["rot"]).to(torch.bfloat16)
    if "keep" in f:
        t[~f["keep"]] = f["fill"].to(torch.bfloat16)
    return t


def _fill(param, name) -> None:
    """Rows left out of the code take the fill value (the decoder's)."""
    if name in PLAIN_FILL:
        keep, fill = PLAIN_FILL[name]
        keep = keep.to(param.device)
        param.data[~keep] = fill.to(param.device).to(param.dtype)


def _plain_codes(W, S, name=None):
    """The embedding's codes 2P at steps S: nearest E8 (PLAIN_MASK rows exact zeros; PLAIN_FILL: only the kept rows,
    on stripes of consecutive kept rows, the others 0 here), or RDOQ at SEP_RDOQ_EMB with tables from the nearest codes."""
    from quantkit_c72.e8 import nearest

    if name in PLAIN_FILL:
        keep = PLAIN_FILL[name][0].to(W.device)
        Wk, Sk = W[keep], S[keep]
        out = torch.zeros(W.shape, device=W.device, dtype=torch.float32)
        out[keep] = 2.0 * torch.cat([nearest(Wk[i : i + 8192] / Sk[i : i + 8192]) for i in range(0, Wk.shape[0], 8192)], 0)
        return out
    if name in PLAIN_MASK:
        mk = PLAIN_MASK[name].to(W.device)
        return torch.cat([nearest_masked(W[i : i + 8192] / S[i : i + 8192], mk[i : i + 8192]) for i in range(0, W.shape[0], 8192)], 0)
    P2 = 2.0 * torch.cat([nearest(W[i : i + 8192] / S[i : i + 8192]) for i in range(0, W.shape[0], 8192)], 0)
    if RDOQ_EMB > 0:
        from quantkit_c72.sep_triton import rdoq_plain, rdoq_tables

        P2 = rdoq_plain(W / S, RDOQ_EMB, rdoq_tables(P2))
    return P2


EF_OFF = [False]  # SEP_EF_PROBE: round_all without error feedback


@torch.no_grad()
def round_all(model, teacher_params: dict, pl: Plan, alpha: float, block: int = int(os.environ.get("SEP_ROUND_BLOCK", "64")), keep: bool = False):
    """Round every coded matrix at alpha and write bf16(P x S) into `model`. Returns (bits estimate, {name: 2P int16}
    when keep, else {})."""
    from quantkit_c72.e8 import nearest
    from quantkit_c72.sep_triton import fb_e8

    ps = dict(model.named_parameters())
    bits, kept = 0.0, {}
    share = {}  # bits per class (attention / mlp / embedding), for the log

    def cls(n):
        return "mlp" if ".mlp." in n else "attention" if ".self_attn." in n else "embedding"

    by_shape: dict = {}
    # coded rows of a member: ROW_KEEP (pruned rows, untied head's odd rows) or, for the tied table with error feedback,
    # PLAIN_FILL's kept rows (L5 / odd vocab: the others decode to the fill row)
    rmask = lambda n: ROW_KEEP[n] if n in ROW_KEEP else PLAIN_FILL[n][0] if n in PLAIN_FILL else None
    eff = lambda n, r: int(rmask(n).sum()) if rmask(n) is not None else r
    kr = lambda n, t: t[rmask(n).to(t.device)] if rmask(n) is not None else t
    for own, g in pl.groups.items():
        for n in g.names:
            if n in PLAIN_MASK:
                raise ValueError(f"sep: {n} has error feedback; PLAIN_MASK (V_VOCAB=zero) is plain rounding only")
        R = sum(eff(n, r) for n, r in zip(g.names, g.rows))
        by_shape.setdefault((R, g.U.shape[0]), []).append(own)
    for shape, owners in by_shape.items():
        for k in range(0, len(owners), 8):  # a few groups per launch bound the stacked copies
            batch = owners[k : k + 8]
            u0 = pl.groups[batch[0]].U
            cd = u0.device if u0.is_cuda else teacher_params[pl.groups[batch[0]].names[0]].device  # Grams on a second GPU: round there
            W = torch.stack([torch.cat([kr(n, teacher_params[n].to(cd).float()) for n in pl.groups[o].names], 0) for o in batch])
            A = torch.stack([torch.cat([kr(n, row_steps(pl, n, alpha).to(W.device)) for n in pl.groups[o].names], 0) for o in batch]).to(W.device)
            B = torch.stack([pl.b[pl.groups[o].names[0]].float() for o in batch]).to(W.device)
            U = torch.stack([pl.groups[o].U for o in batch]).to(W.device)
            if EF_OFF[0]:  # probe: plain nearest rounding (no error feedback) on the same grid
                U = torch.diag_embed(torch.diagonal(U, dim1=1, dim2=2))
            P2 = fb_e8(W, U, A, B, block=block)
            if RDOQ_LAM > 0:  # RDOQ: the plain rounding's codes give each problem its rate tables, then D + lam R
                from quantkit_c72.sep_triton import fb_e8_rdoq, rdoq_tables

                P2 = fb_e8_rdoq(W, U, A, B, RDOQ_LAM, [rdoq_tables(P2[bi]) for bi in range(P2.shape[0])])
            for bi, o in enumerate(batch):
                r0 = 0
                for n, rows in zip(pl.groups[o].names, pl.groups[o].rows):
                    re_ = eff(n, rows)
                    p2 = P2[bi, r0 : r0 + re_]
                    a_n = A[bi, r0 : r0 + re_]
                    if rmask(n) is not None:  # back to the full matrix: the rows left out are zero codes (decoded as the fill)
                        km = rmask(n).to(p2.device)
                        full = torch.zeros(rows, p2.shape[1], device=p2.device, dtype=p2.dtype)
                        full[km] = p2
                        p2 = full
                        a_n = row_steps(pl, n, alpha).to(p2.device)
                    ps[n].data.copy_(((p2 * 0.5 * a_n[:, None]) * B[bi][None, :]).to(ps[n].dtype))  # decoder order
                    if n in POST_ROT:  # L2: the decoder rotates the bf16 weights back (float32 butterflies, then bf16)
                        ps[n].data.copy_(rot_inv(ps[n].data, *POST_ROT[n]).to(ps[n].dtype))
                    _fill(ps[n], n)  # PLAIN_FILL rows (tied table with error feedback) = the decoder's fill
                    nb = priced_bits(n, code_bits(p2))
                    bits += nb
                    share[cls(n)] = share.get(cls(n), 0.0) + nb
                    if keep:
                        kept[n] = to_d16(p2, n)
                    r0 += re_
            del W, A, B, U, P2
    for n, own in pl.owner.items():  # plain rounding (embedding)
        if own is not None:
            continue
        W = teacher_params[n].float()
        A = row_steps(pl, n, alpha).to(W.device)
        S = A[:, None] * pl.b[n].to(W.device)[None, :]
        P2 = _plain_codes(W, S, n)
        ps[n].data.copy_(((P2 * 0.5 * A[:, None]) * pl.b[n].to(W.device)[None, :]).to(ps[n].dtype))
        _fill(ps[n], n)
        nb = priced_bits(n, code_bits(P2))
        bits += nb
        share[cls(n)] = share.get(cls(n), 0.0) + nb
        if keep:
            kept[n] = to_d16(P2, n)
        del W, S, P2
    side = sum(8 * 2 * (pl.a[n].numel() + pl.b[n].numel()) for n in pl.a)  # bf16 row and column steps
    pl.last_share = {k: v / 8e6 for k, v in share.items()}
    return bits + side, kept


def search(measure, alpha0: float, r_aim: float, deadline: float, log=print, max_evals: int = 8, tol: float = 0.003):
    """Training-free alpha search: measure(alpha) -> (r, bytes). A secant on ln(r - 1) against ln(alpha) aims at r_aim,
    stopping within tol or at max_evals / the deadline. Returns the points [(alpha, r, bytes)]."""
    pts = []
    x = math.log(alpha0)
    t_eval = 0.0
    for k in range(max_evals):
        if pts and time.time() + 1.2 * t_eval > deadline:
            break
        t0 = time.time()
        r, nb = measure(math.exp(x))
        t_eval = time.time() - t0
        pts.append((math.exp(x), r, nb))
        log(f"sep search {k + 1}: alpha {math.exp(x):.5g}: calibration r {r:.4f}, about {nb / 1e6:.1f} MB ({t_eval:.0f} s)"
            + (f"; {', '.join(f'{c} {v:.1f} MB' for c, v in sorted(getattr(measure, 'share', {}).items()))}" if getattr(measure, "share", None) else ""))
        if abs(r - r_aim) <= tol:
            break
        ok = [(math.log(a), math.log(max(rr - 1.0, 1e-5))) for a, rr, _ in pts]
        y_aim = math.log(max(r_aim - 1.0, 1e-5))
        if len(ok) == 1:
            x = x + (0.3 if r < r_aim else -0.3)
            continue
        (x1, y1), (x2, y2) = sorted(ok, key=lambda p: abs(p[1] - y_aim))[:2]
        slope = (y2 - y1) / (x2 - x1) if abs(x2 - x1) > 1e-9 else 2.0
        slope = min(6.0, max(0.5, slope))  # r - 1 grows with alpha: a bounded positive slope
        x_new = x1 + (y_aim - y1) / slope
        if min(abs(x_new - math.log(a)) for a, _, _ in pts) < 0.005:  # an alpha already measured: r is noisy (+-0.004) at
            break  # this scale, so a repeat tells nothing new
        x = x_new
    return pts


def pick(pts, r_aim: float, tol: float = 0.003):
    """The point to train: the smallest among those within tol of the aim or below it, else the lowest r."""
    ok = [p for p in pts if p[1] <= r_aim + tol]
    return min(ok, key=lambda p: p[2]) if ok else min(pts, key=lambda p: p[1])


def bf16_round(x: torch.Tensor) -> torch.Tensor:
    """x.to(bfloat16).float() (round to nearest, ties to even) done on the int32 bits: torch.compile (inductor) deletes a
    .to(bfloat16).float() pair inside a compiled graph, so the compiled eval layers measured r with float32 steps while
    the payload stores bf16 ones (12-02; SepLinear eval: 61% of outputs differed from the decoded model)."""
    b = x.detach().float().contiguous().view(torch.int32)
    return ((b + (0x7FFF + ((b >> 16) & 1))) & -65536).view(torch.float32).view(x.shape)


def bf16_round_ste(x: torch.Tensor) -> torch.Tensor:
    """bf16_round with the gradient passed straight through (steps that take a gradient)."""
    return x + (bf16_round(x) - x).detach()


class _StepGrad(torch.autograd.Function):
    """y = x W^T (+ bias) with W = (P x a') x b' fixed for the step; backward gives x's gradient and the multipliers'
    gradients from two reductions, with no weight-sized gradient (the GEMM that dominates a weight's backward):
    dL/dm_row[i] = sum_t g[t, i] y0[t, i] / m_row[i], y0 = x W^T; dL/dm_col[j] = sum_t (g W)[t, j] x[t, j] / m_col[j]."""

    @staticmethod
    def forward(ctx, x, W, bias, m):
        y0 = torch.nn.functional.linear(x, W)
        ctx.save_for_backward(x, W, y0, m)
        return y0 if bias is None else y0 + bias

    @staticmethod
    def backward(ctx, g):
        x, W, y0, m = ctx.saved_tensors
        o = W.shape[0]
        gx = g @ W
        gr = (g.float() * y0.float()).reshape(-1, o).sum(0)
        gc = (gx.float() * x.float()).reshape(-1, x.shape[-1]).sum(0)
        gm = torch.cat([gr, gc]) / m
        need = ctx.needs_input_grad  # (x, W, bias, m): no gradient for an input that does not take one (bias None/frozen)
        gb = g.reshape(-1, o).sum(0) if need[2] else None
        return gx if need[0] else None, None, gb, gm if need[3] else None


_E4M3_MAX, _E5M2_MAX = 448.0, 57344.0


# The fp8 cast and matmul are custom ops: opaque to dynamo inside the compiled decoder layers (traced inline, the
# autograd.Function around them failed: "lift_tracked_freevar_to_input should not be called on root SubgraphTracer").
@torch.library.custom_op("sep::fp8_cast", mutates_args=())
def _fp8_cast(x: torch.Tensor, e5m2: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """(x in fp8 with a per-tensor scale, the scale as a float32 scalar): x ~= q * scale."""
    dt, mx = (torch.float8_e5m2, _E5M2_MAX) if e5m2 else (torch.float8_e4m3fn, _E4M3_MAX)
    scale = x.detach().abs().amax().float().clamp_min(1e-12) / mx
    return (x.float() / scale).to(dt), scale


@_fp8_cast.register_fake
def _(x, e5m2):
    return torch.empty_like(x, dtype=torch.float8_e5m2 if e5m2 else torch.float8_e4m3fn), x.new_empty((), dtype=torch.float32)


def _fp8(x: torch.Tensor, dtype, mx: float):
    return _fp8_cast(x, dtype == torch.float8_e5m2)


@torch.library.custom_op("sep::mm8", mutates_args=())
def _mm8_op(a8: torch.Tensor, sa: torch.Tensor, w8: torch.Tensor, sw: torch.Tensor) -> torch.Tensor:
    """a8 [M, K] @ w8[N, K]^T in fp8 tensor cores (w8 row-major, so w8.t() is the column-major operand), bf16 out."""
    if a8.device.type != "cuda":  # CPU (tests): the same product from the dequantised operands
        return ((a8.float() * sa) @ (w8.float() * sw).t()).to(torch.bfloat16)
    M = a8.shape[0]
    pad = (-M) % 16
    if pad:
        a8 = torch.cat([a8, a8.new_zeros(pad, a8.shape[1])])
    y = torch._scaled_mm(a8, w8.t(), scale_a=sa, scale_b=sw, out_dtype=torch.bfloat16)
    return y[:M] if pad else y


@_mm8_op.register_fake
def _(a8, sa, w8, sw):
    return a8.new_empty((a8.shape[0], w8.shape[0]), dtype=torch.bfloat16)


def _mm8(a8, sa, w8, sw):
    return _mm8_op(a8, sa, w8, sw)


class _StepGradFP8(torch.autograd.Function):
    """_StepGrad with the two big matmuls in fp8 (stage 3 training only; selection r and the artifact stay bf16):
    y = row * (P8 @ fp8(col * x)) with the codes P fixed in e4m3 (exact for |P| <= 16 and halves <= 8), the input
    e4m3 and the output gradient e5m2, each with a per-tensor scale; the multiplier gradients are the same reductions."""

    @staticmethod
    def forward(ctx, x, P8, sP, P8t, row, col, bias, m):
        sh = x.shape
        x2 = x.reshape(-1, sh[-1])
        xc = x2 * col.to(x2.dtype)
        x8, sx = _fp8(xc, torch.float8_e4m3fn, _E4M3_MAX)
        z = _mm8(x8, sx, P8, sP)  # [T, o] = (col * x) @ P^T
        y0 = z * row.to(z.dtype)
        ctx.save_for_backward(x2, P8t, sP, row, col, y0, m)
        ctx.sh = sh
        out = y0 if bias is None else y0 + bias
        return out.reshape(*sh[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, g):
        x2, P8t, sP, row, col, y0, m = ctx.saved_tensors
        o = y0.shape[1]
        g2 = g.reshape(-1, o)
        gr = (g2 * row.to(g2.dtype))
        g8, sg = _fp8(gr, torch.float8_e5m2, _E5M2_MAX)
        graw = _mm8(g8, sg, P8t, sP)  # [T, i] = (g * row) @ P
        gx = graw * col.to(graw.dtype)
        g_row = (g2.float() * y0.float()).sum(0)
        g_col = (gx.float() * x2.float()).sum(0)
        gm = torch.cat([g_row, g_col]) / m
        need = ctx.needs_input_grad
        gb = g2.sum(0) if need[6] else None
        return gx.reshape(ctx.sh) if need[0] else None, None, None, None, None, None, gb, gm if need[7] else None


class SepLinear(torch.nn.Module):
    """A Linear with fixed E8 codes P (stored as D = 2P) and trainable row and column step multipliers:
    weight = bf16(P x (bf16(a x m_row) x (b x m_col))). `scale` holds [m_row; m_col] (train() trains it as a step);
    end_step turns the weight's gradient into theirs (dW/dm_row[i] = W[i, :] / m_row[i], the same for columns)."""

    trains_latent = False

    def __init__(self, lin: torch.nn.Linear, p2: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
        super().__init__()
        dev = lin.weight.device
        o, i = p2.shape
        self.out_features, self.in_features = o, i
        self.register_buffer("p2", p2.to(dev).to(torch.int16))
        self.register_buffer("a", a.to(dev).float())
        self.register_buffer("b", b.to(dev).float())
        self.scale = torch.nn.Parameter(torch.ones(o + i, device=dev))
        self.bias = lin.bias
        self.weight = None
        self.col = None
        self.cached = None

    def steps(self):
        o = self.out_features
        m = self.scale.clamp(*MULT_LIMIT)
        return bf16_round_ste(self.a * m[:o]), bf16_round_ste(self.b * m[o:])  # as stored (integer rounding: compile keeps it)

    def _wf(self):
        ra, cb = self.steps()
        return (self.p2.float() * 0.5 * ra[:, None]) * cb[None, :]  # the decoder's order

    fast = os.environ.get("SEP_FAST_GRAD", "1") == "1"

    @torch.no_grad()
    def begin_step(self):
        self.scale.data.clamp_(*MULT_LIMIT)
        self._w8 = None
        # every cache is built here, outside the compiled layers (a tensor made and stored on the module inside a
        # compiled forward breaks dynamo: "lift_tracked_freevar_to_input should not be called on root SubgraphTracer")
        if self.fp8_mode == "w":  # this step's W, cast to e4m3, written into the same buffers every step (new tensor
            W8, sW = _fp8(self._wf().to(torch.bfloat16), torch.float8_e4m3fn, _E4M3_MAX)  # objects each step recompile)
            if getattr(self, "_w8buf", None) is None:
                self._w8buf = (torch.empty_like(W8), torch.empty_like(sW), torch.empty_like(W8.t().contiguous()),
                               torch.ones(self.out_features, device=W8.device), torch.ones(self.in_features, device=W8.device))
            self._w8buf[0].copy_(W8)
            self._w8buf[1].copy_(sW)
            self._w8buf[2].copy_(W8.t())
            self._w8 = self._w8buf
            self.cached = None
            return
        if self.fp8:  # the fp8 path uses the fixed codes (cached once by _p8) and the current steps directly
            self.cached = None
            return
        self.cached = self._wf().to(torch.bfloat16)
        if not self.fast:
            self.cached.requires_grad_(True)

    @torch.no_grad()
    def end_step(self):
        if self.fast or self.fp8 or self.fp8_mode == "w":  # the gradient went to scale (and bias) in _StepGrad's backward
            self._w8 = None
            self.cached = None
            return
        g, self.cached = self.cached.grad, None
        if g is None:
            return
        o = self.out_features
        gw = g.float() * self._wf()
        m = self.scale.clamp(*MULT_LIMIT)
        self.scale.grad = torch.cat([gw.sum(1) / m[:o], gw.sum(0) / m[o:]])

    def quantised_weight(self):
        return self.cached if self.cached is not None else self._wf().to(torch.bfloat16)

    # SEP_FP8: "0" bf16; "q" fp8 on the codes themselves, unscaled (every integer code |P| <= 16 and half code <= 8 is
    # exact in e4m3; codes up to 448 round by at most 6.25%; a matrix with a code beyond 448 stays on the bf16 path);
    # "w" the plain way: the step's weight W = (P x row) x col cast to e4m3 with a per-tensor scale
    fp8_mode = {"1": "q"}.get(os.environ.get("SEP_FP8", "0"), os.environ.get("SEP_FP8", "0"))

    @property
    def fp8(self):
        if self.fp8_mode == "q":
            self._p8()
            return self._p8c is not False
        return self.fp8_mode == "w"

    @fp8.setter
    def fp8(self, on):
        self.fp8_mode = "q" if on else "0"

    def _p8(self):
        """The codes in e4m3, unscaled (fixed for the whole stage), with a transposed copy for the backward matmul;
        False for a matrix with a code beyond e4m3's range (it trains on the bf16 path)."""
        if getattr(self, "_p8c", None) is None:
            P = self.p2.float() * 0.5
            if float(P.abs().amax()) > _E4M3_MAX:
                self._p8c = False
            else:
                P8 = P.to(torch.float8_e4m3fn)
                self._p8c = (P8, torch.tensor(1.0, device=P.device), P8.t().contiguous())
        return self._p8c

    def forward(self, x):
        if self.fp8_mode == "w" and self.training and torch.is_grad_enabled():  # plain fp8: this step's W cast to e4m3
            if getattr(self, "_w8", None) is None:  # eager use without begin_step (begin_step builds it otherwise)
                self.begin_step()
            W8, sW, W8t, _, _ = self._w8
            m = self.scale.clamp(*MULT_LIMIT)
            one_o, one_i = m[: self.out_features] * 0 + 1, m[self.out_features :] * 0 + 1  # (graph values, as in mode q)
            b = None if self.bias is None else self.bias.to(x.dtype)
            # _StepGradFP8 with unit row and column steps on this step's e4m3 weight is exactly the plain-fp8 product and
            # its multiplier gradients (a separate autograd.Function for it failed to trace in compiled layers in torch 2.11)
            return _StepGradFP8.apply(x, W8, sW, W8t, one_o, one_i, b, self.scale.clamp(*MULT_LIMIT))
        if self.fp8 and self.training and torch.is_grad_enabled():  # stage-3 training in fp8 on the exact codes
            P8, sP, P8t = self._p8()
            ra, cb = self.steps()
            m = self.scale.clamp(*MULT_LIMIT)
            b = None if self.bias is None else self.bias.to(x.dtype)
            return _StepGradFP8.apply(x, P8, sP, P8t, ra, cb, b, m)
        if self.fast and self.training and torch.is_grad_enabled():  # no weight-sized gradient (SEP_FAST_GRAD, default on)
            if self.cached is None:
                with torch.no_grad():
                    self.cached = self._wf().to(torch.bfloat16)
            b = None if self.bias is None else self.bias.to(x.dtype)
            return _StepGrad.apply(x, self.cached, b, self.scale.clamp(*MULT_LIMIT))
        return torch.nn.functional.linear(x, self.quantised_weight(), None if self.bias is None else self.bias.to(x.dtype))


def _latent_begin(V, a, b, scale, o: int):
    """SepLatent.begin_step's rounding as one function (compiled: eager begin+end_step is ~40 kernel launches per layer
    and step, E8 nearest twice, and left gemma3 host-bound). Returns the bf16 weight for the step. Same operation order
    as _wf()."""
    from quantkit_c72.e8 import nearest

    m = scale.clamp(*MULT_LIMIT)
    ra, cb = bf16_round(a * m[:o]), bf16_round(b * m[o:])
    P = nearest(V)
    return ((P * ra[:, None]) * cb[None, :]).to(torch.bfloat16)


def _latent_end(g, V, a, b, scale, o: int):
    """SepLatent.end_step's gradients (see _latent_begin). The points are rounded again from V inside the fused kernel
    (a cached copy would need float32: |P| reaches CODE_PMAX, past bf16's exact integers)."""
    from quantkit_c72.e8 import nearest

    P = nearest(V)
    g = g.float()
    m = scale.clamp(*MULT_LIMIT)
    ra, cb = bf16_round(a * m[:o]), bf16_round(b * m[o:])
    gs = g * ra[:, None] * cb[None, :]
    gw = gs * P
    return torch.cat([gw.sum(1) / m[:o], gw.sum(0) / m[o:]]), gs


# SEP_COMPILE_STEP=1 (CUDA): begin/end_step through the compiled pair above; 0 = the eager per-op path.
_step_fns = None
if os.environ.get("SEP_COMPILE_STEP", "1") == "1" and torch.cuda.is_available():
    _step_fns = (torch.compile(_latent_begin, dynamic=True), torch.compile(_latent_end, dynamic=True))


class SepLatent(torch.nn.Module):
    """A Linear whose E8 codes TRAIN (SEP_LATENT=1): a float32 latent V in code units, started on the rounding's codes
    (so the first forward is exactly the rounded model, error feedback included), the forward weight
    bf16(nearest_E8(V) x row x col) with the SepLinear step multipliers, the weight's gradient passed straight through
    to V (dL/dV = dL/dW x row x col). `p2` is the current codes (2P, int16), read at every publish.
    pull: decoupled L1 pull of V toward zero, in code units per step (rate control; 0 = none)."""

    trains_latent = True
    fp8 = False
    pull = float(os.environ.get("SEP_LAT_PULL", "0"))

    margin = float(os.environ.get("SEP_LAT_MARGIN", "0.3"))

    def __init__(self, lin: torch.nn.Linear, p2: torch.Tensor, a: torch.Tensor, b: torch.Tensor, w0: torch.Tensor | None = None):
        """w0: the original weight. The latent then starts off-centre, toward where the original weight lies (each
        coordinate at most `margin` code units from its code, and only in stripes whose nearest point stays the code):
        a latent on the cell centre needs half a cell of travel before any code can change (first GPU run, t26a8:
        0.00% of the codes moved in 500 steps at lr 1e-3)."""
        super().__init__()
        dev = lin.weight.device
        o, i = p2.shape
        self.out_features, self.in_features = o, i
        V = p2.to(dev).float() * 0.5
        if w0 is not None and self.margin > 0:
            from quantkit_c72.e8 import nearest

            for r0 in range(0, o, 4096):
                P = V[r0 : r0 + 4096]
                S = a.to(dev).float()[r0 : r0 + 4096, None].to(torch.bfloat16).float() * b.to(dev).float()[None, :].to(torch.bfloat16).float()
                d = (w0[r0 : r0 + 4096].to(dev).float() / S - P).clamp_(-self.margin, self.margin)
                bad = (nearest(P + d) != P).reshape(-1, 8, i).any(1, keepdim=True).expand(-1, 8, -1).reshape(P.shape)
                V[r0 : r0 + 4096] = P + torch.where(bad, torch.zeros_like(d), d)
                del S, d, bad
        self.weight = torch.nn.Parameter(V)
        self.register_buffer("a", a.to(dev).float())
        self.register_buffer("b", b.to(dev).float())
        self.scale = torch.nn.Parameter(torch.ones(o + i, device=dev))
        self.bias = lin.bias
        self.cached = None
        self._wq = None

    def steps(self):
        o = self.out_features
        m = self.scale.clamp(*MULT_LIMIT)
        return bf16_round_ste(self.a * m[:o]), bf16_round_ste(self.b * m[o:])

    @torch.no_grad()
    def points(self) -> torch.Tensor:
        from quantkit_c72.e8 import nearest

        V = self.weight
        return torch.cat([nearest(V[i : i + 4096]) for i in range(0, V.shape[0], 4096)], 0)

    @property
    def p2(self) -> torch.Tensor:
        return to_d16(2.0 * self.points(), "latent")

    @torch.no_grad()
    def _wf(self):
        ra, cb = self.steps()
        return (self.points() * ra[:, None]) * cb[None, :]  # the decoder's order

    @torch.no_grad()
    def begin_step(self):
        self.scale.data.clamp_(*MULT_LIMIT)
        if self.pull:
            w = self.weight.data
            w.sub_(w.clamp(-self.pull, self.pull))
        self._wq = None
        if _step_fns is not None and self.weight.is_cuda:
            self.cached = _step_fns[0](self.weight, self.a, self.b, self.scale, self.out_features).requires_grad_(True)
            return
        self.cached = self._wf().to(torch.bfloat16).requires_grad_(True)

    @torch.no_grad()
    def end_step(self):
        g, self.cached = (None if self.cached is None else self.cached.grad), None
        self._wq = None
        if g is None:
            return
        if _step_fns is not None and self.weight.is_cuda:
            self.scale.grad, self.weight.grad = _step_fns[1](g, self.weight, self.a, self.b, self.scale, self.out_features)
            return
        g = g.float()
        ra, cb = self.steps()
        o = self.out_features
        m = self.scale.clamp(*MULT_LIMIT)
        gs = g * ra[:, None] * cb[None, :]  # dL/dP (= dL/dV, straight through)
        gw = gs * self.points()  # g x W
        self.scale.grad = torch.cat([gw.sum(1) / m[:o], gw.sum(0) / m[o:]])
        self.weight.grad = gs

    @torch.no_grad()
    def rescale_rows(self, a_new: torch.Tensor) -> None:
        """Move this matrix to new row steps WITHOUT losing what R3 trained (sep_freeform landing, SEP_LAND): the
        latent is in code units, so the trained weight V x a stays where it is and V becomes V x a / a_new; the codes
        are re-rounded from it at the next forward. Coarser steps (a_new > a): fewer bytes, a higher r that the rest of
        the window trains back down."""
        a_new = a_new.to(self.a.device).float()
        self.weight.data.mul_((self.a / a_new)[:, None])
        self.a.copy_(a_new)
        self.cached = None
        self._wq = None

    def quantised_weight(self):
        # Between steps (evaluations) the rounding is kept in `cached` too (no grad; begin_step replaces it, end_step
        # clears it). Keeping it in a second attribute (_wq) made dynamo guard on "_wq is None" per layer: train and eval
        # states alternated and every latent R3 hit the recompile limit, after which the layers ran eager (gemma3: GPU
        # busy 43 %, 50k launches per step). Same values, one attribute.
        if self.cached is None:
            with torch.no_grad():
                self.cached = self._wf().to(torch.bfloat16)
        return self.cached

    def forward(self, x):
        return torch.nn.functional.linear(x, self.quantised_weight(), None if self.bias is None else self.bias.to(x.dtype))


class SepPV(SepLinear):
    """SepLinear whose E8 codes move in gated discrete steps (SEP_PV=1; PV-Tuning, arXiv 2405.14852, adapted to E8 stripes).
    The step multipliers train as in SepLinear (Adam). Between updates every step's weight gradient, in code units
    (dL/dP = dL/dW x row x col), is accumulated with its square. propose(): the per-coordinate signal-to-noise
    snr = mean / rms of those gradients (|snr| ~ 1/sqrt(n) for pure noise, ~1 for a consistent sign); the target
    P - kappa x snr is rounded to E8 per stripe (8 rows x 1 column); a stripe is a candidate when its first-order gain
    -<mean grad, dP> (minus lam x the growth of |P|^2, a rate proxy) is positive; the best `rho` share of all stripes move.
    The caller measures the model and calls revert() when the change did not help. SepLatent (Adam straight through on
    every coordinate) moved 5% of the codes on noise and made r worse (t26a8: 1.0738 -> 1.0892)."""

    fast = False
    fp8_mode = "0"

    margin = float(os.environ.get("SEP_PV_MARGIN", "0.5"))

    def __init__(self, lin, p2, a, b, w0=None):
        super().__init__(lin, p2, a, b)
        o, i = self.out_features, self.in_features
        dev = self.p2.device
        self.p2 = self.p2.clone()  # its codes move: never the caller's tensor (kept codes, the start)
        # the anchor V0: where the original weight lies in code units, at most `margin` from the code and only in stripes
        # whose nearest point stays the code (error feedback moved the others: they stay at their code). Proposals round
        # V0 - kappa x snr, so the codes that flip are the ones the original weight leaves near a cell boundary (a whole
        # cell's move from the centre costs more than any gradient here gains: CPU test, every proposal worse).
        V = self.p2.float() * 0.5
        if w0 is not None and self.margin > 0:
            from quantkit_c72.e8 import nearest

            ra, cb = self.steps()
            for r0 in range(0, o, 4096):
                P = V[r0 : r0 + 4096]
                S = ra[r0 : r0 + 4096, None] * cb[None, :]
                d = (w0[r0 : r0 + 4096].to(dev).float() / S - P).clamp_(-self.margin, self.margin)
                bad = (nearest(P + d) != P).reshape(-1, 8, i).any(1, keepdim=True).expand(-1, 8, -1).reshape(P.shape)
                V[r0 : r0 + 4096] = P + torch.where(bad, torch.zeros_like(d), d)
                del S, d, bad
        self.v0 = V
        self.gs = torch.zeros(o, i, device=self.p2.device)
        self.g2 = torch.zeros(o, i, device=self.p2.device)
        self.ng = 0
        self._undo = None

    @torch.no_grad()
    def end_step(self):
        g = None if self.cached is None else self.cached.grad
        if g is not None:
            ra, cb = self.steps()
            gp = g.float() * ra[:, None] * cb[None, :]
            self.gs.add_(gp)
            self.g2.addcmul_(gp, gp)
            self.ng += 1
        super().end_step()

    @torch.no_grad()
    def stripe_gains(self, kappa: float, lam: float):
        """(gain [o//8, i], new 2P [o, i]) of every stripe's proposed move; gain <= 0 where nothing would change."""
        from quantkit_c72.e8 import nearest

        o, i = self.out_features, self.in_features
        n = max(1, self.ng)
        P = self.p2.float() * 0.5
        gm = self.gs / n
        snr = gm / (self.g2 / n).sqrt().clamp_min(1e-30)
        new = torch.cat([nearest(self.v0[r : r + 4096] - kappa * snr[r : r + 4096]) for r in range(0, o, 4096)], 0)
        d = new - P
        # rank by -snr x dP (SEP_PV_RANK=snr, default): scale-free per coordinate. The plain first-order gain -grad x dP
        # (SEP_PV_RANK=grad) picks the largest gradients, i.e. the columns with the largest inputs, where the curvature is
        # largest too (TinyLlama smoke: 0.2% of the stripes moved by it -> gate r 0.95 -> 1.24, 12 of 15 rounds reverted).
        rank_g = snr if os.environ.get("SEP_PV_RANK", "snr") == "snr" else gm
        gain = -(rank_g * d).reshape(o // 8, 8, i).sum(1)
        if lam > 0:
            gain -= lam * (new * new - P * P).reshape(o // 8, 8, i).sum(1) * (gm.abs().reshape(o // 8, 8, i).mean(1))
        moved = (d != 0).reshape(o // 8, 8, i).any(1)
        gain = torch.where(moved, gain, torch.full_like(gain, -1.0))
        return gain, to_d16(2.0 * new, "pv")

    @torch.no_grad()
    def apply_mask(self, mask: torch.Tensor, new2: torch.Tensor):
        """Move the stripes in mask [o//8, i] to new2; keeps what to undo."""
        o, i = self.out_features, self.in_features
        m = mask[:, None, :].expand(-1, 8, -1).reshape(o, i)
        self._undo = (m, self.p2[m].clone())
        self.p2[m] = new2[m]
        return int(mask.sum())

    @torch.no_grad()
    def revert(self):
        if self._undo is not None:
            m, old = self._undo
            self.p2[m] = old
        self._undo = None

    @torch.no_grad()
    def reset_grads(self):
        self.gs.zero_()
        self.g2.zero_()
        self.ng = 0
        self._undo = None


@torch.no_grad()
def pv_propose(mods: dict, kappa: float, rho: float, lam: float = 0.0) -> int:
    """One gated discrete update over every SepPV: the global top `rho` share of stripes by gain (gain > 0) move.
    Returns the number of stripes moved (0: nothing proposed; nothing to revert)."""
    gains, news = {}, {}
    for n, q in mods.items():
        if q.ng:
            gains[n], news[n] = q.stripe_gains(kappa, lam)
    if not gains:
        return 0
    total = sum(g.numel() for g in gains.values())
    if os.environ.get("SEP_PV_SCOPE", "matrix") == "matrix":  # the top rho share of every matrix (spread, not concentrated)
        moved = 0
        for n, g in gains.items():
            kk = max(1, int(rho * g.numel()))
            thr = float(torch.topk(g.flatten(), kk).values[-1])
            moved += mods[n].apply_mask(g >= max(thr, 1e-30), news[n])
        del gains, news
        return moved
    k = max(1, int(rho * total))
    # the global threshold from a sample (an exact top-k over ~1.6e8 stripes needs a concatenation of all of them)
    samp = torch.cat([g.flatten()[torch.randint(0, g.numel(), (max(1, g.numel() * 200000 // total),), device=g.device)] for g in gains.values()])
    q_ = 1.0 - k / total
    thr = float(torch.quantile(samp.float(), min(max(q_, 0.0), 1.0))) if samp.numel() else 0.0
    thr = max(thr, 0.0)
    moved = 0
    for n, g in gains.items():
        moved += mods[n].apply_mask(g > thr, news[n])
    del gains, news
    return moved


@torch.no_grad()
def pv_reround(mods: dict, pl: "Plan", kappa: float, block: int = 64, sparse: float = 0.0, max_move: float = 0.0) -> float:
    """PV-Tuning's linearized step with the error-feedback rounding as the projection (SEP_PV_MODE=reround, default):
    every SepPV's target is its current weight pushed by -kappa x snr code units (snr = accumulated grad mean / rms), and
    fb_e8 rounds it again with its group's Gram factor, so a code that flips has its error compensated in the later
    columns (flipping single codes of an error-feedback rounding breaks the compensation the other columns hold for
    them: smoke, 12 of 15 rounds reverted). Rows are independent in the error feedback, so every matrix is its own
    problem with its own (trained) row and column steps. Keeps the undo. Returns the share of codes changed."""
    from quantkit_c72.sep_triton import fb_e8

    moved = tot = 0
    PV_STATS.update(dmax=0.0, worst=("", 0, 0.0))
    for n, q in mods.items():
        if not q.ng or n in ROW_KEEP or n in POST_ROT:
            continue
        g = pl.groups[pl.owner[n]]
        ra, cb = q.steps()
        k = max(1, q.ng)
        snr = (q.gs / k) / (q.g2 / k).sqrt().clamp_min(1e-30)
        if sparse > 0:  # only the top `sparse` share of |snr| in this matrix is pushed, by kappa x sign (a cell boundary
            # needs >= 0.5); the dense push (every weight by kappa x snr) is a sign-SGD step over the whole model:
            # t26a8, 0.9% of codes changed -> gate r 1.106 -> 6.09
            a_ = snr.abs().flatten()
            kk = max(1, int(sparse * a_.numel()))
            thr = torch.topk(a_, kk).values[-1]
            snr = torch.where(snr.abs() >= thr, torch.sign(snr), torch.zeros_like(snr))
            del a_
        T = (q.p2.float() * 0.5 - kappa * snr) * ra[:, None] * cb[None, :]
        new = to_d16(fb_e8(T[None], g.U.to(T.device).float()[None], ra[None], cb[None], block=block)[0], "pv")
        if max_move > 0:  # the feedback can blow a pushed residual up through the Gram factor (t26a8: 1-cell pushes moved
            # codes by up to 21 cells); stripes with any code moving more than max_move cells keep their old codes
            big = ((new.float() - q.p2.float()).abs() > 2 * max_move).reshape(-1, 8, new.shape[1]).any(1, keepdim=True)
            new = torch.where(big.expand(-1, 8, -1).reshape(new.shape), q.p2, new)
        m = new != q.p2
        if bool(m.any()):
            dmax = float((new.float() - q.p2.float()).abs().max()) * 0.5
            nm = int(m.sum())
            if nm > PV_STATS["worst"][1]:
                PV_STATS["worst"] = (n, nm, dmax)
            PV_STATS["dmax"] = max(PV_STATS["dmax"], dmax)
        q._undo = (m, q.p2[m].clone())
        q.p2[m] = new[m]
        moved += int(m.sum())
        tot += m.numel()
        del T, new, snr
    return moved / max(1, tot)


PV_STATS = dict(dmax=0.0, worst=("", 0, 0.0))  # the last pv_reround: largest code move (code units), most-changed matrix


def wrap_pv(model, kept: dict, pl: Plan, alpha: float, teacher_params: dict | None = None) -> dict:
    """wrap_steps with gated discrete code moves (SepPV)."""
    mods = dict(model.named_modules())
    out = {}
    for n, own in pl.owner.items():
        if own is None or n == HEAD or own == HEAD_GROUP:
            continue
        path = n[: -len(".weight")]
        parent, leaf = path.rsplit(".", 1)
        w0 = None if teacher_params is None or n in POST_ROT else teacher_params.get(n)
        q = SepPV(mods[path], kept[n], row_steps(pl, n, alpha), pl.b[n], w0)
        setattr(mods[parent], leaf, q)
        out[n] = q
    return out


def wrap_latent(model, kept: dict, pl: Plan, alpha: float, teacher_params: dict | None = None) -> dict:
    """wrap_steps with trainable codes (SepLatent)."""
    mods = dict(model.named_modules())
    out = {}
    for n, own in pl.owner.items():
        if own is None or n == HEAD or own == HEAD_GROUP:
            continue
        path = n[: -len(".weight")]
        parent, leaf = path.rsplit(".", 1)
        w0 = None if teacher_params is None or n in POST_ROT else teacher_params.get(n)
        q = SepLatent(mods[path], kept[n], row_steps(pl, n, alpha), pl.b[n], w0)
        setattr(mods[parent], leaf, q)
        out[n] = q
    return out


@torch.no_grad()
def reround_latent(ql: dict, pl: Plan, alpha: float, block: int = int(os.environ.get("SEP_ROUND_BLOCK", "64"))) -> tuple:
    """Move every latent matrix (SepLatent) to the row steps at `alpha`, re-rounding its CURRENT served weight with the
    group's error feedback (fb_e8 on the Gram factor U), as round_all does for the teacher's weights at the start.

    A plain rescale of the latent (rescale_rows) re-rounds each coordinate alone: the trained codes are error-feedback
    codes (each column offsets the rounding error of the ones before), not a rounding of the weight, so re-rounding them
    one by one loses that and the model gets WORSE even on a finer grid (land1_r1130 12-04: x0.80 finer, r 1.118 -> 2.353
    and 1.105 -> 1.275). The trained step multipliers stay: the target is W / column multiplier, the row steps carry the
    row multiplier. Groups with a member outside `ql` or with row masks / rotations fall back to rescale_rows.
    Returns (groups re-rounded, matrices rescaled plainly)."""
    from quantkit_c72.sep_triton import fb_e8

    done, plain, seen = 0, 0, set()
    for own, g in pl.groups.items():
        names = [n for n in g.names if n in ql]
        if not names:
            continue
        seen.update(names)
        if len(names) != len(g.names) or any(n in ROW_KEEP or n in PLAIN_FILL or n in POST_ROT for n in names):
            for n in names:
                ql[n].rescale_rows(row_steps(pl, n, alpha))
                plain += 1
            continue
        dev = ql[names[0]].weight.device
        Ws, As = [], []
        for n in names:
            q = ql[n]
            o = q.out_features
            m = q.scale.detach().clamp(*MULT_LIMIT)
            ra, cb = q.steps()
            W = (q.points() * ra[:, None]) * cb[None, :]  # served now (the decoder's order)
            Ws.append(W / (pl.b[n].to(dev).float() * m[o:])[None, :] * pl.b[n].to(dev).float()[None, :])
            As.append((row_steps(pl, n, alpha).to(dev) * m[:o]).to(torch.bfloat16).float())
        Wt = torch.cat(Ws, 0)[None]
        A = torch.cat(As, 0)[None]
        B = pl.b[names[0]].to(dev).float()[None]
        U = g.U.to(dev).float()[None]
        P2 = fb_e8(Wt, U, A, B, block=block)[0]
        r0 = 0
        for n in names:
            q = ql[n]
            rows = q.out_features
            q.a.copy_(row_steps(pl, n, alpha).to(dev))
            q.weight.data.copy_(P2[r0 : r0 + rows].float() * 0.5)
            q.cached = None
            q._wq = None
            r0 += rows
        done += 1
        del Wt, A, B, U, P2, Ws, As
    for n, q in ql.items():
        if n not in seen:
            q.rescale_rows(row_steps(pl, n, alpha))
            plain += 1
    return done, plain


def wrap_steps(model, kept: dict, pl: Plan, alpha: float) -> dict:
    """Swap every grouped Linear for a SepLinear on its codes (kept from round_all) and rounding steps."""
    mods = dict(model.named_modules())
    out = {}
    for n, own in pl.owner.items():
        if own is None or n == HEAD or own == HEAD_GROUP:  # the head (untied, or the tied table with error feedback)
            # keeps its rounding steps (as the embedding): not step-trained
            continue
        path = n[: -len(".weight")]
        parent, leaf = path.rsplit(".", 1)
        q = SepLinear(mods[path], kept[n], row_steps(pl, n, alpha), pl.b[n])
        setattr(mods[parent], leaf, q)
        out[n] = q
    return out


def phase(name: str):
    """Context: a timeline phase tag for a stage."""

    class _P:
        def __enter__(self):
            self.prev = timeline.set_phase(name)

        def __exit__(self, *a):
            timeline.set_phase(self.prev)

    return _P()


# ---- selection (the targets of the flow: an expected-effective-size score under measurement noise) -----------------
# score = ln(bytes) + c E[max(0, r + e - knee)^2], e ~ N(0, s), s = hypot(sigma, MODEL_NOISE); points whose r + Z_CAP s
# passes the cap are out. The knee and cap apply to calibration r as they are (no extra margin).
MODEL_NOISE = 0.002
Z_CAP = 3.09
GAIN = 0.002  # the step-trained point aims this far above the search's aim
# p53 (12-12, 12-21 rule = G.O.D PR #1514): each freeform task draws its budget b in {0,.01,...,.05} nats (cap 2b, 0.01 at b=0,
# curvature 4/(cap-b)^2). Every absolute r constant here was tuned on the 0.04/0.08 rule; RSCALE = cap_nats / 0.08 rescales
# them (the cal->official gap is ~proportional to r - 1, cal_vs_official_1210). RSCALE 1.0 (b=0.04, and every ratio task) is
# bit-identical to p52. set_rule_scale() is called once per task by sep_freeform before any aim/score.
RSCALE = 1.0
SIGMA_NAN = 0.02  # sigma assumed for a point whose measured sigma is not finite
SIGMA_CURVE_FALLBACK = 0.005
R2_AIM_TOL = 0.003
SLOPE_FALLBACK = 5.0
AIM_FLOOR_FRAC = 0.1  # p53: the aim never goes under 1 + this x (cap - 1): r < 1 is out of reach (b=0 aimed 0.991)
# p58 (12-14, 12-21 rule): at b = 0 the knee is r 1.0 and that floor (1 + 0.1 (cap - 1) = 1.0008-1.0020) sat ABOVE the
# knee; every b = 0 sep run aimed at the floor (qmathz 5 runs: official 1.0011-1.0018, true S x1.08-1.24, 14 % behind
# the 12-07 code that landed 1.00004). The floor is now at most knee - SEP_B0_FLOOR_UNDER; with b > 0 the knee is far
# above the old floor, so nothing changes there.
B0_FLOOR_UNDER = float(os.environ.get("SEP_B0_FLOOR_UNDER", "0.003"))  # p58c: room for B0_GAP under the knee
# p58c (12-14): at b = 0 the official r lands ABOVE the published calibration r on 13/13 of our runs (mean +0.0015, sd 0.0009,
# range 0 .. +0.0036; b = 0.01-0.05 gaps are mixed in sign). AIM_BIAS scaled by the rule scale (0.003 x 0.125) or zeroed
# for small models left ~0 for it, so every b = 0 run landed over the knee. sep_freeform sets AIM_BIAS >= B0_GAP when the
# rule scale is <= B0_SCALE (b = 0 only).
B0_GAP = float(os.environ.get("SEP_B0_GAP", "0"))
B0_SCALE = 0.13
COARSE_MAX = 1.1  # and trains at most this much coarser than the best searched alpha
SLOPE_RANGE = (1.0, 20.0)  # -d ln(bytes) / d r
EXP_RANGE = (1.0, 6.0)  # p of ln(r - 1) = u + p ln(alpha)


def _phi(a):
    return math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)


def _Phi(a):
    return 0.5 * math.erfc(-a / math.sqrt(2.0))


def sq_excess(x: float, s: float) -> float:
    """E[max(0, x + e)^2], e ~ N(0, s)."""
    if s <= 0:
        return max(0.0, x) ** 2
    a = x / s
    return s * s * max(0.0, (a * a + 1.0) * _Phi(a) + a * _phi(a))


@dataclass
class Target:
    knee: float
    cap: float
    curv: float


# SEP_SIGMA_SCALE (p48 12-08): the logged calibration sigma overstates the measured spread of official - calibration r
# ~1.6x on the p45/p46 rehearsals (pE 0.0091 vs sd 0.0042, r1130 0.0050 vs 0.0036, t26a8 0.0029 vs 0.0016, g3ft 0.0062
# vs 0.0035; pF 0.0057 vs 0.0058), which pushes the aim far under the knee. Default 1.0 = p47 behaviour until A/B'd.
SIGMA_SCALE = float(os.environ.get("SEP_SIGMA_SCALE", "1.0"))
CAP_SIGMA_SCALE = float(os.environ.get("SEP_CAP_SIGMA_SCALE", "1.2"))


def noise(sigma: float) -> float:
    return math.hypot(SIGMA_SCALE * sigma if math.isfinite(sigma) else SIGMA_NAN, MODEL_NOISE)


def score(nbytes: float, r: float, sigma: float, t: Target) -> float:
    s = noise(sigma)
    # c73 (12-20): the cap check uses at most CAP_SIGMA_SCALE x sigma (3.09 x 1.2 = 3.7 sigma, the largest official - calibration
    # gap in ~200 scored runs). At x1.5 it refused good R3 files on noisy calibration sets (r1bn2: 498.7 MB shipped, R3 was ~368).
    s_cap = math.hypot(min(SIGMA_SCALE, CAP_SIGMA_SCALE) * sigma if math.isfinite(sigma) else SIGMA_NAN, MODEL_NOISE)
    if not (math.isfinite(r) and r + Z_CAP * s_cap <= t.cap and nbytes > 0):
        return math.inf
    return math.log(nbytes) + t.curv * sq_excess(r - t.knee, s)


# ---- automatic stage-3 alpha (11-28): the untrained r curve from the search, the task's recovery from a probe -
# trained r after t seconds at alpha: 1 + (r0(alpha) - 1) (1 - share(t)); share(t) = share(t_p) (t / t_p)^R3_GAIN_EXP from
# a probe of t_p seconds. Fitted on the 11-28 runs (results-20261128/R3_TABLE.md): the 40-min gain was 1.6-2.9 x the
# 10-min gain (exponent ~0.5), the 40-min share 0.16-0.19 (t26a8) and 0.36-0.42 (t9ba1): a property of the task.
R3_GAIN_EXP = 0.5
R3_PRIOR_SHARE = 0.20  # the first guess's 40-min share (the low side: a guess too fine wastes less than one too coarse)
R3_PRIOR_T = 2400.0
R3_PRED_ERR = 0.003  # prediction error of the trained r (eval noise between processes ~0.003 on the same file)


_RULE_BASE: dict = {}


def set_rule_scale(k: float) -> float:
    """p53: scale the r-unit constants by k (and the -d ln bytes / d r slope bounds by 1/k), always from the values held
    at k = 1 (captured on the first call that leaves k = 1), so repeated or reverted calls are exact."""
    global RSCALE, MODEL_NOISE, GAIN, SIGMA_NAN, SIGMA_CURVE_FALLBACK, R2_AIM_TOL, SLOPE_FALLBACK, SLOPE_RANGE, R3_PRED_ERR, AIM_BIAS
    k = float(k)
    if not (math.isfinite(k) and k > 0):
        k = 1.0
    if k == RSCALE:
        return RSCALE
    if RSCALE == 1.0:
        _RULE_BASE.update(MODEL_NOISE=MODEL_NOISE, GAIN=GAIN, SIGMA_NAN=SIGMA_NAN, SIGMA_CURVE_FALLBACK=SIGMA_CURVE_FALLBACK,
                          R2_AIM_TOL=R2_AIM_TOL, R3_PRED_ERR=R3_PRED_ERR, AIM_BIAS=AIM_BIAS, SLOPE_FALLBACK=SLOPE_FALLBACK,
                          SLOPE_RANGE=SLOPE_RANGE)
    b = _RULE_BASE
    MODEL_NOISE, GAIN, SIGMA_NAN = b["MODEL_NOISE"] * k, b["GAIN"] * k, b["SIGMA_NAN"] * k
    SIGMA_CURVE_FALLBACK, R2_AIM_TOL, R3_PRED_ERR = b["SIGMA_CURVE_FALLBACK"] * k, b["R2_AIM_TOL"] * k, b["R3_PRED_ERR"] * k
    AIM_BIAS = b["AIM_BIAS"] * k
    SLOPE_FALLBACK = b["SLOPE_FALLBACK"] / k
    SLOPE_RANGE = (b["SLOPE_RANGE"][0] / k, b["SLOPE_RANGE"][1] / k)
    RSCALE = k
    return RSCALE
    MODEL_NOISE *= f
    GAIN *= f
    SIGMA_NAN *= f
    SIGMA_CURVE_FALLBACK *= f
    R2_AIM_TOL *= f
    R3_PRED_ERR *= f
    AIM_BIAS *= f
    SLOPE_FALLBACK /= f
    SLOPE_RANGE = (SLOPE_RANGE[0] / f, SLOPE_RANGE[1] / f)
    RSCALE = k
    return RSCALE
R3_SHARE_MAX = 0.8


def fit_loglog(xs, ys, slope_range, default_slope):
    """Least squares y = u + p x (x = ln alpha), the slope clamped to slope_range; one point: the default slope."""
    n = len(xs)
    if n == 0:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    p = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if n >= 3 and sxx > 1e-6 else default_slope
    p = min(max(p, slope_range[0]), slope_range[1])
    return my - p * mx, p


R3_R_FLOOR = 1e-5  # p57: r - 1 floor for the stage-3 curves when no search point is above r 1.0


def r3_curves(pts, around: float, span: float = 2.0):
    """From the search points (untrained r, sigma, bytes at each alpha) within [around / span, around x span]: r0(alpha),
    bytes(alpha) and sigma(alpha) as power laws in alpha (r - 1, bytes and sigma), for the stage-3 choice."""
    sel = [p for p in pts if p.get("stage") in (None, "R2", "R5") and around / span <= p["alpha"] <= around * span
           and p["r"] > 1.0 and math.isfinite(p["r"]) and p["bytes"] > 0]
    if len(sel) < 2:
        sel = [p for p in pts if p["r"] > 1.0 and math.isfinite(p["r"]) and p["bytes"] > 0]
    if not sel:  # p57: every search point at or under r 1.0 (b = 0: knee 1.0) -> floor r - 1 instead of fitting nothing
        sel = [dict(p, r=1.0 + max(p["r"] - 1.0, R3_R_FLOOR)) for p in pts if math.isfinite(p["r"]) and p["bytes"] > 0]
    xs = [math.log(p["alpha"]) for p in sel]
    fr = fit_loglog(xs, [math.log(p["r"] - 1.0) for p in sel], EXP_RANGE, 1.8)
    fb = fit_loglog(xs, [math.log(p["bytes"]) for p in sel], (-1.0, -0.05), -0.31)
    fs = fit_loglog(xs, [math.log(max(p["sigma"], 1e-4)) for p in sel if math.isfinite(p["sigma"])], (0.0, 3.0), 0.8)
    r0 = lambda a: 1.0 + math.exp(fr[0] + fr[1] * math.log(a))
    nb = lambda a: math.exp(fb[0] + fb[1] * math.log(a))
    sg = (lambda a: math.exp(fs[0] + fs[1] * math.log(a))) if fs else (lambda a: SIGMA_CURVE_FALLBACK)
    return r0, nb, sg, dict(r_exp=fr[1], bytes_exp=fb[1], n=len(sel))


def r3_share(share_p: float, t_p: float, t: float, exp: float | None = None) -> float:
    """The share of r0 - 1 a stage 3 of t seconds recovers, from share_p measured at t_p (power law in time, exponent
    `exp`, default R3_GAIN_EXP)."""
    if t <= 0 or t_p <= 0:
        return 0.0
    return min(R3_SHARE_MAX, max(0.0, share_p * (t / t_p) ** (R3_GAIN_EXP if exp is None else exp)))


R3_EXP_RANGE = (0.3, 1.2)  # a fitted time exponent of the recovery (t26a8: slow first, then faster)


def r3_share_fit(points: list) -> tuple:
    """(share, t, exponent) from probe points [(t, share)]: the last point and the exponent of the last two (clamped to
    R3_EXP_RANGE; one point: R3_GAIN_EXP)."""
    t2, s2 = points[-1]
    e = R3_GAIN_EXP
    if len(points) >= 2:
        t1, s1 = points[-2]
        if s1 > 0 and s2 > 0 and t2 > t1:
            e = min(R3_EXP_RANGE[1], max(R3_EXP_RANGE[0], math.log(s2 / s1) / math.log(t2 / t1)))
    return s2, t2, e


def r3_choose(r0, nbytes, sigma, share: float, t: Target, lo: float, hi: float, n: int = 80, sigma_mult: float = 1.0,
              bytes_corr: float = 1.0, pred_err: float = R3_PRED_ERR):
    """The alpha in [lo, hi] (log grid) with the best predicted score: bytes(alpha) x bytes_corr at the predicted
    trained r 1 + (r0 - 1)(1 - share), noise hypot(sigma(alpha) x sigma_mult, R3_PRED_ERR). Returns (alpha, r, bytes,
    score) of the best, or None when nothing passes."""
    best = None
    for k in range(n):
        a = lo * (hi / lo) ** (k / (n - 1))
        r = 1.0 + (r0(a) - 1.0) * (1.0 - share)
        b = nbytes(a) * bytes_corr
        sc = score(b, r, math.hypot(sigma(a) * sigma_mult, pred_err), t)
        if math.isfinite(sc) and (best is None or sc < best[3]):
            best = (a, r, b, sc)
    return best


# ---- stage-3 ladder (11-29): one start multiple for every task, a restart at a coarser alpha only for a fast task -----------
# Measured: a re-round of the teacher at the TRAINED steps (R5t, t9ba1: same grid -> r 1.0490 vs the untrained 1.0412) and a
# snap of the trained weights (SEP_SNAP: 0.55 % of codes move at +4 %, r +0.028, bytes -0.06 %) both lose the training, so a
# change of alpha is a fresh start (multipliers 1). It pays only when the task recovers fast (t9ba1 H100: share 0.39 at
# 309 s, 0.42 at 638 s, then flat) and the current alpha's state is already published (its bytes are fixed, more r gain
# below the knee buys ~nothing). A slow task (t26a8 H100: share 0.03 at 321 s, 0.20 at 3100 s) never passes.
LADDER_EXP = 0.1  # time exponent of the share for the restarted run (t9ba1: 0.08 across windows, 0.1 within the H100 run)
LADDER_SAFETY = 0.85  # the restarted (coarser) run recovers this fraction of the measured share (L40 t9ba1: 0.72-0.86)


def ladder_choose(r_start: float, r_now: float, se: float, el: float, t_left: float, cands: list, banked: bool, pub_score: float,
                  bytes_now: float, sigma_now: float, cur_alpha: float, t: Target, corr: float = 1.0, safety: float = LADDER_SAFETY,
                  exp: float = LADDER_EXP, min_gain: float = 0.01, min_left: float = 900.0, pred_err: float = R3_PRED_ERR):
    """Restart stage 3 at a coarser alpha? r_start / r_now: the untrained and the current calibration r at cur_alpha after
    el seconds of training (se: paired SE of the drop); t_left: training seconds a restart would get; cands: untrained
    points dict(alpha, r, sigma, bytes) measured before stage 3; banked: the current alpha's state is the published one.
    Restarted run: r = 1 + (r0 - 1)(1 - share'), share' = safety x share x (t_left / el)^exp. Continuing: the current
    run's share x ((el + t_left) / el)^exp (no safety: favours staying). Returns (alpha, predicted r, score, why) of the
    best candidate when it beats both continuing and the published file by min_gain (log bytes), else (None, ..., why)."""
    if not banked:
        return None, None, None, "the current alpha's state is not the published one"
    if t_left < min_left:
        return None, None, None, f"{t_left:.0f} s left < {min_left:.0f}"
    drop = r_start - r_now
    if r_start <= 1.0 or drop <= 0 or drop < 2.0 * se:
        return None, None, None, f"drop {drop:.4f} < 2 x paired SE {se:.4f}"
    share = drop / (r_start - 1.0)
    el = max(el, 1.0)
    s_new = min(R3_SHARE_MAX, safety * share * max(1.0, t_left / el) ** exp)
    s_keep = min(R3_SHARE_MAX, share * ((el + t_left) / el) ** exp)
    r_keep = 1.0 + (r_start - 1.0) * (1.0 - s_keep)
    sc_keep = score(bytes_now * corr, r_keep, math.hypot(sigma_now, pred_err), t)
    best = None
    for c in cands:
        if c["alpha"] <= cur_alpha * 1.01 or not (c["r"] > 1.0 and math.isfinite(c["r"])):
            continue
        r_p = 1.0 + (c["r"] - 1.0) * (1.0 - s_new)
        sc = score(c["bytes"] * corr, r_p, math.hypot(c["sigma"], pred_err), t)
        if math.isfinite(sc) and (best is None or sc < best[2]):
            best = (c["alpha"], r_p, sc)
    why = (f"share {share:.3f} (restart {s_new:.3f}); keep: r {r_keep:.4f}, S {math.exp(sc_keep) / 1e6 if math.isfinite(sc_keep) else float('inf'):.1f} MB"
           + (f"; best {best[0] / cur_alpha:.3f} x the current: r {best[1]:.4f}, S {math.exp(best[2]) / 1e6:.1f} MB" if best else "; no candidate passes"))
    if best and best[2] < min(sc_keep, pub_score) - min_gain:
        return best[0], best[1], best[2], why
    return None, None, None, why


def rescue_choose(r_start: float, r_now: float, el: float, t_left: float, fine: list, pub_score: float, bytes_now: float,
                  sigma_now: float, cur_alpha: float, t: Target, corr: float = 1.0, safety: float = LADDER_SAFETY,
                  exp: float = LADDER_EXP, min_gain: float = 0.01, min_left: float = 900.0, pred_err: float = R3_PRED_ERR):
    """Restart stage 3 at a FINER alpha when the current run cannot beat the published file (real inputs memorise their
    train rows, so R3 recovers little: p3_pF 12-03 1.0553 -> 1.0493 in 2019 s, 33 min that published nothing). The
    current state is never banked here, so a restart loses nothing published. Same share model as ladder_choose, the
    measured share taken as is (a drop inside the noise counts as its point value, floored at 0). fine: untrained points
    dict(alpha, r, sigma, bytes) below the current alpha. Returns (alpha, predicted r, score, why)."""
    if t_left < min_left:
        return None, None, None, f"rescue: {t_left:.0f} s left < {min_left:.0f}"
    if r_start <= 1.0:
        return None, None, None, "rescue: start r <= 1"
    share = max(0.0, r_start - r_now) / (r_start - 1.0)
    el = max(el, 1.0)
    s_keep = min(R3_SHARE_MAX, share * ((el + t_left) / el) ** exp)
    r_keep = 1.0 + (r_start - 1.0) * (1.0 - s_keep)
    sc_keep = score(bytes_now * corr, r_keep, math.hypot(sigma_now, pred_err), t)
    if sc_keep < pub_score:
        return None, None, None, f"rescue: keep (r {r_keep:.4f}) beats the published file"
    s_new = min(R3_SHARE_MAX, safety * share * max(1.0, t_left / el) ** exp)
    best = None
    for c in fine:
        if c["alpha"] >= cur_alpha * 0.99 or not math.isfinite(c["r"]):
            continue
        r_p = 1.0 + (c["r"] - 1.0) * (1.0 - s_new) if c["r"] > 1.0 else c["r"]
        sc = score(c["bytes"] * corr, r_p, math.hypot(c["sigma"], pred_err), t)
        if math.isfinite(sc) and (best is None or sc < best[2]):
            best = (c["alpha"], r_p, sc)
    why = (f"rescue: share {share:.3f} (restart {s_new:.3f}); keep r {r_keep:.4f} does not beat the published file"
           + (f"; best finer {best[0] / cur_alpha:.3f} x the current: r {best[1]:.4f}, S {math.exp(best[2]) / 1e6:.1f} MB" if best else "; no finer candidate"))
    if best and best[2] < pub_score - min_gain:
        return best[0], best[1], best[2], why
    return None, None, None, why


# Selection bias: every calibration argmin (R2 best-of-n, start tries, levers, publish picks) lands the validator's test r
# ~0.003-0.004 above the calibration r (t26a8 1.0392 -> 1.0430; cand7 boss smoothed 1.0426 -> 1.0422 at S +1.2 %).
AIM_BIAS = float(os.environ.get("SEP_AIM_BIAS", "0.003"))


def aim(t: Target, sigma: float, kappa: float) -> float:
    """Where r should land: the offset x from the knee where d/dx [-kappa x + c E[max(0, x + e)^2]] = 0 (bisection on
    the standardised offset), at most cap - Z_CAP s."""
    s = noise(sigma)
    if not (t.curv > 0 and s > 0 and kappa > 0):
        return t.knee
    goal = kappa / (2.0 * t.curv * s)
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _phi(mid) + mid * _Phi(mid) < goal:
            lo = mid
        else:
            hi = mid
    a = min(t.knee + 0.5 * (lo + hi) * s, t.cap - Z_CAP * s) - AIM_BIAS
    return max(a, aim_floor(t))


# c74 (12-20): the stage-3 target was set from the sigma of ONE search point (the one nearest the knee), run-to-run cv 0.14-0.39;
# r1bn2 aimed anywhere in 1.004-1.017 and one run landed at official r 1.0332 (knee 1.0215, S 1009 MB). Pooling every search
# point, scaled to the knee by (r - 1)^0.8, has cv 0.03-0.16, and the sigma measured during stage 3 is 1.1-1.3 x it on 20 beds.
POOL_EXP, POOL_R3 = 0.8, 1.5  # c76: 1.2 (measured) x 1.25 head-room; c75 landed 0.002-0.003 over the knee on r1bn2


def pooled_sigma(pts, knee: float):
    k = knee - 1.0
    v = [math.log(p["sigma"]) + POOL_EXP * math.log(k / (p["r"] - 1.0)) for p in pts
         if math.isfinite(p["r"]) and math.isfinite(p["sigma"]) and p["sigma"] > 0 and 0.2 * k < p["r"] - 1.0 < 5.0 * k] if k > 0 else []
    return math.exp(sum(v) / len(v)) if len(v) >= 3 else None


SLOPE_P = 2.0  # r - 1 ~ alpha^p: p 1.8-2.5 in every logged fit; the fit itself is too noisy on ~10 close points


def pooled_slope(pts, knee: float) -> float:
    """c75: -d ln(bytes) / d r at the knee = q / p / (knee - 1) with bytes ~ alpha^-q fitted (bytes carry no noise) and p fixed."""
    k = knee - 1.0
    v = [(math.log(p["alpha"]), math.log(p["bytes"])) for p in pts if p["alpha"] > 0 and p["bytes"] > 0]
    n = len(v)
    mx, mb = (sum(u[i] for u in v) / max(n, 1) for i in range(2))
    sxx = sum((u[0] - mx) ** 2 for u in v)
    q = -sum((u[0] - mx) * (u[1] - mb) for u in v) / sxx if n >= 3 and sxx > 1e-4 else 0.0
    if not (k > 0 and q > 0):
        return byte_slope(pts, knee)
    return min(SLOPE_RANGE[1], max(SLOPE_RANGE[0], q / SLOPE_P / k))


def stage3_aim(pts, t: Target, old: float, seen=None):
    """(target r of stage 3, sigma used or None = the search's own aim kept). pts: the last search (one set of steps, for the
    byte slope); seen: every point measured so far (sigma against r does not depend on the steps)."""
    s = pooled_sigma(seen or pts, t.knee)
    if s is None:
        return old, None
    return aim(t, POOL_R3 * s, pooled_slope(pts, t.knee)), POOL_R3 * s


def aim_floor(t: Target) -> float:
    """The lowest aim: 1 + AIM_FLOOR_FRAC (cap - 1), but never above knee - B0_FLOOR_UNDER (p58)."""
    old = 1.0 + AIM_FLOOR_FRAC * (t.cap - 1.0)
    return min(old, t.knee - B0_FLOOR_UNDER) if t.knee <= old else old  # only where the old floor is at/above the knee (b = 0)


def byte_slope(pts, knee: float, fallback: float | None = None) -> float:
    """kappa = -d ln(bytes) / d r between the two points nearest the knee (one each side when possible)."""
    fallback = SLOPE_FALLBACK if fallback is None else fallback
    pairs = [(p["r"], math.log(p["bytes"])) for p in pts if math.isfinite(p["r"]) and p["bytes"] > 0]
    below, above = [q for q in pairs if q[0] <= knee], [q for q in pairs if q[0] > knee]
    if below and above:
        a, b = max(below), min(above)
    elif len(pairs) >= 2:
        a, b = sorted(pairs, key=lambda q: abs(q[0] - knee))[:2]
    else:
        return fallback
    if abs(b[0] - a[0]) < 1e-12:
        return fallback
    k = -(b[1] - a[1]) / (b[0] - a[0])
    return min(SLOPE_RANGE[1], max(SLOPE_RANGE[0], k)) if math.isfinite(k) else fallback


def _lx(r: float) -> float:
    return math.log(max(r - 1.0, 1e-4))


def trend_p(pts, target_r: float, fallback: float = 2.0) -> float:
    """p of ln(r - 1) = u + p ln(alpha) between the two points nearest target_r (one each side when possible)."""
    if len(pts) < 2:
        return fallback
    below, above = [p for p in pts if p["r"] <= target_r], [p for p in pts if p["r"] > target_r]
    if below and above:
        a, b = max(below, key=lambda p: p["r"]), min(above, key=lambda p: p["r"])
    else:
        a, b = sorted(pts, key=lambda p: abs(p["r"] - target_r))[:2]
    d = math.log(b["alpha"]) - math.log(a["alpha"])
    if abs(d) < 1e-12:
        return fallback
    p = (_lx(b["r"]) - _lx(a["r"])) / d
    return min(EXP_RANGE[1], max(EXP_RANGE[0], p)) if math.isfinite(p) else fallback


TREND_NEIGHBOURS, TREND_WINDOW, TREND_MIN = 6, 0.15, 4


def local_trend(pts, alpha: float, cap: float):
    """(r, standard error) at alpha on the least-squares line ln(r - 1) = u + p ln(alpha) through the at most
    TREND_NEIGHBOURS points nearest alpha (log scale, within a factor 1 + TREND_WINDOW, r finite and at most the cap);
    None with fewer than TREND_MIN such points or no spread in alpha."""
    x0, reach = math.log(alpha), math.log1p(TREND_WINDOW)
    near = sorted((abs(math.log(p["alpha"]) - x0), math.log(p["alpha"]), _lx(p["r"])) for p in pts
                  if math.isfinite(p["r"]) and p["r"] <= cap and abs(math.log(p["alpha"]) - x0) <= reach)[:TREND_NEIGHBOURS]
    n = len(near)
    if n < TREND_MIN:
        return None
    xs, ys = [x for _, x, _ in near], [y for _, _, y in near]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return None
    slope = min(EXP_RANGE[1], max(EXP_RANGE[0], sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx))
    res = sum((y - my - slope * (x - mx)) ** 2 for x, y in zip(xs, ys)) / (n - 2)
    ex = math.exp(my + slope * (x0 - mx))
    return 1.0 + ex, ex * math.sqrt(res * (1.0 / n + (x0 - mx) ** 2 / sxx))


def rescore(pts, t: Target) -> None:
    """Score every point at its local trend (r_trend, sigma combined with the trend's error) where it has one; a
    point's own reading stays in its line. Rounding noise of one alpha is a property of the calibration rows, so the
    measured minimum among many roundings would choose luck."""
    for p in pts:
        if p.get("stage") == "R3":
            continue
        tr = local_trend([q for q in pts if q.get("stage") != "R3"], p["alpha"], t.cap)
        if tr is None:
            p["r_trend"], p["trend_se"] = float("nan"), float("nan")
            p["score"] = score(p["bytes"], p["r"], p["sigma"], t)
        else:
            p["r_trend"], p["trend_se"] = tr
            p["score"] = score(p["bytes"], tr[0], math.hypot(p["sigma"], tr[1]), t)


def coarse_alpha(pts, best: dict, target_r: float) -> float:
    """The alpha the steps are trained at: where the local trend through the best point puts r at target_r + GAIN,
    between the best alpha and COARSE_MAX times it."""
    p = trend_p(pts, target_r)
    a = best["alpha"] * math.exp((_lx(target_r + GAIN) - _lx(best["r"])) / p)
    return min(max(a, best["alpha"]), COARSE_MAX * best["alpha"]) if math.isfinite(a) else best["alpha"]


def search_flow(measure, alpha0: float, t: Target, deadline: float, log=print, max_evals: int = 10, step: float = 4.0,
                pts=None, label: str = "R2", draw: float = 0.03, bounds=None):
    """measure(alpha) -> dict(alpha, r, sigma, bytes). From alpha0: a bracketing step (x step until the aim is
    crossed), then a secant on ln(r - 1) against ln(alpha) towards the current aim (kappa from the points), then nearby
    draws (+-draw) around the best-scoring point until max_evals or the deadline (the deadline keeps room for one more
    evaluation). Appends to and returns pts."""
    pts = [] if pts is None else pts
    import random

    t_eval, x, n0 = 0.0, math.log(alpha0), len(pts)
    flip, rng = 0, random.Random(n0 + 1)
    while len(pts) - n0 < max_evals:
        if len(pts) > n0 and time.time() + 1.2 * t_eval > deadline:
            break
        if bounds is not None:  # R5: stay around the best point (alpha within bounds)
            x = min(math.log(bounds[1]), max(math.log(bounds[0]), x))
        if any(abs(x - math.log(p["alpha"])) < 1e-4 for p in pts):  # never measure the same alpha twice
            x += draw * (1 if flip % 2 == 0 else -1) * (1 + flip // 2)
            flip += 1
            continue
        t0 = time.time()
        p = measure(math.exp(x))
        t_eval = time.time() - t0
        sig = p["sigma"]
        allp = pts + [p]
        usable = [q for q in allp if math.isfinite(q["r"]) and q["r"] <= t.cap and q["bytes"] > 0]
        nearest = min(usable or allp, key=lambda q: abs(q["r"] - t.knee))  # the aim's sigma: the point nearest the knee
        a_r = aim(t, nearest["sigma"], byte_slope(usable, t.knee))
        p.update(stage=label, score=score(p["bytes"], p["r"], sig, t), aim=a_r)
        pts.append(p)
        rescore(pts, t)
        log(f"sep {label} {len(pts) - n0}: alpha {p['alpha']:.5g}: r {p['r']:.4f} (sigma {sig:.4f}; trend {p.get('r_trend', float('nan')):.4f}), about {p['bytes'] / 1e6:.1f} MB, "
            f"aim {a_r:.4f}, expected S {math.exp(p['score']) / 1e6 if math.isfinite(p['score']) else float('inf'):.1f} MB ({t_eval:.0f} s)")
        mine = pts[n0:]
        crossed = any(q["r"] <= a_r for q in mine) and any(q["r"] > a_r for q in mine)
        # p58e (12-14, P58c_smdnz b=0): with NO finite score yet (every point over the cap after noise) keep bracketing
        # finer; before, after 4 evals min(score) over all-inf scores returned the FIRST (coarsest) point, the search
        # walked back to coarse alphas (evals 5-10 at 766-799 MB, r 1.012-1.028), nothing was published from R2 and the
        # legacy path scored r 1.0133 OVER the cap. With a finite score anywhere this is the old rule (bit-identical).
        none_ok = not any(math.isfinite(q["score"]) for q in mine)
        if not crossed and (len(mine) < 4 or none_ok):
            x += math.log(step) * (0.25 if p["r"] < a_r else -0.25)  # bracket in quarter steps of `step`
            continue
        best = min(mine, key=lambda q: (q["score"], q["r"]))  # p58e: ties (all inf) -> the lowest r, not the first
        if abs(best["r"] - a_r) > R2_AIM_TOL:  # towards the aim on a least-squares line through the usable points
            use = [q for q in mine if math.isfinite(q["r"]) and q["r"] <= t.cap]
            xs, ys = [math.log(q["alpha"]) for q in use], [_lx(q["r"]) for q in use]
            if len(use) >= 2 and max(xs) - min(xs) > 1e-6:
                mx_, my_ = sum(xs) / len(xs), sum(ys) / len(ys)
                sl = sum((a - mx_) * (b - my_) for a, b in zip(xs, ys)) / sum((a - mx_) ** 2 for a in xs)
                sl = min(EXP_RANGE[1], max(EXP_RANGE[0], sl))
                x_t = mx_ + (_lx(a_r) - my_) / sl  # one noisy reading (r is not monotone at this scale) cannot throw it
            else:
                x_t = math.log(best["alpha"]) + (_lx(a_r) - _lx(best["r"])) / trend_p(mine, a_r)
            lim = math.log(1.25)  # at most a factor 1.25 from the best point per move
            x = math.log(best["alpha"]) + max(-lim, min(lim, x_t - math.log(best["alpha"])))
        else:  # converged: other roundings nearby (the score's noise makes the best of a few draws worth having)
            x = math.log(best["alpha"]) + draw * rng.uniform(-1.0, 1.0)
    return pts


def _gram_add(H: torch.Tensor, x: torch.Tensor) -> None:
    """H += x^T x in float32 from bf16 rows: bf16 tensor cores with a float32 result on CUDA (aten::mm.dtype), float32
    elsewhere."""
    if x.is_cuda and x.dtype == torch.bfloat16:
        H += torch.mm(x.t(), x, out_dtype=torch.float32)
    else:
        H.addmm_(x.t().float(), x.float())


HEAD = "lm_head.weight"
HEAD_GROUP = "lm_head"  # the head's group (collect_onepass head_gram)
EMB_ROWS, EMB_COLS = ":emb_rows", ":emb_cols"  # G keys (suffixes of the embedding's name) of the untied embedding's stats


def collect_onepass(model, batches: list, names: list, log=print, events=None, factors: bool = True, gram_device=None,
                    head_gram: bool = False, embed_stats: str | None = None) -> tuple:
    """Grams and sensitivities in ONE forward and backward pass per batch (the separate Gram walk cost a second
    forward over every token): pre-hooks add every shared input's Gram (Linears that read the same tensor share one,
    padding rows left out by the batch's attention mask) and output hooks the summed squared gradients G. Returns
    (groups {owner: Group}, G, X_head, tokens). batches: (ids, labels, attention mask) on the model's device.

    Untied 8B models (cand1-8b): gram_device holds the Grams and their factors (an 8B model's are ~32 GB in float32:
    the second GPU, the model passes stay on the first); head_gram adds the head's Gram (its input at the label
    positions, the group "lm_head" with its own token count) so the head gets error feedback like the layers;
    embed_stats (the input embedding's name) adds G[name + EMB_ROWS] (per token id: summed squared gradient of its
    embedding output) and G[name + EMB_COLS] (per column, the same sums over every token)."""
    import torch.nn.functional as F

    mods = dict(model.named_modules())
    want = set(names)
    hess, owner_of, seen, G, xh, hooks = {}, {}, {}, {}, {}, []
    cur = {}

    def layer_of(n):
        return n.rsplit(".", 2)[0] if n.count(".") >= 3 else n

    def pre(n):
        def hook(mod, inp):
            x0 = inp[0]
            got = seen.get(id(x0))
            if got is not None and got[1] is x0:
                owner_of.setdefault(n, got[0])
                return
            seen[id(x0)] = (n, x0)
            owner_of.setdefault(n, n)
            x = x0.reshape(-1, x0.shape[-1]) * cur["keepf"].to(x0.dtype)  # padding rows zeroed (static shapes, compile-friendly)
            gd = gram_device if gram_device is not None else x.device
            if n not in hess:
                hess[n] = torch.zeros(x.shape[1], x.shape[1], device=gd)
            _gram_add(hess[n], x.detach().to(gd))
        return hook

    head_rows = [0]

    def head_pre(mod, inp):  # the head runs on the label positions only (no padding among them): no mask
        x = inp[0].detach().reshape(-1, inp[0].shape[-1])
        gd = gram_device if gram_device is not None else x.device
        if HEAD not in hess:
            hess[HEAD] = torch.zeros(x.shape[1], x.shape[1], device=gd)
        _gram_add(hess[HEAD], x.to(gd))
        head_rows[0] += x.shape[0]

    def emb_fwd(mod, inp, out):
        ids = inp[0].reshape(-1)
        keep = cur["keepf"].reshape(-1).float()

        def gh(g):
            q = g.reshape(-1, g.shape[-1]).float().pow(2) * keep[:, None]
            G[embed_stats + EMB_ROWS] = G.get(embed_stats + EMB_ROWS, 0) + torch.zeros(mod.weight.shape[0], device=g.device).index_add_(0, ids, q.sum(1))
            G[embed_stats + EMB_COLS] = G.get(embed_stats + EMB_COLS, 0) + q.sum(0)
        out.register_hook(gh)

    def post(n):
        def fh(mod, inp, out):
            if n == "lm_head.weight":  # the head sees only label positions (no padding among them)
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                xh["X"] = xh.get("X", 0) + (x * x).sum(0, dtype=torch.float32)
            # squares in the gradient's dtype, summed in float32 (no float32 copy of every output gradient)
            out.register_hook(lambda g: G.__setitem__(n, G.get(n, 0) + (g * g).reshape(-1, g.shape[-1]).sum(0, dtype=torch.float32)))
        return fh

    for n in names + ["lm_head.weight"]:
        m = mods[n[: -len(".weight")]]
        if n in want:
            hooks.append(m.register_forward_pre_hook(pre(n)))
        hooks.append(m.register_forward_hook(post(n)))
    if head_gram:
        hooks.append(mods[HEAD[: -len(".weight")]].register_forward_pre_hook(head_pre))
    if embed_stats is not None:
        hooks.append(model.get_input_embeddings().register_forward_hook(emb_fwd))
    for p in model.parameters():
        p.requires_grad_(False)
    e = model.get_input_embeddings().weight
    e.requires_grad_(True)
    tokens = 0
    try:
        for ids, lab, att in batches:
            if events is not None:  # per-batch timing without a host sync per batch (read after the pass)
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                events.append(ev)
            seen.clear()
            cur["keep"] = att.reshape(-1).bool()
            cur["keepf"] = att.reshape(-1, 1)
            # the head only at the label positions (the others carry no gradient): full logits of an 8k-token batch at a
            # 152k vocabulary were 5 GB in float32 and ran an L40 out of memory
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
            tgt = lab[:, 1:]
            pos = tgt != -100
            hs = h[pos]
            cur["keep_head"] = torch.ones(hs.shape[0], dtype=torch.bool, device=hs.device)
            logits = _head_logits(model, hs)
            F.cross_entropy(logits, tgt[pos], reduction="sum").backward()
            tokens += int(att.sum())
            e.grad = None
            del h, hs, logits
    finally:
        for h in hooks:
            h.remove()
        e.requires_grad_(False)
        if events is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            events.append(ev)
    members: dict = {}
    for n in names:
        if n in owner_of:
            members.setdefault(owner_of[n], []).append(n)
    groups = {}
    if not factors:  # profiling the pass alone
        return groups, G, xh.get("X"), tokens
    if head_gram and HEAD in hess:
        members[HEAD] = [HEAD]
    for own, ms in members.items():
        H = hess.pop(own)
        groups[own[: -len(".weight")] if own.endswith(".weight") else own] = Group(
            ms, [mods[m[: -len(".weight")]].weight.shape[0] for m in ms], _inverse_factor(H), torch.diag(H).clone(),
            head_rows[0] if own == HEAD else tokens)
        del H
    log(f"sep stats (one pass): Grams of {len(groups)} groups and sensitivities from {tokens} tokens")
    return groups, G, xh.get("X"), tokens


def tie_head_group(groups: dict, embed_name: str) -> dict:
    """SEP_TIED_EF: on a tied model the head's group (collect_onepass head_gram) codes the shared table under its
    stored name (the input embedding's; lm_head.weight is not a separate tensor in the file): one matrix, error feedback
    with the head's input Gram. In place; returns groups."""
    import dataclasses

    if HEAD_GROUP in groups:
        groups[HEAD_GROUP] = dataclasses.replace(groups[HEAD_GROUP], names=[embed_name])
    return groups


# ---- stage cache (11-28: no test re-runs work it already has) ---------------------------------------------------
# Under SEP_CACHE/<key>/: stats.pt (stage 1: groups with U and X, G, X_head, tokens), search.json (stage 2: every point,
# the best, the R3 alpha), codes_<alpha>.pt (stage 2/3: the rounded codes of an alpha), steps/step_<n>.pt (stage 3: the
# step multipliers after n optimiser steps with the r curve so far), and the published artifacts' paths in
# published.json (stage 4). The key: the model (config + every weight file's size and name), the train data (path, size),
# the stats token count and the stats variant.


def stage_key(model_dir, data_path, tokens: int, variant: str = "") -> str:
    import hashlib
    from pathlib import Path

    h = hashlib.sha256()
    md = Path(model_dir)
    h.update((md / "config.json").read_bytes())
    for f in sorted(md.glob("*.safetensors")):
        h.update(f"{f.name}:{f.stat().st_size}".encode())
    dp = Path(data_path)
    h.update(f"{dp.name}:{dp.stat().st_size}:{tokens}:{variant}".encode())
    return h.hexdigest()[:16]


def _atomic_save(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def save_stats(path: str, groups: dict, G: dict, x_head, tokens: int) -> None:
    _atomic_save(dict(groups={k: dict(names=g.names, rows=g.rows, U=g.U.cpu(), X=g.X.cpu(), tokens=g.tokens) for k, g in groups.items()},
                      G={n: v.cpu() for n, v in G.items()}, x_head=None if x_head is None else x_head.cpu(), tokens=tokens), path)


def load_stats(path: str, device=None):
    d = torch.load(path, map_location="cpu", weights_only=False)
    dev = device or "cpu"
    groups = {k: Group(v["names"], v["rows"], v["U"].to(dev), v["X"].to(dev), v["tokens"]) for k, v in d["groups"].items()}
    G = {n: v.to(dev) for n, v in d["G"].items()}
    return groups, G, None if d["x_head"] is None else d["x_head"].to(dev), d["tokens"]


def save_codes(path: str, kept: dict) -> None:
    _atomic_save({n: v.cpu() for n, v in kept.items()}, path)


def load_codes(path: str, device=None) -> dict:
    return {n: v.to(device or "cpu") for n, v in torch.load(path, map_location="cpu", weights_only=False).items()}


def save_steps(path: str, ql: dict, step: int, curve: list, extra: dict | None = None) -> None:
    """Stage-3 checkpoint: every SepLinear's multipliers (row and column, the `scale` vector) after `step` steps."""
    _atomic_save(dict(step=step, curve=list(curve), scale={n: q.scale.detach().cpu().clone() for n, q in ql.items()}, extra=extra or {}), path)


def load_steps(path: str, ql: dict) -> dict:
    """Put a checkpoint's multipliers into the SepLinears; returns the checkpoint (step, curve, extra). The optimiser's
    moments are not in it: a resumed run starts Adam afresh at the saved multipliers."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for n, q in ql.items():
            q.scale.copy_(d["scale"][n].to(q.scale.device))
    return d


def latest_steps(dirname: str, at_most: int | None = None):
    """The path of the saved step checkpoint with the most steps (at most `at_most`), or None."""
    import glob

    best, path = -1, None
    for p in glob.glob(os.path.join(dirname, "step_*.pt")):
        n = int(os.path.basename(p)[5:-3])
        if (at_most is None or n <= at_most) and n > best:
            best, path = n, p
    return path


@torch.no_grad()
def round_with_steps(model, teacher_params: dict, pl: Plan, steps: dict, block: int = int(os.environ.get("SEP_ROUND_BLOCK", "64")), keep: bool = True,
                     bits_on_gpu: bool = False):
    """Round every coded matrix at GIVEN stored steps (steps[name] = (row [o], col [i]) as served: bf16 values) and write
    the weights. For re-roundings near a step-trained point: its trained row and column multipliers stay in the steps,
    so the members of one input group (q/k/v, gate/up) no longer share column steps; each member is then its own
    problem on the group's shared factor U (rows are independent given U, so stacking only saved launches).
    Returns (bits estimate, {name: 2P int16} when keep)."""
    from quantkit_c72.e8 import nearest
    from quantkit_c72.sep_triton import fb_e8

    ps = dict(model.named_parameters())
    bits, kept = 0.0, {}
    by_shape: dict = {}
    for own, g in pl.groups.items():
        for n, rows in zip(g.names, g.rows):
            by_shape.setdefault((rows, g.U.shape[0]), []).append((n, own))
    for shape, items in by_shape.items():
        for k in range(0, len(items), 8):
            batch = items[k : k + 8]
            dev = pl.groups[batch[0][1]].U.device
            W = torch.stack([teacher_params[n].float().to(dev) for n, _ in batch])
            A = torch.stack([steps[n][0].float().to(dev) for n, _ in batch])
            B = torch.stack([steps[n][1].float().to(dev) for n, _ in batch])
            U = torch.stack([pl.groups[o].U for _, o in batch])
            P2 = fb_e8(W, U, A, B, block=block)
            for bi, (n, _) in enumerate(batch):
                ps[n].data.copy_(((P2[bi] * 0.5 * A[bi][:, None]) * B[bi][None, :]).to(ps[n].dtype))
                bits = bits + (code_bits_t(P2[bi]) if bits_on_gpu else code_bits(P2[bi]))
                if keep:
                    kept[n] = to_d16(P2[bi], n)
            del W, A, B, U, P2
    for n, own in pl.owner.items():  # plain rounding (embedding)
        if own is not None or n not in steps:
            continue
        W = teacher_params[n].float()
        A, Bc = steps[n][0].float().to(W.device), steps[n][1].float().to(W.device)
        S = A[:, None] * Bc[None, :]
        P2 = _plain_codes(W, S, n)
        ps[n].data.copy_(((P2 * 0.5 * A[:, None]) * Bc[None, :]).to(ps[n].dtype))
        _fill(ps[n], n)
        bits = bits + (code_bits_t(P2) if bits_on_gpu else code_bits(P2))
        if keep:
            kept[n] = to_d16(P2, n)
    side = sum(8 * 2 * (steps[n][0].numel() + steps[n][1].numel()) for n in steps)
    return bits + side, kept


@torch.no_grad()
def snap_steps(ql: dict, pl: Plan, factor: float, block: int = int(os.environ.get("SEP_ROUND_BLOCK", "64"))) -> dict:
    """Progressive snap (stage 3): re-round every SepLinear's CURRENT weight W_eff = P x trained row x col steps onto a
    grid `factor` coarser (> 1) or finer (< 1): the row step bases scale by `factor`, the trained multipliers stay, and the
    E8 error feedback on the stage-1 factors U places the new codes. On the same grid (factor 1) the codes do not move;
    near it, mostly the codes at rounding boundaries move, so the training survives (unlike a re-round of the original
    W, which throws it away). Returns dict(changed=codes changed, total=codes, bits=bits of the new codes)."""
    from quantkit_c72.sep_triton import fb_e8

    by_shape: dict = {}
    for own, g in pl.groups.items():
        for n in g.names:
            if n in ql:
                by_shape.setdefault((ql[n].out_features, g.U.shape[0]), []).append((n, own))
    changed, total, bits = 0, 0, 0.0
    for items in by_shape.values():
        for k in range(0, len(items), 8):
            batch = items[k : k + 8]
            qs = [ql[n] for n, _ in batch]
            dev = qs[0].p2.device
            W = torch.stack([q._wf() for q in qs])  # float32: the weights as trained (P x row x col)
            for q in qs:
                q.a.mul_(factor)
            st = [q.steps() for q in qs]
            A = torch.stack([x[0] for x in st])
            B = torch.stack([x[1] for x in st])
            U = torch.stack([pl.groups[o].U.to(dev) for _, o in batch])
            P2 = fb_e8(W, U, A, B, block=block)
            for (n, _), q, p in zip(batch, qs, P2):
                p = to_d16(p, n)
                changed += int((p != q.p2).sum())
                total += p.numel()
                q.p2.copy_(p)
                q.cached, q._p8c, q._w8 = None, None, None
                bits += float(code_bits_t(p))
            del W, A, B, U, P2
    return dict(changed=changed, total=total, bits=bits)


@torch.no_grad()
def round_plain(model, teacher_params: dict, pl: Plan, n: str, alpha: float) -> torch.Tensor:
    """A matrix without a Gram group (the embedding) rounded to nearest at alpha and written into the model; its codes."""
    from quantkit_c72.e8 import nearest

    W = teacher_params[n].float()
    A, Bc = row_steps(pl, n, alpha).to(W.device), pl.b[n].float().to(W.device)
    S = A[:, None] * Bc[None, :]
    P2 = _plain_codes(W, S, n)
    p = dict(model.named_parameters())[n]
    p.data.copy_(((P2 * 0.5 * A[:, None]) * Bc[None, :]).to(p.dtype))
    _fill(p, n)
    return to_d16(P2, n)


# ---- rounding with a cache of everything that does not change between evaluations (stage 2 / 5 speed) --------------


class RoundCache:
    """Per shape (stacked rows, columns): the teacher's weights of every group stacked once as a columns-major float32
    copy [B, n, R], the groups' factors stacked [B, n, n] (the groups then point into the stack: no second copy), the
    column steps [B, n], and where every member's rows sit. An evaluation copies Wt once (the feedback consumes it) and
    rounds each shape in one sequence of launches; every stack was rebuilt per evaluation before (~0.1 s of copies)."""

    def __init__(self, pl: Plan, teacher_params: dict):
        by: dict = {}
        for own, g in pl.groups.items():
            by.setdefault((sum(g.rows), g.U.shape[0]), []).append(own)
        self.shapes = []
        for shape, owners in by.items():
            names = [pl.groups[o].names for o in owners]
            rows = [pl.groups[o].rows for o in owners]
            Wt = torch.stack([torch.cat([teacher_params[n].float() for n in ns], 0).t() for ns in names]).contiguous()
            U = torch.stack([pl.groups[o].U for o in owners])
            for i, o in enumerate(owners):
                pl.groups[o].U = U[i]
            B = torch.stack([pl.b[ns[0]].float().to(Wt.device) for ns in names])
            self.shapes.append(dict(owners=owners, names=names, rows=rows, Wt=Wt, U=U, B=B))


@torch.no_grad()
def round_all_cached(model, cache: RoundCache, pl: Plan, alpha: float, block: int = 256, keep: bool = False, teacher_params=None):
    """round_all through a RoundCache: the same codes and weights (the kernel writes the decoded bf16 weights in the
    decoder's order), the bits as one GPU sum read once. Returns (bits estimate, kept codes when keep)."""
    from quantkit_c72.e8 import nearest
    from quantkit_c72.sep_triton import fb_e8

    ps = dict(model.named_parameters())
    bits, kept = None, {}
    for sh in cache.shapes:
        A = torch.stack([torch.cat([row_steps(pl, n, alpha) for n in ns], 0) for ns in sh["names"]]).to(sh["Wt"].device)
        Bt_, n, R = sh["Wt"].shape
        wout = torch.empty(Bt_, R, n, device=sh["Wt"].device, dtype=torch.bfloat16)
        P2 = fb_e8(None, sh["U"], A, sh["B"], block=block, wt=sh["Wt"].clone(), wout=wout)
        for bi, (ns, rs) in enumerate(zip(sh["names"], sh["rows"])):
            r0 = 0
            for nm, rows in zip(ns, rs):
                ps[nm].data.copy_(wout[bi, r0 : r0 + rows])
                if keep:
                    kept[nm] = to_d16(P2[bi, r0 : r0 + rows], nm)
                nb = code_bits_t(P2[bi, r0 : r0 + rows])  # per matrix, as round_all counts
                bits = nb if bits is None else bits + nb
                r0 += rows
        del P2, wout
    for nm, own in pl.owner.items():  # plain rounding (embedding)
        if own is not None:
            continue
        W = teacher_params[nm].float()
        A = row_steps(pl, nm, alpha).to(W.device)
        Bc = pl.b[nm].to(W.device)
        S = A[:, None] * Bc[None, :]
        P2 = _plain_codes(W, S, nm)
        ps[nm].data.copy_(((P2 * 0.5 * A[:, None]) * Bc[None, :]).to(ps[nm].dtype))
        _fill(ps[nm], nm)
        nb = code_bits_t(P2)
        bits = nb if bits is None else bits + nb
        if keep:
            kept[nm] = to_d16(P2, nm)
    side = sum(8 * 2 * (pl.a[k].numel() + pl.b[k].numel()) for k in pl.a)
    return float(bits) + side, kept


class CalibBatches:
    """The calibration rows as score_rows batches them (sorted by length, at most `batch` rows and `max_tokens` padded
    tokens), built once on the device; losses(model) runs every batch with no host sync until the end (score_rows built
    the batch tensors on the host and synced once per row, every evaluation) and a fused head loss: per label position
    logsumexp - the target's logit in float32 (the same value as log_softmax(...).gather, without a float32 copy of
    the logits), compiled when SEP_COMPILE_HEAD=1 (CUDA)."""

    def __init__(self, rows, device, batch: int = 16, max_tokens: int = 16384, chunk: int = 2048):
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
        self.batches, self.chunk, self.n = [], chunk, len(rows)
        k = 0
        while k < len(order):
            idx = [order[k]]
            while k + len(idx) < len(order) and len(idx) < batch and (len(idx) + 1) * len(rows[order[k + len(idx)]]["input_ids"]) <= max_tokens:
                idx.append(order[k + len(idx)])
            k += len(idx)
            n = max(len(rows[i]["input_ids"]) for i in idx)
            n = -(-n // _PAD_MULT) * _PAD_MULT  # same frame rule as qat.collate (one compiled variant, not two)
            ids = torch.zeros(len(idx), n, dtype=torch.long)
            lab = torch.full((len(idx), n), -100, dtype=torch.long)
            att = torch.zeros(len(idx), n, dtype=torch.long)
            for r, i in enumerate(idx):
                m = len(rows[i]["input_ids"])
                ids[r, :m] = torch.tensor(rows[i]["input_ids"])
                lab[r, :m] = torch.tensor(rows[i]["labels"])
                att[r, :m] = 1
            pos = lab[:, 1:] != -100
            row = torch.arange(len(idx)).unsqueeze(1).expand_as(pos)[pos]
            tgt = ids[:, 1:][pos]
            self.batches.append(dict(idx=torch.tensor(idx, device=device), ids=ids.to(device), att=att.to(device), pos=pos.to(device),
                                     row=row.to(device), tgt=tgt.to(device), npos=pos.sum(1).clamp_min(1).to(device)))
        self._loss = _head_loss
        if os.environ.get("SEP_COMPILE_HEAD", "1") == "1" and torch.cuda.is_available():
            self._loss = torch.compile(_head_loss, dynamic=True)

    @torch.no_grad()
    def losses(self, model) -> list:
        from quantkit_c72.heads import logits as head_logits

        out = torch.zeros(self.n, device=self.batches[0]["ids"].device)
        for b in self.batches:
            h = model.model(input_ids=b["ids"], attention_mask=b["att"], use_cache=False).last_hidden_state[:, :-1][b["pos"]]
            nll = torch.cat([self._loss(head_logits(model, h[a : a + self.chunk]), b["tgt"][a : a + self.chunk])
                             for a in range(0, h.shape[0], self.chunk)]) if h.shape[0] else h.new_zeros(0).float()
            s = torch.zeros(len(b["idx"]), device=h.device).index_add_(0, b["row"], nll) / b["npos"]
            out[b["idx"]] = s
        return out.tolist()  # the one host sync


def _head_loss(logits: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    lf = logits.float()
    return torch.logsumexp(lf, -1) - lf.gather(1, tgt.unsqueeze(1)).squeeze(1)


@torch.no_grad()
def round_with_steps_cached(model, cache: RoundCache, pl: Plan, steps: dict, block: int = 256, keep: bool = False, teacher_params=None):
    """round_with_steps through the cache (member-level stacks, built once on the first call: trained column steps differ
    between the members of a group, so each member is its own problem on the group's factor)."""
    from quantkit_c72.e8 import nearest
    from quantkit_c72.sep_triton import fb_e8

    if not hasattr(cache, "members"):
        by: dict = {}
        for own, g in pl.groups.items():
            for nm, rows in zip(g.names, g.rows):
                by.setdefault((rows, g.U.shape[0]), []).append((nm, own))
        cache.members = []
        for shape, items in by.items():
            Wt = torch.stack([teacher_params[nm].float().t() for nm, _ in items]).contiguous()
            U = torch.stack([pl.groups[o].U for _, o in items])
            cache.members.append(dict(items=items, Wt=Wt, U=U))
    ps = dict(model.named_parameters())
    bits, kept = None, {}
    for sh in cache.members:
        A = torch.stack([steps[nm][0].float() for nm, _ in sh["items"]]).to(sh["Wt"].device)
        Bc = torch.stack([steps[nm][1].float() for nm, _ in sh["items"]]).to(sh["Wt"].device)
        Bt_, n, R = sh["Wt"].shape
        wout = torch.empty(Bt_, R, n, device=sh["Wt"].device, dtype=torch.bfloat16)
        P2 = fb_e8(None, sh["U"], A, Bc, block=block, wt=sh["Wt"].clone(), wout=wout)
        for bi, (nm, _) in enumerate(sh["items"]):
            ps[nm].data.copy_(wout[bi])
            nb = code_bits_t(P2[bi])
            bits = nb if bits is None else bits + nb
            if keep:
                kept[nm] = to_d16(P2[bi], nm)
        del P2, wout
    for nm, own in pl.owner.items():
        if own is not None or nm not in steps:
            continue
        W = teacher_params[nm].float()
        A, Bv = steps[nm][0].float().to(W.device), steps[nm][1].float().to(W.device)
        S = A[:, None] * Bv[None, :]
        P2 = _plain_codes(W, S, nm)
        ps[nm].data.copy_(((P2 * 0.5 * A[:, None]) * Bv[None, :]).to(ps[nm].dtype))
        _fill(ps[nm], nm)
        nb = code_bits_t(P2)
        bits = nb if bits is None else bits + nb
        if keep:
            kept[nm] = to_d16(P2, nm)
    side = sum(8 * 2 * (steps[k][0].numel() + steps[k][1].numel()) for k in steps)
    return float(bits) + side, kept


# ---- compile-friendly stats taps (stage 1): custom ops instead of module hooks --------------------------------------
from typing import Optional as _Opt  # noqa: E402


@torch.library.custom_op("sep::sq_acc", mutates_args=("G",))
def _sq_acc(g: torch.Tensor, G: torch.Tensor) -> None:
    G.add_((g * g).reshape(-1, g.shape[-1]).sum(0, dtype=torch.float32))


@torch.library.custom_op("sep::lin_tap", mutates_args=("H",))
def _lin_tap(x: torch.Tensor, W: torch.Tensor, bias: _Opt[torch.Tensor], H: torch.Tensor, keep: torch.Tensor, gram: bool) -> torch.Tensor:
    y = torch.nn.functional.linear(x, W, bias)
    if gram:
        xr = x.reshape(-1, x.shape[-1]) * keep.reshape(-1, 1).to(x.dtype)
        _gram_add(H, xr.detach())
    return y


@_lin_tap.register_fake
def _(x, W, bias, H, keep, gram):
    return x.new_empty(*x.shape[:-1], W.shape[0])


def _lin_tap_setup(ctx, inputs, output):
    x, W, bias, H, keep, gram = inputs
    ctx.save_for_backward(W)
    ctx.G = None


def _lin_tap_bwd(ctx, gy):
    (W,) = ctx.saved_tensors
    if ctx.G is not None:
        _sq_acc(gy, ctx.G)
    return gy @ W.to(gy.dtype), None, None, None, None, None


class TapLinear(torch.nn.Module):
    """A frozen Linear whose forward adds its input Gram (owner of a shared input only) and whose backward adds the
    output rows' summed squared gradients to G, through custom ops (sep::lin_tap, sep::sq_acc) that a compiled layer
    keeps opaque, so the decoder layer itself compiles (the Python hooks broke its graphs)."""

    def __init__(self, lin: torch.nn.Linear, H: torch.Tensor | None, G: torch.Tensor, keep_ref: dict):
        super().__init__()
        self.weight, self.bias = lin.weight, lin.bias
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.H = H if H is not None else torch.zeros(1, 1, device=lin.weight.device)
        self.gram = H is not None
        self.G = G
        self.keep_ref = keep_ref

    def forward(self, x):
        return _Tap.apply(x, self.weight, self.bias, self.H, self.keep_ref["keep"], self.gram, self.G)


class _Tap(torch.autograd.Function):
    """The autograd edge of sep::lin_tap: forward through the custom op, backward g @ W and G += sum(g^2)."""

    @staticmethod
    def forward(ctx, x, W, bias, H, keep, gram, G):
        ctx.save_for_backward(W)
        ctx.G = G
        return _lin_tap(x, W, bias, H, keep, gram)

    @staticmethod
    def backward(ctx, gy):
        (W,) = ctx.saved_tensors
        _sq_acc(gy, ctx.G)
        gb = None
        return gy @ W.to(gy.dtype), None, gb, None, None, None, None


def collect_tapped(model, batches: list, names: list, log=print, compile_layers_fn=None, events=None, factors: bool = True) -> tuple:
    """collect_onepass with TapLinears (and, given compile_layers_fn, compiled decoder layers): the same Grams, G and
    head statistics. The shared-input groups come from one eager probe batch; the head keeps a plain hook."""
    import torch.nn.functional as F

    mods = dict(model.named_modules())
    # 1. which Linears share an input (q/k/v, gate/up): one eager forward on the first batch
    owner_of, seen, hooks = {}, {}, []

    def probe(n):
        def hook(mod, inp):
            x0 = inp[0]
            got = seen.get(id(x0))
            owner_of.setdefault(n, got[0] if got is not None and got[1] is x0 else n)
            if got is None:
                seen[id(x0)] = (n, x0)
        return hook

    for n in names:
        hooks.append(mods[n[: -len(".weight")]].register_forward_pre_hook(probe(n)))
    with torch.no_grad():
        ids, lab, att = batches[0]
        for li in range(1):
            seen.clear()
            model.model(input_ids=ids, attention_mask=att, use_cache=False)
    for h in hooks:
        h.remove()
    # 2. TapLinears
    keep_ref = {"keep": torch.ones(1, device=next(model.parameters()).device)}
    G, hess, orig = {}, {}, {}
    for n in names:
        lin = mods[n[: -len(".weight")]]
        dev = lin.weight.device
        G[n] = torch.zeros(lin.out_features, device=dev)
        own = owner_of.get(n, n)
        if own == n:
            hess[n] = torch.zeros(lin.in_features, lin.in_features, device=dev)
        path = n[: -len(".weight")]
        parent, leaf = path.rsplit(".", 1)
        orig[n] = lin
        setattr(mods[parent], leaf, TapLinear(lin, hess.get(n), G[n], keep_ref))
    if compile_layers_fn is not None:
        compile_layers_fn(model)
    xh, Gh = {}, {}

    def head_hook(mod, inp, out):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1])
        xh["X"] = xh.get("X", 0) + (x * x).sum(0, dtype=torch.float32)
        out.register_hook(lambda g: Gh.__setitem__("g", Gh.get("g", 0) + (g * g).reshape(-1, g.shape[-1]).sum(0, dtype=torch.float32)))

    hh = model.lm_head.register_forward_hook(head_hook)
    for p in model.parameters():
        p.requires_grad_(False)
    e = model.get_input_embeddings().weight
    e.requires_grad_(True)
    tokens = 0
    try:
        for ids, lab, att in batches:
            if events is not None:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                events.append(ev)
            keep_ref["keep"] = att.reshape(-1).to(torch.bfloat16)
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
            tgt = lab[:, 1:]
            pos = tgt != -100
            logits = _head_logits(model, h[pos])
            F.cross_entropy(logits, tgt[pos], reduction="sum").backward()
            tokens += int(att.sum())
            e.grad = None
            del h, logits
    finally:
        hh.remove()
        e.requires_grad_(False)
        if events is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            events.append(ev)
        for n, lin in orig.items():  # the plain Linears back
            path = n[: -len(".weight")]
            parent, leaf = path.rsplit(".", 1)
            setattr(mods[parent], leaf, lin)
        if getattr(model, "_layers_compiled", False):
            model._layers_compiled = False
    G["lm_head.weight"] = Gh.get("g")
    members: dict = {}
    for n in names:
        members.setdefault(owner_of.get(n, n), []).append(n)
    groups = {}
    if not factors:  # a probe
        return groups, G, xh.get("X"), tokens
    for own, ms in members.items():
        H = hess.pop(own)
        groups[own[: -len(".weight")]] = Group(ms, [mods[m[: -len(".weight")]].weight.shape[0] for m in ms], _inverse_factor(H),
                                               torch.diag(H).clone(), tokens)
        del H
    log(f"sep stats (taps{', compiled' if compile_layers_fn else ''}): Grams of {len(groups)} groups and sensitivities from {tokens} tokens")
    return groups, G, xh.get("X"), tokens



# Stats-batch memory model (compiled tapped layers, forward + backward, embedding gradient on so every layer keeps its
# activations). Per padded token: STATS_ACT_COEF x 2 bytes x (5h + 2q + 2kv + 3I) per layer (the 7B compiled layer keeps
# 156 KiB per token, dev/act_memory.py: 1.14 x that count); per label position: STATS_HEAD_BYTES x vocab (bf16 logits,
# their float copy, softmax, gradients). Fixed: the Grams (float32 h^2 for q/k/v and for gate/up, q^2 for o, I^2 for
# down, per layer), G and the embedding gradient. Fitted on the L40 1.5B probes: 5,500 tokens with 2,959 labels peaked
# at 33.6 GiB (model: 33.6), 8,086 tokens with 5,617 labels ran out of memory (model: 46.6 GiB of 44.4).
STATS_ACT_COEF, STATS_HEAD_BYTES, STATS_MEM_FRACTION = 1.14, 20.0, 0.90


def stats_memory(cfg) -> tuple:
    """(fixed bytes, bytes per padded token, bytes per label position) of the tapped stats pass for a model config."""
    h, I, L, V = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size
    hd = getattr(cfg, "head_dim", None) or h // cfg.num_attention_heads
    q, kv = cfg.num_attention_heads * hd, getattr(cfg, "num_key_value_heads", cfg.num_attention_heads) * hd
    grams = 4.0 * L * (2 * h * h + q * q + I * I)
    g = 4.0 * L * (q + 2 * kv + h + 2 * I + h)
    fixed = grams + g + 2.0 * V * h  # + the embedding gradient (bf16)
    per_tok = STATS_ACT_COEF * 2.0 * L * (5 * h + 2 * q + 2 * kv + 3 * I)
    return fixed, per_tok, STATS_HEAD_BYTES * V


def auto_stats_batch(model, examples, names=None, compile_layers_fn=None, log=print, ntok: int = 1 << 20, free=None) -> int:
    """The stats batch (padded tokens) from a memory formula, no probe: batch = (f x free - fixed) / bytes per token,
    where a token costs its activations plus, at a label position, its head share. The label share of the planned
    batches (the same sampler and seed as the stats pass) is checked: the batch shrinks until the fullest batch fits.
    Eager layers keep about 2.8x more activations than compiled ones (compile_layers)."""
    import random as _random

    from quantkit_c72.qat import batches as _batches

    dev = next(model.parameters()).device
    if free is None:
        free = torch.cuda.mem_get_info(dev)[0]
    fixed, per_tok, per_lab = stats_memory(model.config)
    if compile_layers_fn is None:
        per_tok *= 2.75
    budget = STATS_MEM_FRACTION * free - fixed
    nlab = [sum(1 for x in e[1][1:] if x != -100) for e in examples]
    share = sum(nlab) / max(1, sum(len(e[0]) for e in examples))
    lo, hi = 1024, 32768
    if budget <= lo * (per_tok + per_lab):
        log(f"stats batch {lo} tokens: only {budget / 2**30:.1f} GiB after the fixed {fixed / 2**30:.1f} GiB (Grams) of "
            f"{free / 2**30:.1f} GiB free; this will likely run out of memory")
        return lo
    bt = int(budget / (per_tok + share * per_lab))
    for _ in range(8):  # the fullest planned batch must fit
        bt = max(lo, min(hi, bt // 256 * 256))
        got, need = 0, 0.0
        for b in _batches(examples, bt, _random.Random(1)):
            if got >= ntok:
                break
            n = max(len(examples[i][0]) for i in b)
            got += sum(len(examples[i][0]) for i in b)
            need = max(need, n * len(b) * per_tok + sum(nlab[i] for i in b) * per_lab)
        if need <= budget or bt == lo:
            break
        bt = int(bt * budget / need * 0.99)
    log(f"stats batch {bt} tokens (formula: {free / 2**30:.1f} GiB free, fixed {fixed / 2**30:.1f} GiB, "
        f"{per_tok / 2**20:.2f} MiB per token + {per_lab / 2**20:.2f} MiB per label, label share {share:.2f}; "
        f"fullest batch {need / 2**30:.1f} of {budget / 2**30:.1f} GiB)")
    return bt


def onepass_batch(cfg, free: float, grams_here: bool = True, label_share: float = 0.5, lo: int = 2048, hi: int = 4096) -> int:
    """The stats batch (padded tokens) of collect_onepass on a device with `free` bytes (eager layers: 2.75 x the
    compiled activations of stats_memory); without the Grams when they live on another device (gram_device). The
    1.5B default (4096) is the upper end; an 8B model on one 80 GB H100 next to its teacher gets ~3k."""
    fixed, per_tok, per_lab = stats_memory(cfg)
    if not grams_here:
        h, I, L = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers
        hd = getattr(cfg, "head_dim", None) or h // cfg.num_attention_heads
        q = cfg.num_attention_heads * hd
        fixed -= 4.0 * L * (2 * h * h + q * q + I * I)
    bt = int((STATS_MEM_FRACTION * free - fixed) / (2.75 * per_tok + label_share * per_lab))
    return max(lo, min(hi, bt // 256 * 256))


def gram_bytes(cfg, untied: bool = True) -> float:
    """Float32 bytes of collect_onepass's Grams (one per shared input) plus their factors U (same size), head included
    when untied: the memory planned on gram_device."""
    h, I, L = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers
    hd = getattr(cfg, "head_dim", None) or h // cfg.num_attention_heads
    q = cfg.num_attention_heads * hd
    one = 4.0 * (L * (2 * h * h + q * q + I * I) + (h * h if untied else 0))
    # the factors replace the Grams one by one (hess.pop): the peak is one set plus the largest one's Cholesky work
    return one + 4 * 4.0 * max(I * I, h * h, q * q)
