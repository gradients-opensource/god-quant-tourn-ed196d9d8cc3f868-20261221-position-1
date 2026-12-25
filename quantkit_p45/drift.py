"""Sequential re-rounding with the student's own inputs (WaterSIC, arXiv 2603.04956, App. C-E; Qronos / QA-LDLQ).

The stock rounding (sep.round_all) treats every layer alone: Grams of the bf16 teacher's inputs, target = the original
weight. Here the layers are re-rounded in forward order at a fixed alpha, each group seeing the inputs of the student
whose earlier groups are already rounded:

  drift     min E||W x - W' x^||^2:  target W* = W S_xx^ S_x^x^^-1, Gram S_x^x^ (x = teacher input, x^ = student input)
  residual  o_proj / down_proj (write to the residual stream) also cancel the residual error carried in:
            W* = (W S_xx^ + S_dx^) S_x^x^^-1, d = teacher residual - student residual at their add
  rescale   closed-form diagonal rescalers W' = diag(t) W0 diag(g) of the rounded W0 in the S_x^x^ metric (column g by
            one linear solve, then rows t; the per-column g is WaterSIC's LMMSE shrinkage, generalised)
  actorder  feedback in decreasing Gram-diagonal order (GPTQ act-order) instead of the natural column order

Column steps stay the plan's (sizes stay comparable at one alpha); the error-feedback factor is the new Gram's.
Returns {name: dict(p2, t, g)}: the codes and the rescalers (t rows, g columns; ones when off). The student's weights
are written (decoder order, times the rescalers) so r can be measured at once.
"""
from __future__ import annotations

import time

import torch


def _layer_kwargs(teacher, samples, layers):
    from quantkit_p45.gptq import _Stop

    dev = next(teacher.parameters()).device
    cache = []

    def catch(module, args, kwargs):
        h = args[0] if args else kwargs.pop("hidden_states")
        cache.append([h, args[1:], {k: v for k, v in kwargs.items() if k != "hidden_states"}])
        raise _Stop

    hd = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    try:
        for s in samples:
            try:
                teacher(input_ids=s.to(dev), use_cache=False)
            except _Stop:
                pass
    finally:
        hd.remove()
    return cache


def _first_inputs(student, samples, layers_s):
    from quantkit_p45.gptq import _Stop

    dev = next(student.parameters()).device
    hs = []

    def catch(module, args, kwargs):
        hs.append(args[0] if args else kwargs["hidden_states"])
        raise _Stop

    hd = layers_s[0].register_forward_pre_hook(catch, with_kwargs=True)
    try:
        for s in samples:
            try:
                student(input_ids=s.to(dev), use_cache=False)
            except _Stop:
                pass
    finally:
        hd.remove()
    return hs


def _run(layer, h, args, kw):
    o = layer(h, *args, **kw)
    return o[0] if isinstance(o, (tuple, list)) else o


@torch.no_grad()
def _rescale(W0: torch.Tensor, Wt: torch.Tensor, H: torch.Tensor, iters: int = 2):
    """Diagonal t [o], g [i] minimising tr((Wt - t W0 g) H (.)^T)."""
    o, i = W0.shape
    t = torch.ones(o, device=W0.device)
    g = torch.ones(i, device=W0.device)
    eye = torch.eye(i, device=W0.device)
    for _ in range(iters):
        A = W0 * t[:, None]
        M = (A.t() @ A) * H  # (H o (A^T A)) g = diag(A^T Wt H)
        rhs = ((A.t() @ Wt) * H).sum(1)  # diag(A^T Wt H)_j = sum_k (A^T Wt)_jk H_kj
        M += eye * (1e-6 * torch.diag(M).mean().clamp_min(1e-30))
        g = torch.linalg.solve(M, rhs)
        B = W0 * g[None, :]
        BH = B @ H
        t = (Wt * BH).sum(1) / (B * BH).sum(1).clamp_min(1e-30)
    return t, g


@torch.no_grad()
def drift_reround(student, teacher, tp: dict, pl, alpha: float, samples: list, residual: bool = True, drift: bool = True,
                  rescale: bool = False, actorder: bool = False, damp: float = 0.01, block: int = 64, log=print) -> dict:
    """Runs every decoder layer EAGER (compiled ones restored after): the Linear pre-hooks that capture each group's
    inputs are registered after qat.compile_layers, and dynamo does not guard on submodule hooks
    (skip_nnmodule_hook_guards), so a compiled layer whose graph is already cached never calls them
    (r1130_def 12-04: "sep drift failed (KeyError: 's')", the run fell back to the stock codes)."""
    from quantkit_p45.gptq import _decoder_layers

    saved = []
    for m in {id(student): student, id(teacher): teacher}.values():
        for layer in _decoder_layers(m)[0]:
            saved.append((layer, getattr(layer, "_compiled_call_impl", None)))
            layer._compiled_call_impl = None
    try:
        return _drift_reround(student, teacher, tp, pl, alpha, samples, residual, drift, rescale, actorder, damp, block, log)
    finally:
        for layer, c in saved:
            layer._compiled_call_impl = c


def _drift_reround(student, teacher, tp, pl, alpha, samples, residual, drift, rescale, actorder, damp, block, log) -> dict:
    from quantkit_p45 import sep
    from quantkit_p45.gptq import _decoder_layers
    from quantkit_p45.sep_triton import fb_e8

    t_all = time.time()
    layers_t, path = _decoder_layers(teacher)
    layers_s, _ = _decoder_layers(student)
    cache = _layer_kwargs(teacher, samples, layers_t)
    hs = _first_inputs(student, samples, layers_s)
    ps = dict(student.named_parameters())
    out = {}
    stats = dict(groups=0, res=0)
    for li in range(len(layers_t)):
        Lt, Ls = layers_t[li], layers_s[li]
        prefix = f"{path}.{li}."
        owners = []  # this layer's groups in forward order (names() order of the Linears)
        for n, m in Lt.named_modules():
            w = prefix + n + ".weight"
            if isinstance(m, torch.nn.Linear) and w in pl.owner and pl.owner[w]:
                own = pl.owner[w]
                if own not in owners:
                    owners.append(own)
        for own in owners:
            g = pl.groups[own]
            names = [n for n in g.names if n not in sep.ROW_KEEP and n not in sep.POST_ROT]
            if not names:
                continue
            first = names[0][len(prefix) : -len(".weight")]
            mt, ms = Lt.get_submodule(first), Ls.get_submodule(first)
            kind = "o" if first.endswith("o_proj") else "down" if first.endswith("down_proj") else ""
            res_mod = None
            if residual and kind == "down" and hasattr(Lt, "post_attention_layernorm"):
                res_mod = "post_attention_layernorm"
            Sss = Sts = Sds = None
            cap = {}

            def grab(key):
                def hook(module, inp):
                    cap[key] = inp[0].reshape(-1, inp[0].shape[-1]).float()

                return hook

            hk = [mt.register_forward_pre_hook(grab("t")), ms.register_forward_pre_hook(grab("s"))]
            if res_mod:
                hk += [Lt.get_submodule(res_mod).register_forward_pre_hook(grab("rt")),
                       Ls.get_submodule(res_mod).register_forward_pre_hook(grab("rs"))]
            try:
                for item, h_s in zip(cache, hs):
                    cap.clear()
                    _run(Lt, item[0], item[1], item[2])
                    _run(Ls, h_s, item[1], item[2])
                    if "t" not in cap or "s" not in cap:
                        raise RuntimeError(f"drift: input capture missed for {prefix}{first} (got {sorted(cap)}): a layer ran without its hooks")
                    xt, xs = cap["t"], (cap["s"] if drift else cap["t"])  # drift off: the teacher's inputs (control)
                    if Sss is None:
                        Sss = torch.zeros(xs.shape[1], xs.shape[1], device=xs.device)
                        Sts = torch.zeros_like(Sss)
                    Sss.addmm_(xs.t(), xs)
                    Sts.addmm_(xt.t(), xs)
                    d = None
                    if not drift:
                        pass
                    elif residual and kind == "o":
                        d = (item[0] - h_s).reshape(-1, item[0].shape[-1]).float()
                    elif res_mod:
                        d = cap["rt"] - cap["rs"]
                    if d is not None:
                        if Sds is None:
                            Sds = torch.zeros(d.shape[1], xs.shape[1], device=xs.device)
                        Sds.addmm_(d.t(), xs)
                    cap.clear()
            finally:
                for h_ in hk:
                    h_.remove()
            H = Sss.clone()
            dead = torch.diag(H) == 0
            H[dead, dead] = 1.0
            H += torch.eye(H.shape[0], device=H.device) * (damp * torch.diag(H).mean())
            Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))
            perm = torch.argsort(torch.diag(H), descending=True) if actorder else None
            if perm is not None:
                U = torch.linalg.cholesky(Hinv[perm][:, perm], upper=True)
            else:
                U = torch.linalg.cholesky(Hinv, upper=True)
            # W* = W S_tx^ S_x^x^^-1 (+ S_dx^ S^-1 for the residual writers); drift off: the plain target W (with the
            # damped inverse, W S S_damped^-1 would shrink the target: a ridge effect, not the control)
            # the target's inverse: damping RELATIVE TO EACH DIAGONAL (1e-3), not to the diagonal mean: the mean is set by a
            # few massive-activation channels, so a mean-relative ridge shrinks every normal channel's target towards 0
            # (t26a8 first probe: drift r 1.0374 -> 1.2454)
            # ... and the ridge pulls toward W, not toward 0: W* = argmin E|W x - W' x^|^2 + lam |(W' - W) D^1/2|^2
            # = W + W (S_xx^ - S_x^x^) (S_x^x^ + lam D)^-1, D = diag(S_x^x^). A direction the samples barely span keeps W
            # (a plain inverse blew layer-2 q_proj codes past int16 with 1e-3 damping)
            if drift:
                Hd = Sss.clone()
                Hd[dead, dead] = 1.0
                Hd += torch.diag(torch.diag(Hd) * float(__import__("os").environ.get("SEP_DRIFT_TDAMP", "1.0")))
                Hdinv = torch.cholesky_inverse(torch.linalg.cholesky(Hd))
                Wmap = torch.eye(Sss.shape[0], device=Sss.device) + (Sts - Sss) @ Hdinv
            else:
                Hdinv = Wmap = None
            stats["groups"] += 1
            for n in names:
                W = tp[n].to(H.device).float()
                Wt = W @ Wmap if Wmap is not None else W.clone()
                if Sds is not None and n == names[0] and Sds.shape[0] == W.shape[0]:
                    Wt = Wt + Sds @ Hdinv
                    stats["res"] += 1
                if drift and not (float((Wt - W).abs().amax()) <= float(__import__("os").environ.get("SEP_DRIFT_GUARD", "2.0")) * float(W.abs().amax())):  # never a blown-up (or non-finite) target
                    stats["kept_w"] = stats.get("kept_w", 0) + 1
                    Wt = W.clone()
                A = sep.row_steps(pl, n, alpha).to(H.device)
                B = pl.b[n].to(H.device).float()
                if perm is not None:
                    P2p = fb_e8(Wt[:, perm][None], U[None], A[None], B[perm][None], block=block)[0]
                    P2 = torch.empty_like(P2p)
                    P2[:, perm] = P2p
                else:
                    P2 = fb_e8(Wt[None], U[None], A[None], B[None], block=block)[0]
                W0 = (P2 * 0.5 * A[:, None]) * B[None, :]
                t = torch.ones(W.shape[0], device=H.device)
                gc = torch.ones(W.shape[1], device=H.device)
                if rescale:
                    Hm = Sss.clone()  # the plain metric (the damped one weighs every direction by the outlier mean)
                    Hm[dead, dead] = 1.0
                    t, gc = _rescale(W0, Wt, Hm)
                    del Hm
                    t = t.clamp(0.5, 2.0)
                    gc = gc.clamp(0.5, 2.0)
                    # as stored: bf16 row and column steps
                    W0 = (P2 * 0.5 * (A * t).to(torch.bfloat16).float()[:, None]) * (B * gc).to(torch.bfloat16).float()[None, :]
                ps[n].data.copy_(W0.to(ps[n].dtype))
                out[n] = dict(p2=sep.to_d16(P2, n), t=t.cpu(), g=gc.cpu())
                del W, Wt, W0, P2
            del Sss, Sts, Sds, H, Hinv, U, Wmap, Hdinv
        for k in range(len(cache)):  # both streams one layer on
            cache[k][0] = _run(Lt, cache[k][0], cache[k][1], cache[k][2])
            hs[k] = _run(Ls, hs[k], cache[k][1], cache[k][2])
    log(f"sep drift re-round: {stats['groups']} groups ({stats['res']} residual targets, {stats.get('kept_w', 0)} blown targets kept W), {len(samples)} samples, "
        f"drift {drift}, residual {residual and drift}, rescale {rescale}, actorder {actorder}, damp {damp:g} ({time.time() - t_all:.0f} s)")
    return out
