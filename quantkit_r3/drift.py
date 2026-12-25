from __future__ import annotations
import os
import time
import torch
from quantkit_r3.bf16 import bf16_round

class DriftAbort(RuntimeError):
    pass

def bucket(samples: list, batch_tokens: int) -> list:
    if batch_tokens <= 0:
        return list(samples)
    by_len: dict = {}
    for x in samples:
        by_len.setdefault(int(x.shape[-1]), []).append(x.reshape(1, -1))
    out = []
    for L in sorted(by_len):
        per = max(1, batch_tokens // max(1, L))
        xs = by_len[L]
        for k in range(0, len(xs), per):
            out.append(torch.cat(xs[k:k + per], 0))
    return out

def estimate_need(teacher, tp: dict, pl, samples: list) -> dict:
    cfg = teacher.config
    hid = int(cfg.hidden_size)
    inter = int(getattr(cfg, 'intermediate_size', 4 * hid) or 4 * hid)
    es = next(teacher.parameters()).element_size()
    n_tok = sum((int(x.numel()) for x in samples))
    bt = max((int(x.numel()) for x in samples), default=0)
    i_max, oi_max = (hid, hid * hid)
    for g in pl.groups.values():
        for n in g.names:
            if n in tp and tp[n].dim() == 2:
                o, i = tp[n].shape
                i_max, oi_max = (max(i_max, int(i)), max(oi_max, int(o) * int(i)))
    cache = 2 * n_tok * hid * es
    act = int(1.5 * bt * ((8 * hid + 4 * inter) * es + 2 * i_max * 4 + 4 * hid * 4))
    gram = 6 * i_max * i_max * 4 + 8 * oi_max * 4
    return dict(cache=cache, act=act, gram=gram, tokens=n_tok, batch=bt, i_max=i_max)

def place(need: dict, free_dev, free_aux=None, headroom: float=2 * 2 ** 30, cache: str='auto', gram: str='auto') -> dict:
    gb = lambda x: x / 2 ** 30
    want_aux = gram == 'aux' or (gram == 'auto' and free_aux is not None)
    tries = []
    for on_aux in [True, False] if want_aux and gram != 'dev' else [False]:
        if on_aux and free_aux is None:
            continue
        for host_cache in {'gpu': [False], 'cpu': [True]}.get(cache, [False, True]):
            dev_need = need['act'] + (0 if host_cache else need['cache']) + (0 if on_aux else need['gram']) + headroom
            aux_need = need['gram'] + headroom if on_aux else 0
            ok = (free_dev is None or dev_need <= free_dev) and (not on_aux or aux_need <= free_aux)
            tries.append(f"{('aux' if on_aux else 'dev')}/{('host' if host_cache else 'gpu')} cache: {gb(dev_need):.1f}" + (f' + {gb(aux_need):.1f}' if on_aux else '') + ' GiB')
            if ok:
                return dict(gram_aux=on_aux, host_cache=host_cache, dev_need=dev_need, aux_need=aux_need, tried=tries)
    raise DriftAbort('not enough GPU memory: needs ' + '; '.join(tries) + f"; free {('?' if free_dev is None else f'{gb(free_dev):.1f}')} GiB" + (f' (+ {gb(free_aux):.1f} GiB on the second GPU)' if free_aux is not None else ''))

def write_codes(student, pl, alpha: float, codes: dict) -> None:
    from quantkit_r3 import sep
    ps = dict(student.named_parameters())
    for n, p2 in codes.items():
        P2 = p2.to(ps[n].device).float()
        A = sep.row_steps(pl, n, alpha).to(P2.device)
        B = pl.b[n].to(P2.device).float()
        ps[n].data.copy_((P2 * 0.5 * A[:, None] * B[None, :]).to(ps[n].dtype))

def _layer_kwargs(teacher, samples, layers, cache_dev=None):
    from quantkit_r3.gptq import _Stop
    dev = next(teacher.parameters()).device
    cache = []

    def catch(module, args, kwargs):
        h = args[0] if args else kwargs.pop('hidden_states')
        cache.append([h if cache_dev is None else h.to(cache_dev), args[1:], {k: v for k, v in kwargs.items() if k != 'hidden_states'}])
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

def _first_inputs(student, samples, layers_s, cache_dev=None):
    from quantkit_r3.gptq import _Stop
    dev = next(student.parameters()).device
    hs = []

    def catch(module, args, kwargs):
        h = args[0] if args else kwargs['hidden_states']
        hs.append(h if cache_dev is None else h.to(cache_dev))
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
def _rescale(W0: torch.Tensor, Wt: torch.Tensor, H: torch.Tensor, iters: int=2):
    o, i = W0.shape
    t = torch.ones(o, device=W0.device)
    g = torch.ones(i, device=W0.device)
    eye = torch.eye(i, device=W0.device)
    for _ in range(iters):
        A = W0 * t[:, None]
        M = A.t() @ A * H
        rhs = (A.t() @ Wt * H).sum(1)
        M += eye * (1e-06 * torch.diag(M).mean().clamp_min(1e-30))
        g = torch.linalg.solve(M, rhs)
        B = W0 * g[None, :]
        BH = B @ H
        t = (Wt * BH).sum(1) / (B * BH).sum(1).clamp_min(1e-30)
    return (t, g)

@torch.no_grad()
def drift_reround(student, teacher, tp: dict, pl, alpha: float, samples: list, residual: bool=True, drift: bool=True, rescale: bool=False, actorder: bool=False, damp: float=0.01, block: int=64, log=print, batch_tokens: int=0, cache_dev=None, gram_dev=None, codes_dev=None, deadline: float | None=None) -> dict:
    from quantkit_r3 import sep
    from quantkit_r3.gptq import _Stop, _decoder_layers
    from quantkit_r3.sep_triton import fb_e8
    t_all = time.time()
    if deadline is not None and t_all >= deadline:
        raise DriftAbort('time cap: no time left')
    samples = bucket(samples, batch_tokens)
    layers_t, path = _decoder_layers(teacher)
    layers_s, _ = _decoder_layers(student)
    mdev = next(student.parameters()).device
    cache = _layer_kwargs(teacher, samples, layers_t, cache_dev)
    hs = _first_inputs(student, samples, layers_s, cache_dev)
    on = (lambda x: x) if cache_dev is None else lambda x: x.to(mdev, non_blocking=True)
    back = (lambda x: x) if cache_dev is None else lambda x: x.to(cache_dev)
    ps = dict(student.named_parameters())
    out = {}
    stats = dict(groups=0, res=0)
    tm = dict(fwd=0.0, solve=0.0, round=0.0)
    t_l0 = time.time()
    n_l = len(layers_t)
    for li in range(n_l):
        Lt, Ls = (layers_t[li], layers_s[li])
        prefix = f'{path}.{li}.'
        owners = []
        for n, m in Lt.named_modules():
            w = prefix + n + '.weight'
            if isinstance(m, torch.nn.Linear) and w in pl.owner and pl.owner[w]:
                own = pl.owner[w]
                if own not in owners:
                    owners.append(own)
        for own in owners:
            g = pl.groups[own]
            names = [n for n in g.names if n not in sep.ROW_KEEP and n not in sep.POST_ROT]
            if not names:
                continue
            t_g = time.time()
            first = names[0][len(prefix):-len('.weight')]
            mt, ms = (Lt.get_submodule(first), Ls.get_submodule(first))
            kind = 'o' if first.endswith('o_proj') else 'down' if first.endswith('down_proj') else ''
            res_mod = None
            if residual and kind == 'down' and hasattr(Lt, 'post_attention_layernorm'):
                res_mod = 'post_attention_layernorm'
            Sss = Sts = Sds = None
            cap = {}

            def grab(key, stop=False):

                def hook(module, inp):
                    cap[key] = inp[0].reshape(-1, inp[0].shape[-1]).float()
                    if stop:
                        raise _Stop
                return hook
            hk = [mt.register_forward_pre_hook(grab('t', stop=True)), ms.register_forward_pre_hook(grab('s'))]
            if res_mod:
                hk += [Lt.get_submodule(res_mod).register_forward_pre_hook(grab('rt')), Ls.get_submodule(res_mod).register_forward_pre_hook(grab('rs'))]
            try:
                for item, h_s in zip(cache, hs):
                    cap.clear()
                    h_t = on(item[0])
                    try:
                        _run(Lt, h_t, item[1], item[2])
                    except _Stop:
                        pass
                    _run(Ls, on(h_s), item[1], item[2])
                    xt, xs = (cap['t'], cap['s'] if drift else cap['t'])
                    gd = xs.device if gram_dev is None else gram_dev
                    xt, xs = (xt.to(gd), xs.to(gd))
                    if Sss is None:
                        Sss = torch.zeros(xs.shape[1], xs.shape[1], device=gd)
                        Sts = torch.zeros_like(Sss)
                    Sss.addmm_(xs.t(), xs)
                    Sts.addmm_(xt.t(), xs)
                    d = None
                    if not drift:
                        pass
                    elif residual and kind == 'o':
                        d = (h_t - on(h_s)).reshape(-1, h_t.shape[-1]).float().to(gd)
                    elif res_mod:
                        d = (cap['rt'] - cap['rs']).to(gd)
                    if d is not None:
                        if Sds is None:
                            Sds = torch.zeros(d.shape[1], xs.shape[1], device=gd)
                        Sds.addmm_(d.t(), xs)
                    del xt, xs, d, h_t
                    cap.clear()
            finally:
                for h_ in hk:
                    h_.remove()
            t_s = time.time()
            tm['fwd'] += t_s - t_g
            dead = torch.diag(Sss) == 0
            H = Sss.clone()
            H[dead, dead] = 1.0
            H.diagonal().add_(damp * torch.diag(H).mean())
            perm = torch.argsort(torch.diag(H), descending=True) if actorder else None
            Hinv = torch.linalg.cholesky(H)
            del H
            Hinv = torch.cholesky_inverse(Hinv)
            if perm is not None:
                U = torch.linalg.cholesky(Hinv[perm][:, perm], upper=True)
            else:
                U = torch.linalg.cholesky(Hinv, upper=True)
            del Hinv
            SdH = None
            if drift:
                Hd = Sss.clone()
                Hd[dead, dead] = 1.0
                Hd.diagonal().add_(Hd.diagonal() * float(os.environ.get('SEP_DRIFT_TDAMP', '1.0')))
                Hdinv = torch.linalg.cholesky(Hd)
                del Hd
                Hdinv = torch.cholesky_inverse(Hdinv)
                Sts.sub_(Sss)
                Wmap = Sts @ Hdinv
                del Sts
                Wmap.diagonal().add_(1.0)
                if Sds is not None:
                    SdH = Sds @ Hdinv
                del Hdinv, Sds
            else:
                Wmap = None
                del Sts, Sds
            if not rescale:
                del Sss
            t_r = time.time()
            tm['solve'] += t_r - t_s
            stats['groups'] += 1
            for n in names:
                W = tp[n].to(U.device).float()
                Wt = W @ Wmap if Wmap is not None else W.clone()
                if SdH is not None and n == names[0] and (SdH.shape[0] == W.shape[0]):
                    Wt.add_(SdH)
                    stats['res'] += 1
                if drift and (not float((Wt - W).abs().amax()) <= float(os.environ.get('SEP_DRIFT_GUARD', '2.0')) * float(W.abs().amax())):
                    stats['kept_w'] = stats.get('kept_w', 0) + 1
                    Wt = W.clone()
                A = sep.row_steps(pl, n, alpha).to(U.device)
                B = pl.b[n].to(U.device).float()
                if perm is not None:
                    P2p = sep.fb_named(Wt[:, perm][None], U[None], A[None], B[perm][None], block, [[(n, Wt.shape[0])]])[0]
                    P2 = torch.empty_like(P2p)
                    P2[:, perm] = P2p
                    del P2p
                else:
                    P2 = sep.fb_named(Wt[None], U[None], A[None], B[None], block, [[(n, Wt.shape[0])]])[0]
                W0 = P2 * 0.5 * A[:, None] * B[None, :]
                t = torch.ones(W.shape[0], device=U.device)
                gc = torch.ones(W.shape[1], device=U.device)
                if rescale:
                    Hm = Sss.clone()
                    Hm[dead, dead] = 1.0
                    t, gc = _rescale(W0, Wt, Hm)
                    del Hm
                    t = t.clamp(0.5, 2.0)
                    gc = gc.clamp(0.5, 2.0)
                    W0 = P2 * 0.5 * bf16_round(A * t)[:, None] * bf16_round(B * gc)[None, :]
                ps[n].data.copy_(W0.to(ps[n].dtype))
                p2 = sep.to_d16(P2, n)
                out[n] = dict(p2=p2 if codes_dev is None else p2.to(codes_dev), t=t.cpu(), g=gc.cpu())
                del W, Wt, W0, P2, p2
            if rescale:
                del Sss
            del U, Wmap, SdH
            tm['round'] += time.time() - t_r
        t_a = time.time()
        for k in range(len(cache)):
            cache[k][0] = back(_run(Lt, on(cache[k][0]), cache[k][1], cache[k][2]))
            hs[k] = back(_run(Ls, on(hs[k]), cache[k][1], cache[k][2]))
        tm['fwd'] += time.time() - t_a
        if deadline is not None:
            now = time.time()
            proj = t_l0 - t_all + (now - t_l0) * n_l / (li + 1)
            if t_all + proj > deadline or now > deadline:
                raise DriftAbort(f'time cap: projected {proj:.0f} s after {li + 1} of {n_l} layers ({now - t_all:.0f} s so far), cap {deadline - t_all:.0f} s left at the start')
    log(f"sep drift re-round: {stats['groups']} groups ({stats['res']} residual targets, {stats.get('kept_w', 0)} blown targets kept W), {len(samples)} batches, drift {drift}, residual {residual and drift}, rescale {rescale}, actorder {actorder}, damp {damp:g} ({time.time() - t_all:.0f} s: caches {t_l0 - t_all:.0f}, forwards {tm['fwd']:.0f}, solves {tm['solve']:.0f}, rounding {tm['round']:.0f})")
    return out
