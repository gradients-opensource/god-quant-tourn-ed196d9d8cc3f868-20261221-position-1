from __future__ import annotations
import math
import os
import time
import torch

def mode() -> int:
    v = os.environ.get('SEP_GQ', '0').strip()
    return int(v) if v in ('1', '2') else 0

def gq_tokens() -> int:
    return int(os.environ.get('SEP_GQ_TOKENS', '131072'))

def collect(model, batches: list, groups: dict, log=print) -> dict:
    import torch.nn.functional as F
    from quantkit_r3.heads import logits as head_logits
    t0 = time.time()
    mods = dict(model.named_modules())
    member = {}
    for own, g in groups.items():
        for n in g.names:
            if n.startswith('model.layers.') and n[:-len('.weight')] in mods:
                member[n] = g
    num, den, ssum, cnt = ({}, {}, {}, {})
    seen, cur, hooks = ({}, {}, [])

    def pre(n):
        g = member[n]

        def hook(mod, inp):
            x0 = inp[0]
            got = seen.get(id(x0))
            if got is not None and got[0] is x0:
                cur[n] = got[1]
                return
            x = x0.detach().reshape(-1, x0.shape[-1])
            keep = cur['keepf'].reshape(-1)
            xu = x.to(g.U.device).float() * keep.to(g.U.device).float()[:, None]
            s = (xu @ g.U.t()).pow(2).sum(1)
            s = s.to(x0.device)
            seen[id(x0)] = (x0, s)
            cur[n] = s
        return hook

    def post(n):

        def fh(mod, inp, out):
            s = cur[n]
            ssum[n] = ssum.get(n, 0.0) + float(s.sum())
            cnt[n] = cnt.get(n, 0) + int(cur['keepf'].sum())

            def gh(gr):
                g2 = gr.detach().reshape(-1, gr.shape[-1]).float().pow(2)
                num[n] = num.get(n, 0) + torch.mv(g2.t(), s.float())
                den[n] = den.get(n, 0) + g2.sum(0)
            out.register_hook(gh)
        return fh
    for n in member:
        m = mods[n[:-len('.weight')]]
        hooks.append(m.register_forward_pre_hook(pre(n)))
        hooks.append(m.register_forward_hook(post(n)))
    for p in model.parameters():
        p.requires_grad_(False)
    e = model.get_input_embeddings().weight
    e.requires_grad_(True)
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        for ids, lab, att in batches:
            seen.clear()
            cur.clear()
            cur['keepf'] = att.reshape(-1, 1)
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
            tgt = lab[:, 1:]
            pos = tgt != -100
            logits = head_logits(model, h[pos])
            F.cross_entropy(logits, tgt[pos], reduction='sum').backward()
            e.grad = None
            del h, logits
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
        for hk in hooks:
            hk.remove()
        e.requires_grad_(False)
        seen.clear()
        cur.clear()
    out = {n: (num[n], den[n], ssum[n], cnt[n]) for n in member if n in num}
    log(f'sep GQ pass: {len(out)} matrices, {sum((int(b[2].sum()) for b in batches))} tokens, {time.time() - t0:.0f} s')
    return out

def kappas(st: dict, md: int, shrink: float | None=None, pw: float | None=None, lo: float=0.001, hi: float=1000.0) -> dict:
    shrink = float(os.environ.get('SEP_GQ_SHRINK', '1')) if shrink is None else shrink
    pw = float(os.environ.get('SEP_GQ_POW', '1')) if pw is None else pw
    out = {}
    for n, (nu, de, ss, T) in st.items():
        nu, de = (nu.double(), de.double())
        sbar = max(ss / max(T, 1), 1e-300)
        km = float(nu.sum()) / max(float(de.sum()) * sbar, 1e-300)
        if md == 2:
            dbar = float(de.mean())
            k = (nu + shrink * dbar * km * sbar) / ((de + shrink * dbar) * sbar)
        else:
            k = torch.full_like(de, km)
        out[n] = k.clamp(lo, hi).pow(pw).float()
    return out

def _type(n: str) -> str:
    return n.split('.')[-2]

def summary(kap: dict) -> str:
    by = {}
    for n, k in kap.items():
        by.setdefault(_type(n), []).append(k.double().log().mean().item())
    allm = sum((sum(v) for v in by.values())) / max(1, sum((len(v) for v in by.values())))
    parts = []
    for t, v in by.items():
        m = sum(v) / len(v)
        parts.append(f'{t} kappa {math.exp(m):.3g} ({-0.5 * (m - allm) / math.log(2):+.2f} b/p)')
    return '; '.join(parts)

def apply(G: dict, kap: dict, log=print) -> dict:
    out = dict(G)
    for n, k in kap.items():
        if n in out and torch.is_tensor(out[n]) and (out[n].shape == k.shape):
            out[n] = out[n] * k.to(out[n].device, out[n].dtype)
    log('sep GQ kappa by type (geo mean; bit shift vs the mean): ' + summary(kap))
    return out

def run(model, examples, sb: int, dev, groups: dict, G: dict, log=print) -> tuple:
    import random
    from quantkit_r3.qat import batches as _batches, collate
    t0 = time.time()
    md = mode()
    try:
        bs, got = ([], 0)
        for b in _batches(examples, sb, random.Random(1)):
            if got >= gq_tokens():
                break
            bs.append(collate(examples, b, dev))
            got += int(bs[-1][2].sum())
        st = collect(model, bs, groups, log=log)
        del bs
        G2 = apply(G, kappas(st, md), log=log)
        log(f"sep GQ (mode {md}, pow {os.environ.get('SEP_GQ_POW', '1')}): row sensitivities of {len(st)} matrices rescaled in {time.time() - t0:.0f} s")
        return (G2, time.time() - t0)
    except Exception as ex:
        log(f'sep GQ failed ({type(ex).__name__}: {ex}); stock sensitivities')
        return (G, time.time() - t0)
