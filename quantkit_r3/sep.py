import math
import os
import time
from dataclasses import dataclass, field
import torch
from quantkit_r3 import timeline
from quantkit_r3.quant import bf16_round_ste
_PAD_MULT = max(1, int(os.environ.get('SN56_PAD_MULT', '8')))
from quantkit_r3.bf16 import bf16_round, bf16_round_ste
DAMP = 0.01
ROW_TAU = 0.75
MULT_LIMIT = (math.exp(-0.2), math.exp(0.2))
CODE_PMAX = float(os.environ.get('SEP_CODE_PMAX', '10000'))
D_MAX = 32767

@dataclass
class Group:
    names: list
    rows: list
    U: torch.Tensor
    X: torch.Tensor
    tokens: int

@dataclass
class Plan:
    groups: dict = field(default_factory=dict)
    a: dict = field(default_factory=dict)
    b: dict = field(default_factory=dict)
    owner: dict = field(default_factory=dict)
    cap: dict = field(default_factory=dict)
    floor: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)
UNTIED_TAU = 1.5

def _untied_cap(W: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    rms, top = ([], [])
    for i in range(0, W.shape[0], 8192):
        x = W[i:i + 8192].float() / b[None, :]
        rms.append(x.pow(2).mean(1).sqrt())
        top.append(x.abs().amax(1))
    rms, top = (torch.cat(rms), torch.cat(top))
    cap = tau * rms
    if tau > ROW_TAU:
        cap = torch.minimum(cap, top / 1.4)
    return cap.clamp_min(1e-12)

def _inverse_factor(H: torch.Tensor, damp: float=DAMP) -> torch.Tensor:
    damp = float(os.environ.get('SEP_GRAM_DAMP', damp))
    H = H.double() if os.environ.get('SEP_FACTOR_F64') == '1' else H.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    H += torch.eye(H.shape[0], device=H.device, dtype=H.dtype) * (damp * torch.diag(H).mean())
    L = torch.linalg.cholesky(H)
    return torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True).float()

@torch.no_grad()
def collect_grams(model, samples: list, names: set, log=print, tf32: bool=True) -> dict:
    from quantkit_r3.gptq import _Stop, _decoder_layers
    layers, path = _decoder_layers(model)
    dev = next(model.parameters()).device
    cache = []

    def catch(module, args, kwargs):
        h = args[0] if args else kwargs.pop('hidden_states')
        cache.append([h, args[1:], {k: v for k, v in kwargs.items() if k != 'hidden_states'}])
        raise _Stop
    hd = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    for s in samples:
        try:
            model(input_ids=s.to(dev), use_cache=False)
        except _Stop:
            pass
    hd.remove()
    tokens = sum((int(s.numel()) for s in samples))
    out = {}
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        for li, layer in enumerate(layers):
            prefix = f'{path}.{li}.'
            lin = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear) and prefix + n + '.weight' in names}
            owner_of, hess, seen = ({}, {}, {})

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
                out[key] = Group([prefix + m + '.weight' for m in ms], [lin[m].weight.shape[0] for m in ms], _inverse_factor(H), torch.diag(H).clone(), tokens)
                del H
            hess.clear()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    del cache
    log(f'sep stats: Grams of {len(out)} groups from {tokens} tokens')
    return out

def collect_sensitivity(model, batches: list, names: list, log=print) -> tuple:
    import torch.nn.functional as F
    from quantkit_r3.heads import logits as head_logits
    G, mods, hooks, xh = ({}, dict(model.named_modules()), [], {})

    def make(n):

        def fh(mod, inp, out):
            if n == 'lm_head.weight':
                x = inp[0].detach().float()
                xh['X'] = xh.get('X', 0) + x.pow(2).reshape(-1, x.shape[-1]).sum(0)
            out.register_hook(lambda g: G.__setitem__(n, G.get(n, 0) + g.float().pow(2).reshape(-1, g.shape[-1]).sum(0)))
        return fh
    for n in names:
        hooks.append(mods[n[:-len('.weight')]].register_forward_hook(make(n)))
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
            logits = head_logits(model, h[pos])
            loss = F.cross_entropy(logits, tgt[pos], reduction='sum')
            loss.backward()
            tokens += int(att.sum())
            e.grad = None
            del h, logits, loss
    finally:
        for h in hooks:
            h.remove()
        e.requires_grad_(False)
    return (G, xh.get('X'), tokens)

def damp_clip_factor(X: torch.Tensor, own: str='', log=print):
    C = float(os.environ.get('SEP_DAMP_CLIP', '0') or 0)
    if C <= 0 or X is None:
        return None
    damp = float(os.environ.get('SEP_GRAM_DAMP', DAMP))
    x = X.double().clone()
    dead = x == 0
    x[dead] = 1.0
    lam = damp * x.mean()
    lam2 = damp * x.clamp(max=C * float(x.median())).mean()
    ratio = float(lam / lam2.clamp_min(1e-300))
    if ratio < float(os.environ.get('SEP_DAMP_CLIP_MIN', '2')):
        return None
    f = ((x + lam) / (x + lam2)).sqrt()
    f[dead] = 1.0
    log(f"sep damp clip {own}: lam/lam' {ratio:.1f}, column steps x{float(f.median()):.2f} median (x{float(f.min()):.2f}..x{float(f.max()):.2f}), {int((x > C * x.median()).sum())} clipped inputs")
    return f.float()

def make_plan(model, groups: dict, G: dict, g_tokens: int, x_head, embed_name: str | None, log=print, untied_embed: str | None=None) -> Plan:
    pl = Plan(groups=groups)
    norm = lambda v, t: (v.float() / t + DAMP * (v.float() / t).mean()).rsqrt()
    for own, g in groups.items():
        T = g.tokens
        bcol = torch.diag(g.U) * math.sqrt(T)
        f = damp_clip_factor(g.X, own, log)
        if f is not None:
            bcol = bcol * f.to(bcol.device)
        bcol = bcol.to(torch.bfloat16).float()
        for n in g.names:
            pl.a[n] = norm(G[n], g_tokens)
            pl.b[n] = bcol
            pl.owner[n] = own
            if n == HEAD and os.environ.get('SEP_HEAD_CAP', '1') == '1':
                W = model.get_parameter(n).detach().float()
                tau_h = float(os.environ.get('SEP_HEAD_TAU', str(ROW_TAU)))
                pl.cap[n] = _untied_cap(W, bcol.to(W.device), tau_h)
                del W
    if untied_embed is not None and untied_embed + EMB_ROWS in G:
        r, c = (G[untied_embed + EMB_ROWS], G[untied_embed + EMB_COLS])
        W = model.get_parameter(untied_embed).detach().float()
        a = norm(r, g_tokens)
        b = norm(c, float(r.sum().clamp_min(1e-30))).to(torch.bfloat16).float()
        pl.a[untied_embed], pl.b[untied_embed], pl.owner[untied_embed] = (a, b, None)
        tau_e = float(os.environ.get('SEP_EMB_TAU', str(ROW_TAU)))
        pl.cap[untied_embed] = _untied_cap(W, b.to(W.device), tau_e)
        del W
    if embed_name is not None and 'lm_head.weight' in G and (x_head is not None):
        W = model.get_parameter(embed_name).detach().float()
        a = norm(G['lm_head.weight'], g_tokens)
        b = norm(x_head, g_tokens).to(torch.bfloat16).float()
        pl.a[embed_name], pl.b[embed_name], pl.owner[embed_name] = (a, b, None)
        pl.cap[embed_name] = ROW_TAU * (W / b[None, :]).pow(2).mean(1).sqrt().clamp_min(1e-12)
    set_floors(model, pl, log=log)
    log(f'sep plan: {len(pl.a)} coded matrices ({sum((1 for n in pl.owner if pl.owner[n]))} with error feedback)')
    return pl

@torch.no_grad()
def set_floors(model, pl: Plan, pmax: float | None=None, log=print) -> None:
    pmax = pmax or CODE_PMAX
    for n in pl.a:
        W = model.get_parameter(n).detach()
        b = pl.b[n].to(W.device).float()
        f = torch.cat([(W[i:i + 8192].float().abs() / b[None, :]).amax(1) for i in range(0, W.shape[0], 8192)]) / pmax
        pl.floor[n] = f.to(pl.a[n].device)

def to_d16(P2: torch.Tensor, name: str='') -> torch.Tensor:
    m = float(P2.abs().max()) if P2.numel() else 0.0
    if m > D_MAX:
        raise ValueError(f'sep: {name} |2P| {m:.0f} beyond int16 (row step floors: SEP_CODE_PMAX)')
    return P2.to(torch.int16)

def code_bits(P2: torch.Tensor) -> float:
    from quantkit_r3.e8 import PARITY_SAVING
    _, c = torch.unique(P2.to(torch.int32), return_counts=True)
    p = c.double() / c.sum()
    return float(-(p * p.log2()).sum() * c.sum()) - PARITY_SAVING * P2.numel() / 8

def code_bits_t(P2: torch.Tensor) -> torch.Tensor:
    from quantkit_r3.e8 import PARITY_SAVING
    c = torch.bincount(P2.reshape(-1).to(torch.int32) + 32768, minlength=65536).double()
    p = c / c.sum()
    h = torch.where(p > 0, -p * torch.log2(p.clamp_min(1e-300)), torch.zeros_like(p)).sum() * c.sum()
    return h - PARITY_SAVING * P2.numel() / 8
SCALAR: dict = {}

def scalar_bits(P2: torch.Tensor) -> float:
    _, c = torch.unique(P2.to(torch.int32), return_counts=True)
    p = c.double() / c.sum()
    return float(-(p * p.log2()).sum() * c.sum())

def scalar_bits_t(P2: torch.Tensor) -> torch.Tensor:
    c = torch.bincount(P2.reshape(-1).to(torch.int32) + 32768, minlength=65536).double()
    p = c / c.sum()
    return torch.where(p > 0, -p * torch.log2(p.clamp_min(1e-300)), torch.zeros_like(p)).sum() * c.sum()

def kind_bits(n: str, P2: torch.Tensor) -> float:
    return scalar_bits(P2) * SCALAR[n]['k'] if n in SCALAR else code_bits(P2)

def kind_bits_t(n: str, P2: torch.Tensor) -> torch.Tensor:
    return scalar_bits_t(P2) * SCALAR[n]['k'] if n in SCALAR else code_bits_t(P2)

def sc_stack(members: list, device):
    if not SCALAR or not any((n in SCALAR for ms in members for n, _ in ms)):
        return None
    return torch.stack([torch.cat([torch.full((int(r),), 1.0 if n in SCALAR else 0.0) for n, r in ms]) for ms in members]).to(device)

def sc_tables(P2: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    from quantkit_r3.sep_triton import SC_MAX_I, SC_NT_I
    out = []
    for bi in range(P2.shape[0]):
        L = (P2[bi][sc[bi] > 0] * 0.5).round().long().clamp(-SC_MAX_I, SC_MAX_I) + SC_MAX_I
        c = torch.bincount(L.reshape(-1), minlength=SC_NT_I).double() + 0.5
        out.append((-torch.log2(c / c.sum())).float())
    return torch.stack(out).to(P2.device)

def lowrate_lam() -> float:
    return float(os.environ.get('SEP_LOWRATE_LAM', '0'))

def fb_named(W, U, A, B, block: int, members: list, wt=None, wout=None, err=None) -> torch.Tensor:
    from quantkit_r3.sep_triton import fb_e8
    dev = (wt if wt is not None else W).device
    if any((int(r) % 8 for ms in members for _, r in ms[:-1])):
        raise ValueError(f'sep: a matrix with rows not a multiple of 8 must be the last of its stack: {members}')
    sc = sc_stack(members, dev)
    if sc is None:
        return fb_e8(W, U, A, B, block=block, wt=wt, wout=wout, err=err)
    lam = lowrate_lam()
    if lam <= 0:
        return fb_e8(W, U, A, B, block=block, wt=wt, wout=wout, sc=sc, err=err)
    P2 = fb_e8(W, U, A, B, block=block, wt=None if wt is None else wt.clone(), sc=sc)
    return fb_e8(W, U, A, B, block=block, wt=wt, wout=wout, sc=sc, rt=sc_tables(P2, sc), lam=lam, err=err)

def _scalar_plain(X: torch.Tensor) -> torch.Tensor:
    from quantkit_r3.sep_triton import sc_round
    q = sc_round(X)
    lam = lowrate_lam()
    if lam > 0:
        q = sc_round(X, sc_tables(2.0 * q[None], torch.ones(1, q.shape[0], device=q.device))[0], lam)
    return 2.0 * q

def sc_levels(p2: torch.Tensor, name: str=''):
    from quantkit_r3.sep_triton import SC_MAX_I
    p = p2.to(torch.int32)
    if bool((p % 2 != 0).any()) or int(p.abs().max()) > 2 * SC_MAX_I:
        raise ValueError(f'sep: {name} is not a scalar code (odd 2L or |L| > {SC_MAX_I})')
    return (p // 2).to(torch.int8).cpu().numpy()

def row_steps(pl: Plan, n: str, alpha: float) -> torch.Tensor:
    a = alpha * pl.a[n]
    if n in SCALAR:
        a = a * SCALAR[n]['c']
    if n in pl.cap:
        a = torch.minimum(a, pl.cap[n].to(a.device))
    if n in pl.floor:
        a = torch.maximum(a, pl.floor[n].to(a.device))
    return a.to(torch.bfloat16).float()
RDOQ_LAM = float(os.environ.get('SEP_RDOQ_LAM', '0'))
RDOQ_EMB = float(os.environ.get('SEP_RDOQ_EMB', '0'))
ROW_KEEP: dict = {}
POST_ROT: dict = {}

def rot_signs(n: int, seed: int) -> torch.Tensor:
    import numpy as np
    return torch.from_numpy((np.random.RandomState(seed).randint(0, 2, n) * 2 - 1).astype(np.float32))

def rot_block(n: int) -> int:
    b = 1
    while n % (2 * b) == 0 and 2 * b <= 1024:
        b *= 2
    return b

def fwht_blocks(x: torch.Tensor, bs: int) -> torch.Tensor:
    sh = x.shape
    y = x.float().reshape(-1, sh[-1] // bs, bs)
    h = 1
    while h < bs:
        y = y.reshape(y.shape[0], y.shape[1], bs // (2 * h), 2, h)
        a, b = (y[:, :, :, 0, :], y[:, :, :, 1, :])
        y = torch.stack((a + b, a - b), 3)
        h *= 2
    return (y.reshape(sh) * torch.tensor(1.0 / math.sqrt(bs), dtype=torch.float32, device=x.device)).reshape(sh)

def rot_fwd(W: torch.Tensor, seed: int, bs: int) -> torch.Tensor:
    return fwht_blocks(W.float() * rot_signs(W.shape[-1], seed).to(W.device), bs)

def rot_inv(Wt: torch.Tensor, seed: int, bs: int) -> torch.Tensor:
    return fwht_blocks(Wt.float(), bs) * rot_signs(Wt.shape[-1], seed).to(Wt.device)
PLAIN_MASK: dict = {}

def nearest_masked(X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    from quantkit_r3.e8 import nearest
    o, i = X.shape
    if o % 8:
        pad = 8 - o % 8
        return nearest_masked(torch.cat([X.float(), X.new_zeros(pad, i, dtype=torch.float32)], 0), torch.cat([mask.bool(), mask.new_zeros(pad, dtype=torch.bool)], 0))[:o]
    P2 = 2.0 * nearest(X)
    ms = mask.reshape(o // 8, 8)
    hit = ms.any(1)
    if not bool(hit.any()):
        return P2
    xs = X.reshape(o // 8, 8, i)[hit].float()
    m = ms[hit][:, :, None].expand_as(xs)
    r = torch.where(m, torch.zeros_like(xs), torch.round(xs))
    odd = torch.remainder(r.sum(1, keepdim=True), 2) != 0
    d = torch.where(m, torch.full_like(xs, -1.0), (xs - r).abs())
    k = d.argmax(1, keepdim=True)
    dk = (xs - r).gather(1, k)
    alt = r.gather(1, k) + torch.where(dk >= 0, 1.0, -1.0)
    has = (~ms[hit]).any(1)[:, None, None].expand(-1, 1, i)
    r = torch.where(odd & has, r.scatter(1, k, alt), r)
    r = torch.where(m, torch.zeros_like(r), r)
    out = P2.reshape(o // 8, 8, i)
    out[hit] = 2.0 * r
    return out.reshape(o, i)
PLAIN_FILL: dict = {}

def fill_rows(name: str, keep_frac_rows: torch.Tensor, W: torch.Tensor) -> tuple:
    keep = keep_frac_rows.clone().bool().to(W.device)
    pad = -int(keep.sum()) % 8
    if pad:
        nrm = W.float().pow(2).sum(1).masked_fill(keep, -1.0)
        keep[nrm.topk(pad).indices] = True
    fill = W[~keep].float().mean(0).to(torch.bfloat16)
    return (keep, fill)

def attach_fill(fin: dict) -> dict:
    for n, (keep, fill) in PLAIN_FILL.items():
        if n in fin:
            fin[n]['keep'], fin[n]['fill'] = (keep.cpu(), fill.cpu())
    for n, r in POST_ROT.items():
        if n in fin:
            fin[n]['rot'] = list(r)
    for n, sg in TCQ_CODES.items():
        if n in fin:
            fin[n]['tcq'] = int(sg)
    for n, km in ROW_KEEP.items():
        if n in fin:
            fin[n]['keep'], fin[n]['fill'] = (km.cpu(), torch.zeros(fin[n]['p2'].shape[1], dtype=torch.bfloat16))
    for n in SCALAR:
        if n in fin:
            fin[n]['sc'] = 1
    return fin

def decoded_of(f: dict) -> torch.Tensor:
    t = (f['p2'].float() * 0.5 * f['row'].float()[:, None] * f['col'].float()[None, :]).to(torch.bfloat16)
    if 'rot' in f:
        t = rot_inv(t, *f['rot']).to(torch.bfloat16)
    if 'keep' in f:
        t[~f['keep']] = f['fill'].to(torch.bfloat16)
    return t

def _fill(param, name) -> None:
    if name in PLAIN_FILL:
        keep, fill = PLAIN_FILL[name]
        keep = keep.to(param.device)
        param.data[~keep] = fill.to(param.device).to(param.dtype)

def _plain_codes(W, S, name=None):
    from quantkit_r3.e8 import nearest
    if name in SCALAR:
        return torch.cat([_scalar_plain(W[i:i + 8192] / S[i:i + 8192]) for i in range(0, W.shape[0], 8192)], 0)
    if name in PLAIN_FILL:
        keep = PLAIN_FILL[name][0].to(W.device)
        Wk, Sk = (W[keep], S[keep])
        out = torch.zeros(W.shape, device=W.device, dtype=torch.float32)
        out[keep] = 2.0 * torch.cat([nearest(Wk[i:i + 8192] / Sk[i:i + 8192]) for i in range(0, Wk.shape[0], 8192)], 0)
        return out
    if name in PLAIN_MASK:
        mk = PLAIN_MASK[name].to(W.device)
        return torch.cat([nearest_masked(W[i:i + 8192] / S[i:i + 8192], mk[i:i + 8192]) for i in range(0, W.shape[0], 8192)], 0)
    P2 = 2.0 * torch.cat([nearest(W[i:i + 8192] / S[i:i + 8192]) for i in range(0, W.shape[0], 8192)], 0)
    if RDOQ_EMB > 0 and W.shape[0] % 8 == 0:
        from quantkit_r3.sep_triton import rdoq_plain, rdoq_tables
        P2 = rdoq_plain(W / S, RDOQ_EMB, rdoq_tables(P2))
    return P2
TCQ_CODES: dict = {}
TCQ_MULT = [1.0]
TCQ_EST: dict = {}
TCQ_NEXT: dict = {}

def code_alpha(n: str, alpha: float) -> float:
    return alpha * TCQ_MULT[0] if n in TCQ_CODES else alpha

def kept_bits(n: str, p2: torch.Tensor) -> float:
    if n in TCQ_CODES:
        if n in TCQ_EST:
            return TCQ_EST[n]
        from quantkit_r3 import tcq
        return tcq.code_bits(p2)
    return kind_bits(n, p2)

def _tcq_ok(pl: Plan, o) -> bool:
    return not any((n in ROW_KEEP or n in SCALAR or int(r) % 8 for n, r in zip(pl.groups[o].names, pl.groups[o].rows)))

@torch.no_grad()
def round_all(model, teacher_params: dict, pl: Plan, alpha: float, block: int=int(os.environ.get('SEP_ROUND_BLOCK', '64')), keep: bool=False, tcq: dict | None=None, proxy: dict | None=None, probe: dict | None=None):
    from quantkit_r3.e8 import nearest
    if keep and tcq is None and TCQ_NEXT:
        from quantkit_r3 import sep_tcq
        cfg_t = dict(TCQ_NEXT)
        TCQ_NEXT.clear()
        got = sep_tcq.final_codes(model, teacher_params, pl, alpha, block, cfg_t)
        if got is not None:
            return got
    if tcq is not None:
        TCQ_CODES.clear()
    ps = dict(model.named_parameters())
    bits, kept = (0.0, {})
    share = {}

    def cls(n):
        return 'mlp' if '.mlp.' in n else 'attention' if '.self_attn.' in n else 'embedding'
    by_shape: dict = {}
    eff = lambda n, r: int(ROW_KEEP[n].sum()) if n in ROW_KEEP else r
    kr = lambda n, t: t[ROW_KEEP[n].to(t.device)] if n in ROW_KEEP else t
    for own, g in pl.groups.items():
        R = sum((eff(n, r) for n, r in zip(g.names, g.rows)))
        by_shape.setdefault((R, g.U.shape[0]), []).append(own)
    nb_ = 8
    if tcq is not None:
        from quantkit_r3 import tcq as _tcq
        nb_ = max(1, _tcq.BATCH)
    for shape, owners in by_shape.items():
        if tcq is not None:
            owners = [o for o in owners if _tcq_ok(pl, o)] + [o for o in owners if not _tcq_ok(pl, o)]
            n_ok = sum((1 for o in owners if _tcq_ok(pl, o)))
            starts = list(range(0, n_ok, nb_)) + list(range(n_ok, len(owners), nb_))
        else:
            starts = list(range(0, len(owners), nb_))
        for j_, k in enumerate(starts):
            batch = owners[k:starts[j_ + 1] if j_ + 1 < len(starts) else len(owners)]
            u0 = pl.groups[batch[0]].U
            cd = u0.device if u0.is_cuda else teacher_params[pl.groups[batch[0]].names[0]].device
            use_t = tcq is not None and all((_tcq_ok(pl, o) for o in batch))
            al = tcq['alpha'] if use_t else alpha
            W = torch.stack([torch.cat([kr(n, teacher_params[n].to(cd).float()) for n in pl.groups[o].names], 0) for o in batch])
            A = torch.stack([torch.cat([kr(n, row_steps(pl, n, al).to(W.device)) for n in pl.groups[o].names], 0) for o in batch]).to(W.device)
            B = torch.stack([pl.b[pl.groups[o].names[0]].float() for o in batch]).to(W.device)
            U = torch.stack([pl.groups[o].U for o in batch]).to(W.device)
            mem = [[(n, eff(n, r)) for n, r in zip(pl.groups[o].names, pl.groups[o].rows)] for o in batch]
            err = torch.zeros(A.shape, device=W.device) if proxy is not None else None
            if use_t:
                from quantkit_r3 import tcq as _tcq
                bounds = []
                for o in batch:
                    rr = [0]
                    for n, rows in zip(pl.groups[o].names, pl.groups[o].rows):
                        rr.append(rr[-1] + eff(n, rows))
                    bounds.append(rr)
                P2, e_t = _tcq.fb_tcq_rd(W, U, A, B, bounds, seg=tcq['seg'], block=block, lam=tcq.get('lam', 0.0))
                if err is not None:
                    err.add_(e_t)
                del e_t
            else:
                P2 = fb_named(W, U, A, B, block, mem, err=err)
            if RDOQ_LAM > 0 and (not use_t) and (P2.shape[1] % 8 == 0):
                from quantkit_r3.sep_triton import fb_e8_rdoq, rdoq_tables
                sc = sc_stack(mem, P2.device)
                P2r = fb_e8_rdoq(W, U, A, B, RDOQ_LAM, [rdoq_tables(P2[bi]) for bi in range(P2.shape[0])])
                P2 = P2r if sc is None else torch.where(sc[:, :, None] > 0, P2, P2r)
            for bi, o in enumerate(batch):
                r0 = 0
                for n, rows in zip(pl.groups[o].names, pl.groups[o].rows):
                    re_ = eff(n, rows)
                    p2 = P2[bi, r0:r0 + re_]
                    a_n = A[bi, r0:r0 + re_]
                    if n in ROW_KEEP:
                        km = ROW_KEEP[n].to(p2.device)
                        full = torch.zeros(rows, p2.shape[1], device=p2.device, dtype=p2.dtype)
                        full[km] = p2
                        p2 = full
                        a_n = row_steps(pl, n, alpha).to(p2.device)
                    ps[n].data.copy_((p2 * 0.5 * a_n[:, None] * B[bi][None, :]).to(ps[n].dtype))
                    if n in POST_ROT:
                        ps[n].data.copy_(rot_inv(ps[n].data, *POST_ROT[n]).to(ps[n].dtype))
                    if err is not None:
                        wr = 1.0 / kr(n, pl.a[n].to(err.device).float()).pow(2)
                        proxy[n] = float((err[bi, r0:r0 + re_] * wr).sum())
                    if use_t:
                        TCQ_CODES[n] = int(tcq['seg'])
                        from quantkit_r3 import tcq as _tcq
                        nb = _tcq.code_bits(p2)
                    else:
                        nb = kind_bits(n, p2)
                    if probe is not None and n not in SCALAR:
                        from quantkit_r3 import sep_tcq
                        probe[n] = (nb, sep_tcq.probe_submit(p2, use_t, int(probe.get('_seg', 256))))
                    bits += nb
                    share[cls(n)] = share.get(cls(n), 0.0) + nb
                    if keep:
                        kept[n] = to_d16(p2, n)
                    r0 += re_
            del W, A, B, U, P2
    for n, own in pl.owner.items():
        if own is not None:
            continue
        W = teacher_params[n].float()
        A = row_steps(pl, n, alpha).to(W.device)
        S = A[:, None] * pl.b[n].to(W.device)[None, :]
        P2 = _plain_codes(W, S, n)
        ps[n].data.copy_((P2 * 0.5 * A[:, None] * pl.b[n].to(W.device)[None, :]).to(ps[n].dtype))
        _fill(ps[n], n)
        nb = kind_bits(n, P2)
        bits += nb
        share[cls(n)] = share.get(cls(n), 0.0) + nb
        if keep:
            kept[n] = to_d16(P2, n)
        del W, S, P2
    side = sum((8 * 2 * (pl.a[n].numel() + pl.b[n].numel()) for n in pl.a))
    pl.last_share = {k: v / 8000000.0 for k, v in share.items()}
    return (bits + side, kept)

def search(measure, alpha0: float, r_aim: float, deadline: float, log=print, max_evals: int=8, tol: float=0.003):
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
        log(f'sep search {k + 1}: alpha {math.exp(x):.5g}: calibration r {r:.4f}, about {nb / 1000000.0:.1f} MB ({t_eval:.0f} s)' + (f"; {', '.join((f'{c} {v:.1f} MB' for c, v in sorted(getattr(measure, 'share', {}).items())))}" if getattr(measure, 'share', None) else ''))
        if abs(r - r_aim) <= tol:
            break
        ok = [(math.log(a), math.log(max(rr - 1.0, 1e-05))) for a, rr, _ in pts]
        y_aim = math.log(max(r_aim - 1.0, 1e-05))
        if len(ok) == 1:
            x = x + (0.3 if r < r_aim else -0.3)
            continue
        (x1, y1), (x2, y2) = sorted(ok, key=lambda p: abs(p[1] - y_aim))[:2]
        slope = (y2 - y1) / (x2 - x1) if abs(x2 - x1) > 1e-09 else 2.0
        slope = min(6.0, max(0.5, slope))
        x_new = x1 + (y_aim - y1) / slope
        if min((abs(x_new - math.log(a)) for a, _, _ in pts)) < 0.005:
            break
        x = x_new
    return pts

def pick(pts, r_aim: float, tol: float=0.003):
    ok = [p for p in pts if p[1] <= r_aim + tol]
    return min(ok, key=lambda p: p[2]) if ok else min(pts, key=lambda p: p[1])

class _StepGrad(torch.autograd.Function):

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
        need = ctx.needs_input_grad
        gb = g.reshape(-1, o).sum(0) if need[2] else None
        return (gx if need[0] else None, None, gb, gm if need[3] else None)

class _LatStepGrad(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, W, bias, m):
        y0 = torch.nn.functional.linear(x, W)
        ctx.save_for_backward(x, W, y0, m)
        return y0 if bias is None else y0 + bias

    @staticmethod
    def backward(ctx, g):
        x, W, y0, m = ctx.saved_tensors
        o, i = W.shape
        gx = g @ W
        g2 = g.reshape(-1, o)
        gr = (g2.float() * y0.reshape(-1, o).float()).sum(0)
        gc = (gx.float() * x.float()).reshape(-1, i).sum(0)
        gm = torch.cat([gr, gc]) / m
        need = ctx.needs_input_grad
        gW = (g2.t() @ x.reshape(-1, i).to(g2.dtype)).to(W.dtype) if need[1] else None
        gb = g2.sum(0) if need[2] else None
        return (gx if need[0] else None, gW, gb, gm if need[3] else None)
_E4M3_MAX, _E5M2_MAX = (448.0, 57344.0)

@torch.library.custom_op('sep::fp8_cast', mutates_args=())
def _fp8_cast(x: torch.Tensor, e5m2: bool) -> tuple[torch.Tensor, torch.Tensor]:
    dt, mx = (torch.float8_e5m2, _E5M2_MAX) if e5m2 else (torch.float8_e4m3fn, _E4M3_MAX)
    scale = x.detach().abs().amax().float().clamp_min(1e-12) / mx
    return ((x.float() / scale).to(dt), scale)

@_fp8_cast.register_fake
def _(x, e5m2):
    return (torch.empty_like(x, dtype=torch.float8_e5m2 if e5m2 else torch.float8_e4m3fn), x.new_empty((), dtype=torch.float32))

def _fp8(x: torch.Tensor, dtype, mx: float):
    return _fp8_cast(x, dtype == torch.float8_e5m2)

@torch.library.custom_op('sep::mm8', mutates_args=())
def _mm8_op(a8: torch.Tensor, sa: torch.Tensor, w8: torch.Tensor, sw: torch.Tensor) -> torch.Tensor:
    if a8.device.type != 'cuda':
        return (a8.float() * sa @ (w8.float() * sw).t()).to(torch.bfloat16)
    M = a8.shape[0]
    pad = -M % 16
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

    @staticmethod
    def forward(ctx, x, P8, sP, P8t, row, col, bias, m):
        sh = x.shape
        x2 = x.reshape(-1, sh[-1])
        xc = x2 * col.to(x2.dtype)
        x8, sx = _fp8(xc, torch.float8_e4m3fn, _E4M3_MAX)
        z = _mm8(x8, sx, P8, sP)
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
        gr = g2 * row.to(g2.dtype)
        g8, sg = _fp8(gr, torch.float8_e5m2, _E5M2_MAX)
        graw = _mm8(g8, sg, P8t, sP)
        gx = graw * col.to(graw.dtype)
        g_row = (g2.float() * y0.float()).sum(0)
        g_col = (gx.float() * x2.float()).sum(0)
        gm = torch.cat([g_row, g_col]) / m
        need = ctx.needs_input_grad
        gb = g2.sum(0) if need[6] else None
        return (gx.reshape(ctx.sh) if need[0] else None, None, None, None, None, None, gb, gm if need[7] else None)

class SepLinear(torch.nn.Module):
    trains_latent = False
    lat_on = False

    def __init__(self, lin: torch.nn.Linear, p2: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
        super().__init__()
        dev = lin.weight.device
        o, i = p2.shape
        self.out_features, self.in_features = (o, i)
        self.register_buffer('p2', p2.to(dev).to(torch.int16))
        self.register_buffer('a', a.to(dev).float())
        self.register_buffer('b', b.to(dev).float())
        self.scale = torch.nn.Parameter(torch.ones(o + i, device=dev))
        self.bias = lin.bias
        self.weight = None
        self.col = None
        self.cached = None

    def steps(self):
        o = self.out_features
        m = self.scale.clamp(*MULT_LIMIT)
        return (bf16_round_ste(self.a * m[:o]), bf16_round_ste(self.b * m[o:]))

    def cur_p2(self):
        if self.lat_on:
            from quantkit_r3 import sep_latent
            return sep_latent.codes(self.p2, self.u)
        return self.p2

    def _wf(self):
        ra, cb = self.steps()
        return self.cur_p2().float() * 0.5 * ra[:, None] * cb[None, :]
    fast = os.environ.get('SEP_FAST_GRAD', '1') == '1'

    @torch.no_grad()
    def begin_step(self):
        self.scale.data.clamp_(*MULT_LIMIT)
        self._w8 = None
        if self.lat_on:
            from quantkit_r3 import sep_latent
            ra, cb = self.steps()
            if self._wbuf is None:
                self._wbuf = torch.empty(self.out_features, self.in_features, dtype=torch.bfloat16, device=self.p2.device)
            if self.mom is None:
                g = self._wbuf.grad
                self.mom = g if g is not None else torch.zeros_like(self._wbuf)
            self._wbuf.grad = None
            self._wbuf.requires_grad_(False)
            sep_latent.weight(self.p2, self.u, ra, cb, out=self._wbuf, tau=self.lat_tau if self.training else 0.0)
            self._wbuf.requires_grad_(True)
            self._wbuf.grad, self.mom = (self.mom, None)
            self.cached = self._wbuf
            return
        if self.fp8_mode == 'w':
            W8, sW = _fp8(self._wf().to(torch.bfloat16), torch.float8_e4m3fn, _E4M3_MAX)
            if getattr(self, '_w8buf', None) is None:
                self._w8buf = (torch.empty_like(W8), torch.empty_like(sW), torch.empty_like(W8.t().contiguous()), torch.ones(self.out_features, device=W8.device), torch.ones(self.in_features, device=W8.device))
            self._w8buf[0].copy_(W8)
            self._w8buf[1].copy_(sW)
            self._w8buf[2].copy_(W8.t())
            self._w8 = self._w8buf
            self.cached = None
            return
        if self.fp8:
            self.cached = None
            return
        from quantkit_r3 import sep_wbuild
        ra, cb = self.steps()
        self.cached = sep_wbuild.build(self.p2, ra, cb)
        if not self.fast:
            self.cached.requires_grad_(True)

    @torch.no_grad()
    def end_step(self):
        if self.lat_on:
            if self._wbuf is not None and self._wbuf.grad is not None:
                self.mom = self._wbuf.grad
                self._wbuf.grad = None
            self.cached = None
            return
        if self.fast or self.fp8 or self.fp8_mode == 'w':
            self._w8 = None
            self.cached = None
            return
        g, self.cached = (self.cached.grad, None)
        if g is None:
            return
        o = self.out_features
        gw = g.float() * self._wf()
        m = self.scale.clamp(*MULT_LIMIT)
        self.scale.grad = torch.cat([gw.sum(1) / m[:o], gw.sum(0) / m[o:]])

    def quantised_weight(self):
        return self.cached if self.cached is not None else self._wf().to(torch.bfloat16)
    fp8_mode = {'1': 'q'}.get(os.environ.get('SEP_FP8', '0'), os.environ.get('SEP_FP8', '0'))

    @property
    def fp8(self):
        if self.lat_on:
            return False
        if self.fp8_mode == 'q':
            self._p8()
            return self._p8c is not False
        return self.fp8_mode == 'w'

    @fp8.setter
    def fp8(self, on):
        self.fp8_mode = 'q' if on else '0'

    def _p8(self):
        if getattr(self, '_p8c', None) is None:
            P = self.p2.float() * 0.5
            if float(P.abs().amax()) > _E4M3_MAX:
                self._p8c = False
            else:
                P8 = P.to(torch.float8_e4m3fn)
                self._p8c = (P8, torch.tensor(1.0, device=P.device), P8.t().contiguous())
        return self._p8c

    def forward(self, x):
        if self.lat_on and self.training and torch.is_grad_enabled():
            if self.cached is None:
                self.begin_step()
            b = None if self.bias is None else self.bias.to(x.dtype)
            return _LatStepGrad.apply(x, self.cached, b, self.scale.clamp(*MULT_LIMIT))
        if self.fp8_mode == 'w' and self.training and torch.is_grad_enabled():
            if getattr(self, '_w8', None) is None:
                self.begin_step()
            W8, sW, W8t, _, _ = self._w8
            m = self.scale.clamp(*MULT_LIMIT)
            one_o, one_i = (m[:self.out_features] * 0 + 1, m[self.out_features:] * 0 + 1)
            b = None if self.bias is None else self.bias.to(x.dtype)
            return _StepGradFP8.apply(x, W8, sW, W8t, one_o, one_i, b, self.scale.clamp(*MULT_LIMIT))
        if self.fp8 and self.training and torch.is_grad_enabled():
            P8, sP, P8t = self._p8()
            ra, cb = self.steps()
            m = self.scale.clamp(*MULT_LIMIT)
            b = None if self.bias is None else self.bias.to(x.dtype)
            return _StepGradFP8.apply(x, P8, sP, P8t, ra, cb, b, m)
        if self.fast and self.training and torch.is_grad_enabled():
            if self.cached is None:
                with torch.no_grad():
                    self.cached = self._wf().to(torch.bfloat16)
            b = None if self.bias is None else self.bias.to(x.dtype)
            return _StepGrad.apply(x, self.cached, b, self.scale.clamp(*MULT_LIMIT))
        return torch.nn.functional.linear(x, self.quantised_weight(), None if self.bias is None else self.bias.to(x.dtype))

@torch.no_grad()
def fold_multipliers(pl: Plan, ql: dict) -> dict:
    m = {n: q.scale.detach().float().clamp(*MULT_LIMIT).cpu() for n, q in ql.items()}
    out = {}
    for n, q in ql.items():
        o = q.out_features
        pl.a[n] = pl.a[n] * m[n][:o].to(pl.a[n].device)
    for own, g in pl.groups.items():
        mem = [n for n in g.names if n in m]
        if not mem:
            continue
        lg = torch.stack([m[n][ql[n].out_features:].log() for n in mem]).mean(0)
        gm = lg.exp()
        for n in g.names:
            pl.b[n] = (pl.b[n] * gm.to(pl.b[n].device)).to(torch.bfloat16).float()
        for n in mem:
            o = ql[n].out_features
            out[n] = torch.cat([torch.ones(o), m[n][o:] / gm])
    return out


def restore_folded_steps(pl: Plan, steps: dict) -> dict:
    for axis in ('a', 'b'):
        current = getattr(pl, axis)
        for name, stored in steps[axis].items():
            current[name] = stored.to(current[name].device, copy=True)
    return steps['residual']


def wrap_steps(model, kept: dict, pl: Plan, alpha: float) -> dict:
    mods = dict(model.named_modules())
    out = {}
    for n, own in pl.owner.items():
        if own is None or n == HEAD:
            continue
        path = n[:-len('.weight')]
        parent, leaf = path.rsplit('.', 1)
        q = SepLinear(mods[path], kept[n], row_steps(pl, n, code_alpha(n, alpha)), pl.b[n])
        setattr(mods[parent], leaf, q)
        out[n] = q
    return out

def phase(name: str):

    class _P:

        def __enter__(self):
            self.prev = timeline.set_phase(name)

        def __exit__(self, *a):
            timeline.set_phase(self.prev)
    return _P()
MODEL_NOISE = float(os.environ.get('SEP_MODEL_NOISE', '0.002'))
Z_CAP = 3.09
GAIN = 0.002
COARSE_MAX = 1.1
SLOPE_RANGE = (1.0, 20.0)
EXP_RANGE = (1.0, 6.0)

def _phi(a):
    return math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)

def _Phi(a):
    return 0.5 * math.erfc(-a / math.sqrt(2.0))

def sq_excess(x: float, s: float) -> float:
    if s <= 0:
        return max(0.0, x) ** 2
    a = x / s
    return s * s * max(0.0, (a * a + 1.0) * _Phi(a) + a * _phi(a))

@dataclass
class Target:
    knee: float
    cap: float
    curv: float

def noise(sigma: float) -> float:
    return math.hypot(sigma if math.isfinite(sigma) else 0.02, MODEL_NOISE)

def score(nbytes: float, r: float, sigma: float, t: Target) -> float:
    s = noise(sigma)
    if not (math.isfinite(r) and r + Z_CAP * s <= t.cap and (nbytes > 0)):
        return math.inf
    return math.log(nbytes) + t.curv * sq_excess(r - t.knee, s)
R3_GAIN_EXP = 0.5
R3_PRIOR_SHARE = 0.2
R3_PRIOR_T = 2400.0
R3_PRED_ERR = 0.003
R3_SHARE_MAX = 0.8

def fit_loglog(xs, ys, slope_range, default_slope):
    n = len(xs)
    if n == 0:
        return None
    mx, my = (sum(xs) / n, sum(ys) / n)
    sxx = sum(((x - mx) ** 2 for x in xs))
    p = sum(((x - mx) * (y - my) for x, y in zip(xs, ys))) / sxx if n >= 3 and sxx > 1e-06 else default_slope
    p = min(max(p, slope_range[0]), slope_range[1])
    return (my - p * mx, p)

def r3_curves(pts, around: float, span: float=2.0):
    sel = [p for p in pts if p.get('stage') in (None, 'R2', 'R5') and around / span <= p['alpha'] <= around * span and (p['r'] > 1.0) and math.isfinite(p['r']) and (p['bytes'] > 0)]
    if len(sel) < 2:
        sel = [p for p in pts if p['r'] > 1.0 and math.isfinite(p['r']) and (p['bytes'] > 0)]
    xs = [math.log(p['alpha']) for p in sel]
    fr = fit_loglog(xs, [math.log(p['r'] - 1.0) for p in sel], EXP_RANGE, 1.8)
    fb = fit_loglog(xs, [math.log(p['bytes']) for p in sel], (-1.0, -0.05), -0.31)
    fs = fit_loglog(xs, [math.log(max(p['sigma'], 0.0001)) for p in sel if math.isfinite(p['sigma'])], (0.0, 3.0), 0.8)
    if fr is None:
        fr = (math.log(0.04) - 1.8 * math.log(around), 1.8)
    if fb is None:
        sb = [p for p in pts if p['bytes'] > 0 and math.isfinite(p['bytes'])]
        fb = fit_loglog([math.log(p['alpha']) for p in sb], [math.log(p['bytes']) for p in sb], (-1.0, -0.05), -0.31) or (0.0, -0.31)
    r0 = lambda a: 1.0 + math.exp(fr[0] + fr[1] * math.log(a))
    nb = lambda a: math.exp(fb[0] + fb[1] * math.log(a))
    sg = (lambda a: math.exp(fs[0] + fs[1] * math.log(a))) if fs else lambda a: 0.005
    return (r0, nb, sg, dict(r_exp=fr[1], bytes_exp=fb[1], n=len(sel)))

def r3_share(share_p: float, t_p: float, t: float, exp: float | None=None) -> float:
    if t <= 0 or t_p <= 0:
        return 0.0
    return min(R3_SHARE_MAX, max(0.0, share_p * (t / t_p) ** (R3_GAIN_EXP if exp is None else exp)))
R3_EXP_RANGE = (0.3, 1.2)

def r3_share_fit(points: list) -> tuple:
    t2, s2 = points[-1]
    e = R3_GAIN_EXP
    if len(points) >= 2:
        t1, s1 = points[-2]
        if s1 > 0 and s2 > 0 and (t2 > t1):
            e = min(R3_EXP_RANGE[1], max(R3_EXP_RANGE[0], math.log(s2 / s1) / math.log(t2 / t1)))
    return (s2, t2, e)

def r3_choose(r0, nbytes, sigma, share: float, t: Target, lo: float, hi: float, n: int=80, sigma_mult: float=1.0, bytes_corr: float=1.0, pred_err: float=R3_PRED_ERR):
    best = None
    for k in range(n):
        a = lo * (hi / lo) ** (k / (n - 1))
        r = 1.0 + (r0(a) - 1.0) * (1.0 - share)
        b = nbytes(a) * bytes_corr
        sc = score(b, r, math.hypot(sigma(a) * sigma_mult, pred_err), t)
        if math.isfinite(sc) and (best is None or sc < best[3]):
            best = (a, r, b, sc)
    return best
LADDER_EXP = 0.1
LADDER_SAFETY = 0.85

def ladder_choose(r_start: float, r_now: float, se: float, el: float, t_left: float, cands: list, banked: bool, pub_score: float, bytes_now: float, sigma_now: float, cur_alpha: float, t: Target, corr: float=1.0, safety: float=LADDER_SAFETY, exp: float=LADDER_EXP, min_gain: float=0.01, min_left: float=900.0, pred_err: float=R3_PRED_ERR, r_add: float=0.0):
    if not banked:
        return (None, None, None, "the current alpha's state is not the published one")
    if t_left < min_left:
        return (None, None, None, f'{t_left:.0f} s left < {min_left:.0f}')
    drop = r_start - r_now
    if r_start <= 1.0 or drop <= 0 or drop < 2.0 * se:
        return (None, None, None, f'drop {drop:.4f} < 2 x paired SE {se:.4f}')
    share = drop / (r_start - 1.0)
    el = max(el, 1.0)
    s_new = min(R3_SHARE_MAX, safety * share * max(1.0, t_left / el) ** exp)
    s_keep = min(R3_SHARE_MAX, share * ((el + t_left) / el) ** exp)
    r_keep = 1.0 + (r_start - 1.0) * (1.0 - s_keep)
    sc_keep = score(bytes_now * corr, r_keep + r_add, math.hypot(sigma_now, pred_err), t)
    best = None
    for c in cands:
        if c['alpha'] <= cur_alpha * 1.01 or not (c['r'] > 1.0 and math.isfinite(c['r'])):
            continue
        r_p = 1.0 + (c['r'] - 1.0) * (1.0 - s_new)
        sc = score(c['bytes'] * corr, r_p + r_add, math.hypot(c['sigma'], pred_err), t)
        if math.isfinite(sc) and (best is None or sc < best[2]):
            best = (c['alpha'], r_p, sc)
    why = f"share {share:.3f} (restart {s_new:.3f}); keep: r {r_keep:.4f}, S {(math.exp(sc_keep) / 1000000.0 if math.isfinite(sc_keep) else float('inf')):.1f} MB" + (f'; best {best[0] / cur_alpha:.3f} x the current: r {best[1]:.4f}, S {math.exp(best[2]) / 1000000.0:.1f} MB' if best else '; no candidate passes')
    if best and best[2] < min(sc_keep, pub_score) - min_gain:
        return (best[0], best[1], best[2], why)
    return (None, None, None, why)

def rescue_choose(r_start: float, r_now: float, el: float, t_left: float, fine: list, pub_score: float, bytes_now: float, sigma_now: float, cur_alpha: float, t: Target, corr: float=1.0, safety: float=LADDER_SAFETY, exp: float=LADDER_EXP, min_gain: float=0.01, min_left: float=900.0, pred_err: float=R3_PRED_ERR, r_add: float=0.0):
    if t_left < min_left:
        return (None, None, None, f'rescue: {t_left:.0f} s left < {min_left:.0f}')
    if r_start <= 1.0:
        return (None, None, None, 'rescue: start r <= 1')
    share = max(0.0, r_start - r_now) / (r_start - 1.0)
    el = max(el, 1.0)
    s_keep = min(R3_SHARE_MAX, share * ((el + t_left) / el) ** exp)
    r_keep = 1.0 + (r_start - 1.0) * (1.0 - s_keep)
    sc_keep = score(bytes_now * corr, r_keep + r_add, math.hypot(sigma_now, pred_err), t)
    if sc_keep < pub_score:
        return (None, None, None, f'rescue: keep (r {r_keep:.4f}) beats the published file')
    s_new = min(R3_SHARE_MAX, safety * share * max(1.0, t_left / el) ** exp)
    best = None
    for c in fine:
        if c['alpha'] >= cur_alpha * 0.99 or not math.isfinite(c['r']):
            continue
        r_p = 1.0 + (c['r'] - 1.0) * (1.0 - s_new) if c['r'] > 1.0 else c['r']
        sc = score(c['bytes'] * corr, r_p + r_add, math.hypot(c['sigma'], pred_err), t)
        if math.isfinite(sc) and (best is None or sc < best[2]):
            best = (c['alpha'], r_p, sc)
    why = f'rescue: share {share:.3f} (restart {s_new:.3f}); keep r {r_keep:.4f} does not beat the published file' + (f'; best finer {best[0] / cur_alpha:.3f} x the current: r {best[1]:.4f}, S {math.exp(best[2]) / 1000000.0:.1f} MB' if best else '; no finer candidate')
    if best and best[2] < pub_score - min_gain:
        return (best[0], best[1], best[2], why)
    return (None, None, None, why)
AIM_BIAS_DEFAULT = 0.0
AIM_BIAS = float(os.environ.get('SEP_AIM_BIAS', str(AIM_BIAS_DEFAULT)))

def aim(t: Target, sigma: float, kappa: float) -> float:
    s = noise(sigma)
    if not (t.curv > 0 and s > 0 and (kappa > 0)):
        return t.knee
    goal = kappa / (2.0 * t.curv * s)
    lo, hi = (-40.0, 40.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _phi(mid) + mid * _Phi(mid) < goal:
            lo = mid
        else:
            hi = mid
    return min(t.knee + 0.5 * (lo + hi) * s, t.cap - Z_CAP * s) - AIM_BIAS

def byte_slope(pts, knee: float, fallback: float=5.0) -> float:
    pairs = [(p['r'], math.log(p['bytes'])) for p in pts if math.isfinite(p['r']) and p['bytes'] > 0]
    below, above = ([q for q in pairs if q[0] <= knee], [q for q in pairs if q[0] > knee])
    if below and above:
        a, b = (max(below), min(above))
    elif len(pairs) >= 2:
        a, b = sorted(pairs, key=lambda q: abs(q[0] - knee))[:2]
    else:
        return fallback
    if abs(b[0] - a[0]) < 1e-12:
        return fallback
    k = -(b[1] - a[1]) / (b[0] - a[0])
    return min(SLOPE_RANGE[1], max(SLOPE_RANGE[0], k)) if math.isfinite(k) else fallback

def _lx(r: float) -> float:
    return math.log(max(r - 1.0, 0.0001))

def trend_p(pts, target_r: float, fallback: float=2.0) -> float:
    if len(pts) < 2:
        return fallback
    below, above = ([p for p in pts if p['r'] <= target_r], [p for p in pts if p['r'] > target_r])
    if below and above:
        a, b = (max(below, key=lambda p: p['r']), min(above, key=lambda p: p['r']))
    else:
        a, b = sorted(pts, key=lambda p: abs(p['r'] - target_r))[:2]
    d = math.log(b['alpha']) - math.log(a['alpha'])
    if abs(d) < 1e-12:
        return fallback
    p = (_lx(b['r']) - _lx(a['r'])) / d
    return min(EXP_RANGE[1], max(EXP_RANGE[0], p)) if math.isfinite(p) else fallback
TREND_NEIGHBOURS, TREND_WINDOW, TREND_MIN = (6, 0.15, 4)

def local_trend(pts, alpha: float, cap: float):
    x0, reach = (math.log(alpha), math.log1p(TREND_WINDOW))
    near = sorted(((abs(math.log(p['alpha']) - x0), math.log(p['alpha']), _lx(p['r'])) for p in pts if math.isfinite(p['r']) and p['r'] <= cap and (abs(math.log(p['alpha']) - x0) <= reach)))[:TREND_NEIGHBOURS]
    n = len(near)
    if n < TREND_MIN:
        return None
    xs, ys = ([x for _, x, _ in near], [y for _, _, y in near])
    mx, my = (sum(xs) / n, sum(ys) / n)
    sxx = sum(((x - mx) ** 2 for x in xs))
    if sxx <= 1e-12:
        return None
    slope = min(EXP_RANGE[1], max(EXP_RANGE[0], sum(((x - mx) * (y - my) for x, y in zip(xs, ys))) / sxx))
    res = sum(((y - my - slope * (x - mx)) ** 2 for x, y in zip(xs, ys))) / (n - 2)
    ex = math.exp(my + slope * (x0 - mx))
    return (1.0 + ex, ex * math.sqrt(res * (1.0 / n + (x0 - mx) ** 2 / sxx)))

def rescore(pts, t: Target) -> None:
    for p in pts:
        if p.get('stage') == 'R3':
            continue
        tr = local_trend([q for q in pts if q.get('stage') != 'R3'], p['alpha'], t.cap)
        if tr is None:
            p['r_trend'], p['trend_se'] = (float('nan'), float('nan'))
            p['score'] = score(p['bytes'], p['r'], p['sigma'], t)
        else:
            p['r_trend'], p['trend_se'] = tr
            p['score'] = score(p['bytes'], tr[0], math.hypot(p['sigma'], tr[1]), t)

def coarse_alpha(pts, best: dict, target_r: float) -> float:
    p = trend_p(pts, target_r)
    a = best['alpha'] * math.exp((_lx(target_r + GAIN) - _lx(best['r'])) / p)
    return min(max(a, best['alpha']), COARSE_MAX * best['alpha']) if math.isfinite(a) else best['alpha']

def search_flow(measure, alpha0: float, t: Target, deadline: float, log=print, max_evals: int=10, step: float=4.0, pts=None, label: str='R2', draw: float=0.03, bounds=None):
    pts = [] if pts is None else pts
    import random
    t_eval, x, n0 = (0.0, math.log(alpha0), len(pts))
    flip, rng = (0, random.Random(n0 + 1))
    while len(pts) - n0 < max_evals:
        if len(pts) > n0 and time.time() + 1.2 * t_eval > deadline:
            break
        if bounds is not None:
            x = min(math.log(bounds[1]), max(math.log(bounds[0]), x))
        if any((abs(x - math.log(p['alpha'])) < 0.0001 for p in pts)):
            x += draw * (1 if flip % 2 == 0 else -1) * (1 + flip // 2)
            flip += 1
            continue
        t0 = time.time()
        p = measure(math.exp(x))
        t_eval = time.time() - t0
        sig = p['sigma']
        allp = pts + [p]
        usable = [q for q in allp if math.isfinite(q['r']) and q['r'] <= t.cap and (q['bytes'] > 0)]
        nearest = min(usable or allp, key=lambda q: abs(q['r'] - t.knee))
        a_r = aim(t, nearest['sigma'], byte_slope(usable, t.knee))
        p.update(stage=label, score=score(p['bytes'], p['r'], sig, t), aim=a_r)
        pts.append(p)
        rescore(pts, t)
        log(f"sep {label} {len(pts) - n0}: alpha {p['alpha']:.5g}: r {p['r']:.4f} (sigma {sig:.4f}; trend {p.get('r_trend', float('nan')):.4f}), about {p['bytes'] / 1000000.0:.1f} MB, aim {a_r:.4f}, expected S {(math.exp(p['score']) / 1000000.0 if math.isfinite(p['score']) else float('inf')):.1f} MB ({t_eval:.0f} s)")
        mine = pts[n0:]
        crossed = any((q['r'] <= a_r for q in mine)) and any((q['r'] > a_r for q in mine))
        if not crossed and len(mine) < 4:
            x += math.log(step) * (0.25 if p['r'] < a_r else -0.25)
            continue
        best = min(mine, key=lambda q: q['score'])
        if abs(best['r'] - a_r) > 0.003:
            use = [q for q in mine if math.isfinite(q['r']) and q['r'] <= t.cap]
            xs, ys = ([math.log(q['alpha']) for q in use], [_lx(q['r']) for q in use])
            if len(use) >= 2 and max(xs) - min(xs) > 1e-06:
                mx_, my_ = (sum(xs) / len(xs), sum(ys) / len(ys))
                sl = sum(((a - mx_) * (b - my_) for a, b in zip(xs, ys))) / sum(((a - mx_) ** 2 for a in xs))
                sl = min(EXP_RANGE[1], max(EXP_RANGE[0], sl))
                x_t = mx_ + (_lx(a_r) - my_) / sl
            else:
                x_t = math.log(best['alpha']) + (_lx(a_r) - _lx(best['r'])) / trend_p(mine, a_r)
            lim = math.log(1.25)
            x = math.log(best['alpha']) + max(-lim, min(lim, x_t - math.log(best['alpha'])))
        else:
            x = math.log(best['alpha']) + draw * rng.uniform(-1.0, 1.0)
    return pts

def _gram_add(H: torch.Tensor, x: torch.Tensor) -> None:
    if x.is_cuda and x.dtype == torch.bfloat16:
        H += torch.mm(x.t(), x, out_dtype=torch.float32)
    else:
        H.addmm_(x.t().float(), x.float())

class GramFeed:

    def __init__(self, src, dst, overlap: bool | None=None):
        from collections import deque
        if overlap is None:
            overlap = os.environ.get('SEP_STATS_OVERLAP', '0') == '1'
        src, dst = (torch.device(src), torch.device(dst))
        self.on = bool(overlap) and src.type == 'cuda' and (dst.type == 'cuda') and (src != dst)
        self.cap = float(os.environ.get('SEP_STATS_INFLIGHT_GB', '2')) * 2 ** 30
        self.pending, self.outstanding = (deque(), 0)
        self.copies = self.bytes = self.waits = 0
        if self.on:
            self.src, self.dst = (src, dst)
            self.s_src, self.s_dst = (torch.cuda.Stream(src), torch.cuda.Stream(dst))

    def add(self, H: torch.Tensor, x: torch.Tensor) -> None:
        if not self.on or x.device == H.device:
            _gram_add(H, x.to(H.device))
            return
        main_src, main_dst = (torch.cuda.current_stream(x.device), torch.cuda.current_stream(H.device))
        self.s_src.wait_stream(main_src)
        with torch.cuda.stream(self.s_src), torch.cuda.stream(self.s_dst):
            xg = x.to(H.device, non_blocking=True)
        x.record_stream(self.s_src)
        main_dst.wait_stream(self.s_dst)
        xg.record_stream(main_dst)
        _gram_add(H, xg)
        nb = x.numel() * x.element_size()
        self.copies, self.bytes = (self.copies + 1, self.bytes + nb)
        ev = torch.cuda.Event()
        ev.record(self.s_src)
        self.pending.append((ev, nb))
        self.outstanding += nb
        while self.pending and (self.pending[0][0].query() or self.outstanding > self.cap):
            ev0, nb0 = self.pending.popleft()
            if not ev0.query():
                ev0.synchronize()
                self.waits += 1
            self.outstanding -= nb0

    def finish(self) -> None:
        if self.on:
            torch.cuda.current_stream(self.src).wait_stream(self.s_src)
            torch.cuda.current_stream(self.dst).wait_stream(self.s_dst)
            self.pending.clear()
            self.outstanding = 0
HEAD = 'lm_head.weight'
EMB_ROWS, EMB_COLS = (':emb_rows', ':emb_cols')

def collect_onepass(model, batches: list, names: list, log=print, events=None, factors: bool=True, gram_device=None, head_gram: bool=False, embed_stats: str | None=None) -> tuple:
    import torch.nn.functional as F
    mods = dict(model.named_modules())
    want = set(names)
    hess, owner_of, seen, G, xh, hooks = ({}, {}, {}, {}, {}, [])
    cur = {}
    mdev = next(model.parameters()).device
    feed = GramFeed(mdev, gram_device if gram_device is not None else mdev)

    def layer_of(n):
        return n.rsplit('.', 2)[0] if n.count('.') >= 3 else n

    def pre(n):

        def hook(mod, inp):
            x0 = inp[0]
            got = seen.get(id(x0))
            if got is not None and got[1] is x0:
                owner_of.setdefault(n, got[0])
                return
            seen[id(x0)] = (n, x0)
            owner_of.setdefault(n, n)
            x = x0.reshape(-1, x0.shape[-1]) * cur['keepf'].to(x0.dtype)
            gd = gram_device if gram_device is not None else x.device
            if n not in hess:
                hess[n] = torch.zeros(x.shape[1], x.shape[1], device=gd)
            feed.add(hess[n], x.detach())
        return hook
    head_rows = [0]

    def head_pre(mod, inp):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1])
        gd = gram_device if gram_device is not None else x.device
        if HEAD not in hess:
            hess[HEAD] = torch.zeros(x.shape[1], x.shape[1], device=gd)
        feed.add(hess[HEAD], x)
        head_rows[0] += x.shape[0]

    def emb_fwd(mod, inp, out):
        ids = inp[0].reshape(-1)
        keep = cur['keepf'].reshape(-1).float()

        def gh(g):
            q = g.reshape(-1, g.shape[-1]).float().pow(2) * keep[:, None]
            G[embed_stats + EMB_ROWS] = G.get(embed_stats + EMB_ROWS, 0) + torch.zeros(mod.weight.shape[0], device=g.device).index_add_(0, ids, q.sum(1))
            G[embed_stats + EMB_COLS] = G.get(embed_stats + EMB_COLS, 0) + q.sum(0)
        out.register_hook(gh)

    def post(n):

        def fh(mod, inp, out):
            if n == 'lm_head.weight':
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                xh['X'] = xh.get('X', 0) + (x * x).sum(0, dtype=torch.float32)
            out.register_hook(lambda g: G.__setitem__(n, G.get(n, 0) + (g * g).reshape(-1, g.shape[-1]).sum(0, dtype=torch.float32)))
        return fh
    for n in names + ['lm_head.weight']:
        m = mods[n[:-len('.weight')]]
        if n in want:
            hooks.append(m.register_forward_pre_hook(pre(n)))
        hooks.append(m.register_forward_hook(post(n)))
    if head_gram:
        hooks.append(mods[HEAD[:-len('.weight')]].register_forward_pre_hook(head_pre))
    if embed_stats is not None:
        hooks.append(model.get_input_embeddings().register_forward_hook(emb_fwd))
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
            seen.clear()
            cur['keep'] = att.reshape(-1).bool()
            cur['keepf'] = att.reshape(-1, 1)
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
            tgt = lab[:, 1:]
            pos = tgt != -100
            hs = h[pos]
            cur['keep_head'] = torch.ones(hs.shape[0], dtype=torch.bool, device=hs.device)
            from quantkit_r3.heads import logits as head_logits
            logits = head_logits(model, hs)
            F.cross_entropy(logits, tgt[pos], reduction='sum').backward()
            tokens += int(att.sum())
            e.grad = None
            del h, hs, logits
    finally:
        feed.finish()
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
    if not factors:
        return (groups, G, xh.get('X'), tokens)
    if head_gram and HEAD in hess:
        members[HEAD] = [HEAD]
    for own, ms in members.items():
        H = hess.pop(own)
        groups[own[:-len('.weight')] if own.endswith('.weight') else own] = Group(ms, [mods[m[:-len('.weight')]].weight.shape[0] for m in ms], _inverse_factor(H), torch.diag(H).clone(), head_rows[0] if own == HEAD else tokens)
        del H
    log(f'sep stats (one pass): Grams of {len(groups)} groups and sensitivities from {tokens} tokens' + (f'; {feed.copies} Gram inputs ({feed.bytes / 2 ** 30:.0f} GiB) copied to {gram_device} on side streams, {feed.waits} host waits at the in-flight cap' if feed.on else ''))
    return (groups, G, xh.get('X'), tokens)

def stage_key(model_dir, data_path, tokens: int, variant: str='') -> str:
    import hashlib
    from pathlib import Path
    h = hashlib.sha256()
    md = Path(model_dir)
    h.update((md / 'config.json').read_bytes())
    for f in sorted(md.glob('*.safetensors')):
        h.update(f'{f.name}:{f.stat().st_size}'.encode())
    dp = Path(data_path)
    h.update(f'{dp.name}:{dp.stat().st_size}:{tokens}:{variant}'.encode())
    return h.hexdigest()[:16]

def _atomic_save(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)

def save_stats(path: str, groups: dict, G: dict, x_head, tokens: int) -> None:
    _atomic_save(dict(groups={k: dict(names=g.names, rows=g.rows, U=g.U.cpu(), X=g.X.cpu(), tokens=g.tokens) for k, g in groups.items()}, G={n: v.cpu() for n, v in G.items()}, x_head=None if x_head is None else x_head.cpu(), tokens=tokens), path)

def load_stats(path: str, device=None):
    d = torch.load(path, map_location='cpu', weights_only=False)
    dev = device or 'cpu'
    groups = {k: Group(v['names'], v['rows'], v['U'].to(dev), v['X'].to(dev), v['tokens']) for k, v in d['groups'].items()}
    G = {n: v.to(dev) for n, v in d['G'].items()}
    return (groups, G, None if d['x_head'] is None else d['x_head'].to(dev), d['tokens'])

def save_codes(path: str, kept: dict) -> None:
    _atomic_save({n: v.cpu() for n, v in kept.items()}, path)

def load_codes(path: str, device=None) -> dict:
    return {n: v.to(device or 'cpu') for n, v in torch.load(path, map_location='cpu', weights_only=False).items()}

def save_steps(path: str, ql: dict, step: int, curve: list, extra: dict | None=None) -> None:
    d = dict(step=step, curve=list(curve), scale={n: q.scale.detach().cpu().clone() for n, q in ql.items()}, extra=extra or {})
    if os.environ.get('SEP_R3_LAT_CKPT', '0') == '1':
        d['u'] = {n: q.u.detach().cpu().clone() for n, q in ql.items() if q.lat_on}
    _atomic_save(d, path)

def load_steps(path: str, ql: dict) -> dict:
    d = torch.load(path, map_location='cpu', weights_only=False)
    with torch.no_grad():
        for n, q in ql.items():
            q.scale.copy_(d['scale'][n].to(q.scale.device))
            if q.lat_on and n in d.get('u', {}):
                q.u.copy_(d['u'][n].to(q.u.device))
    return d

def latest_steps(dirname: str, at_most: int | None=None):
    import glob
    best, path = (-1, None)
    for p in glob.glob(os.path.join(dirname, 'step_*.pt')):
        n = int(os.path.basename(p)[5:-3])
        if (at_most is None or n <= at_most) and n > best:
            best, path = (n, p)
    return path

@torch.no_grad()
def round_with_steps(model, teacher_params: dict, pl: Plan, steps: dict, block: int=int(os.environ.get('SEP_ROUND_BLOCK', '64')), keep: bool=True, bits_on_gpu: bool=False):
    from quantkit_r3.e8 import nearest
    ps = dict(model.named_parameters())
    bits, kept = (0.0, {})
    by_shape: dict = {}
    for own, g in pl.groups.items():
        for n, rows in zip(g.names, g.rows):
            by_shape.setdefault((rows, g.U.shape[0]), []).append((n, own))
    for shape, items in by_shape.items():
        for k in range(0, len(items), 8):
            batch = items[k:k + 8]
            dev = pl.groups[batch[0][1]].U.device
            W = torch.stack([teacher_params[n].float().to(dev) for n, _ in batch])
            A = torch.stack([steps[n][0].float().to(dev) for n, _ in batch])
            B = torch.stack([steps[n][1].float().to(dev) for n, _ in batch])
            U = torch.stack([pl.groups[o].U for _, o in batch])
            P2 = fb_named(W, U, A, B, block, [[(n, W.shape[1])] for n, _ in batch])
            for bi, (n, _) in enumerate(batch):
                ps[n].data.copy_((P2[bi] * 0.5 * A[bi][:, None] * B[bi][None, :]).to(ps[n].dtype))
                bits = bits + (kind_bits_t(n, P2[bi]) if bits_on_gpu else kind_bits(n, P2[bi]))
                if keep:
                    kept[n] = to_d16(P2[bi], n)
            del W, A, B, U, P2
    for n, own in pl.owner.items():
        if own is not None or n not in steps:
            continue
        W = teacher_params[n].float()
        A, Bc = (steps[n][0].float().to(W.device), steps[n][1].float().to(W.device))
        S = A[:, None] * Bc[None, :]
        P2 = _plain_codes(W, S, n)
        ps[n].data.copy_((P2 * 0.5 * A[:, None] * Bc[None, :]).to(ps[n].dtype))
        _fill(ps[n], n)
        bits = bits + (kind_bits_t(n, P2) if bits_on_gpu else kind_bits(n, P2))
        if keep:
            kept[n] = to_d16(P2, n)
    side = sum((8 * 2 * (steps[n][0].numel() + steps[n][1].numel()) for n in steps))
    return (bits + side, kept)

@torch.no_grad()
def snap_steps(ql: dict, pl: Plan, factor: float, block: int=int(os.environ.get('SEP_ROUND_BLOCK', '64'))) -> dict:
    by_shape: dict = {}
    for own, g in pl.groups.items():
        for n in g.names:
            if n in ql:
                by_shape.setdefault((ql[n].out_features, g.U.shape[0]), []).append((n, own))
    changed, total, bits = (0, 0, 0.0)
    for items in by_shape.values():
        for k in range(0, len(items), 8):
            batch = items[k:k + 8]
            qs = [ql[n] for n, _ in batch]
            dev = qs[0].p2.device
            W = torch.stack([q._wf() for q in qs])
            for q in qs:
                q.a.mul_(factor)
            st = [q.steps() for q in qs]
            A = torch.stack([x[0] for x in st])
            B = torch.stack([x[1] for x in st])
            U = torch.stack([pl.groups[o].U.to(dev) for _, o in batch])
            P2 = fb_named(W, U, A, B, block, [[(n, W.shape[1])] for n, _ in batch])
            for (n, _), q, p in zip(batch, qs, P2):
                p = to_d16(p, n)
                changed += int((p != q.p2).sum())
                total += p.numel()
                q.p2.copy_(p)
                q.cached, q._p8c, q._w8 = (None, None, None)
                bits += float(kind_bits_t(n, p))
            del W, A, B, U, P2
    return dict(changed=changed, total=total, bits=bits)

@torch.no_grad()
def round_plain(model, teacher_params: dict, pl: Plan, n: str, alpha: float) -> torch.Tensor:
    from quantkit_r3.e8 import nearest
    W = teacher_params[n].float()
    A, Bc = (row_steps(pl, n, alpha).to(W.device), pl.b[n].float().to(W.device))
    S = A[:, None] * Bc[None, :]
    P2 = _plain_codes(W, S, n)
    p = dict(model.named_parameters())[n]
    p.data.copy_((P2 * 0.5 * A[:, None] * Bc[None, :]).to(p.dtype))
    _fill(p, n)
    return to_d16(P2, n)

class RoundCache:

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
def round_all_cached(model, cache: RoundCache, pl: Plan, alpha: float, block: int=256, keep: bool=False, teacher_params=None):
    from quantkit_r3.e8 import nearest
    ps = dict(model.named_parameters())
    bits, kept = (None, {})
    for sh in cache.shapes:
        A = torch.stack([torch.cat([row_steps(pl, n, alpha) for n in ns], 0) for ns in sh['names']]).to(sh['Wt'].device)
        Bt_, n, R = sh['Wt'].shape
        wout = torch.empty(Bt_, R, n, device=sh['Wt'].device, dtype=torch.bfloat16)
        P2 = fb_named(None, sh['U'], A, sh['B'], block, [list(zip(ns, rs)) for ns, rs in zip(sh['names'], sh['rows'])], wt=sh['Wt'].clone(), wout=wout)
        for bi, (ns, rs) in enumerate(zip(sh['names'], sh['rows'])):
            r0 = 0
            for nm, rows in zip(ns, rs):
                ps[nm].data.copy_(wout[bi, r0:r0 + rows])
                if keep:
                    kept[nm] = to_d16(P2[bi, r0:r0 + rows], nm)
                nb = kind_bits_t(nm, P2[bi, r0:r0 + rows])
                bits = nb if bits is None else bits + nb
                r0 += rows
        del P2, wout
    for nm, own in pl.owner.items():
        if own is not None:
            continue
        W = teacher_params[nm].float()
        A = row_steps(pl, nm, alpha).to(W.device)
        Bc = pl.b[nm].to(W.device)
        S = A[:, None] * Bc[None, :]
        P2 = _plain_codes(W, S, nm)
        ps[nm].data.copy_((P2 * 0.5 * A[:, None] * Bc[None, :]).to(ps[nm].dtype))
        _fill(ps[nm], nm)
        nb = kind_bits_t(nm, P2)
        bits = nb if bits is None else bits + nb
        if keep:
            kept[nm] = to_d16(P2, nm)
    side = sum((8 * 2 * (pl.a[k].numel() + pl.b[k].numel()) for k in pl.a))
    return (float(bits) + side, kept)

class CalibBatches:

    def __init__(self, rows, device, batch: int=16, max_tokens: int=16384, chunk: int=2048):
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]['input_ids']))
        self.batches, self.chunk, self.n = ([], chunk, len(rows))
        k = 0
        while k < len(order):
            idx = [order[k]]
            while k + len(idx) < len(order) and len(idx) < batch and ((len(idx) + 1) * len(rows[order[k + len(idx)]]['input_ids']) <= max_tokens):
                idx.append(order[k + len(idx)])
            k += len(idx)
            n = max((len(rows[i]['input_ids']) for i in idx))
            n = -(-n // _PAD_MULT) * _PAD_MULT
            ids = torch.zeros(len(idx), n, dtype=torch.long)
            lab = torch.full((len(idx), n), -100, dtype=torch.long)
            att = torch.zeros(len(idx), n, dtype=torch.long)
            for r, i in enumerate(idx):
                m = len(rows[i]['input_ids'])
                ids[r, :m] = torch.tensor(rows[i]['input_ids'])
                lab[r, :m] = torch.tensor(rows[i]['labels'])
                att[r, :m] = 1
            pos = lab[:, 1:] != -100
            row = torch.arange(len(idx)).unsqueeze(1).expand_as(pos)[pos]
            tgt = ids[:, 1:][pos]
            self.batches.append(dict(idx=torch.tensor(idx, device=device), ids=ids.to(device), att=att.to(device), pos=pos.to(device), row=row.to(device), tgt=tgt.to(device), npos=pos.sum(1).clamp_min(1).to(device)))
        self._loss = _head_loss
        if os.environ.get('SEP_COMPILE_HEAD', '1') == '1' and torch.cuda.is_available():
            self._loss = torch.compile(_head_loss, dynamic=True)

    @torch.no_grad()
    def losses(self, model) -> list:
        from quantkit_r3.heads import logits as head_logits
        out = torch.zeros(self.n, device=self.batches[0]['ids'].device)
        for b in self.batches:
            h = model.model(input_ids=b['ids'], attention_mask=b['att'], use_cache=False).last_hidden_state[:, :-1][b['pos']]
            nll = torch.cat([self._loss(head_logits(model, h[a:a + self.chunk]), b['tgt'][a:a + self.chunk]) for a in range(0, h.shape[0], self.chunk)]) if h.shape[0] else h.new_zeros(0).float()
            s = torch.zeros(len(b['idx']), device=h.device).index_add_(0, b['row'], nll) / b['npos']
            out[b['idx']] = s
        return out.tolist()

def _head_loss(logits: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    lf = logits.float()
    return torch.logsumexp(lf, -1) - lf.gather(1, tgt.unsqueeze(1)).squeeze(1)

@torch.no_grad()
def round_with_steps_cached(model, cache: RoundCache, pl: Plan, steps: dict, block: int=256, keep: bool=False, teacher_params=None):
    from quantkit_r3.e8 import nearest
    if not hasattr(cache, 'members'):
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
    bits, kept = (None, {})
    for sh in cache.members:
        A = torch.stack([steps[nm][0].float() for nm, _ in sh['items']]).to(sh['Wt'].device)
        Bc = torch.stack([steps[nm][1].float() for nm, _ in sh['items']]).to(sh['Wt'].device)
        Bt_, n, R = sh['Wt'].shape
        wout = torch.empty(Bt_, R, n, device=sh['Wt'].device, dtype=torch.bfloat16)
        P2 = fb_named(None, sh['U'], A, Bc, block, [[(nm, R)] for nm, _ in sh['items']], wt=sh['Wt'].clone(), wout=wout)
        for bi, (nm, _) in enumerate(sh['items']):
            ps[nm].data.copy_(wout[bi])
            nb = kind_bits_t(nm, P2[bi])
            bits = nb if bits is None else bits + nb
            if keep:
                kept[nm] = to_d16(P2[bi], nm)
        del P2, wout
    for nm, own in pl.owner.items():
        if own is not None or nm not in steps:
            continue
        W = teacher_params[nm].float()
        A, Bv = (steps[nm][0].float().to(W.device), steps[nm][1].float().to(W.device))
        S = A[:, None] * Bv[None, :]
        P2 = _plain_codes(W, S, nm)
        ps[nm].data.copy_((P2 * 0.5 * A[:, None] * Bv[None, :]).to(ps[nm].dtype))
        _fill(ps[nm], nm)
        nb = kind_bits_t(nm, P2)
        bits = nb if bits is None else bits + nb
        if keep:
            kept[nm] = to_d16(P2, nm)
    side = sum((8 * 2 * (steps[k][0].numel() + steps[k][1].numel()) for k in steps))
    return (float(bits) + side, kept)
from typing import Optional as _Opt

@torch.library.custom_op('sep::sq_acc', mutates_args=('G',))
def _sq_acc(g: torch.Tensor, G: torch.Tensor) -> None:
    G.add_((g * g).reshape(-1, g.shape[-1]).sum(0, dtype=torch.float32))

@torch.library.custom_op('sep::lin_tap', mutates_args=('H',))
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
    W, = ctx.saved_tensors
    if ctx.G is not None:
        _sq_acc(gy, ctx.G)
    return (gy @ W.to(gy.dtype), None, None, None, None, None)

class TapLinear(torch.nn.Module):

    def __init__(self, lin: torch.nn.Linear, H: torch.Tensor | None, G: torch.Tensor, keep_ref: dict):
        super().__init__()
        self.weight, self.bias = (lin.weight, lin.bias)
        self.in_features, self.out_features = (lin.in_features, lin.out_features)
        self.H = H if H is not None else torch.zeros(1, 1, device=lin.weight.device)
        self.gram = H is not None
        self.G = G
        self.keep_ref = keep_ref

    def forward(self, x):
        return _Tap.apply(x, self.weight, self.bias, self.H, self.keep_ref['keep'], self.gram, self.G)

class _Tap(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, W, bias, H, keep, gram, G):
        ctx.save_for_backward(W)
        ctx.G = G
        return _lin_tap(x, W, bias, H, keep, gram)

    @staticmethod
    def backward(ctx, gy):
        W, = ctx.saved_tensors
        _sq_acc(gy, ctx.G)
        gb = None
        return (gy @ W.to(gy.dtype), None, gb, None, None, None, None)

def collect_tapped(model, batches: list, names: list, log=print, compile_layers_fn=None, events=None, factors: bool=True) -> tuple:
    import torch.nn.functional as F
    mods = dict(model.named_modules())
    owner_of, seen, hooks = ({}, {}, [])

    def probe(n):

        def hook(mod, inp):
            x0 = inp[0]
            got = seen.get(id(x0))
            owner_of.setdefault(n, got[0] if got is not None and got[1] is x0 else n)
            if got is None:
                seen[id(x0)] = (n, x0)
        return hook
    for n in names:
        hooks.append(mods[n[:-len('.weight')]].register_forward_pre_hook(probe(n)))
    with torch.no_grad():
        ids, lab, att = batches[0]
        for li in range(1):
            seen.clear()
            model.model(input_ids=ids, attention_mask=att, use_cache=False)
    for h in hooks:
        h.remove()
    keep_ref = {'keep': torch.ones(1, device=next(model.parameters()).device)}
    G, hess, orig = ({}, {}, {})
    for n in names:
        lin = mods[n[:-len('.weight')]]
        dev = lin.weight.device
        G[n] = torch.zeros(lin.out_features, device=dev)
        own = owner_of.get(n, n)
        if own == n:
            hess[n] = torch.zeros(lin.in_features, lin.in_features, device=dev)
        path = n[:-len('.weight')]
        parent, leaf = path.rsplit('.', 1)
        orig[n] = lin
        setattr(mods[parent], leaf, TapLinear(lin, hess.get(n), G[n], keep_ref))
    if compile_layers_fn is not None:
        compile_layers_fn(model)
    xh, Gh = ({}, {})

    def head_hook(mod, inp, out):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1])
        xh['X'] = xh.get('X', 0) + (x * x).sum(0, dtype=torch.float32)
        out.register_hook(lambda g: Gh.__setitem__('g', Gh.get('g', 0) + (g * g).reshape(-1, g.shape[-1]).sum(0, dtype=torch.float32)))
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
            keep_ref['keep'] = att.reshape(-1).to(torch.bfloat16)
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
            tgt = lab[:, 1:]
            pos = tgt != -100
            from quantkit_r3.heads import logits as head_logits
            logits = head_logits(model, h[pos])
            F.cross_entropy(logits, tgt[pos], reduction='sum').backward()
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
        for n, lin in orig.items():
            path = n[:-len('.weight')]
            parent, leaf = path.rsplit('.', 1)
            setattr(mods[parent], leaf, lin)
        if getattr(model, '_layers_compiled', False):
            model._layers_compiled = False
    G['lm_head.weight'] = Gh.get('g')
    members: dict = {}
    for n in names:
        members.setdefault(owner_of.get(n, n), []).append(n)
    groups = {}
    if not factors:
        return (groups, G, xh.get('X'), tokens)
    for own, ms in members.items():
        H = hess.pop(own)
        groups[own[:-len('.weight')]] = Group(ms, [mods[m[:-len('.weight')]].weight.shape[0] for m in ms], _inverse_factor(H), torch.diag(H).clone(), tokens)
        del H
    log(f"sep stats (taps{(', compiled' if compile_layers_fn else '')}): Grams of {len(groups)} groups and sensitivities from {tokens} tokens")
    return (groups, G, xh.get('X'), tokens)
STATS_ACT_COEF, STATS_HEAD_BYTES, STATS_MEM_FRACTION = (1.14, 20.0, 0.9)

def stats_memory(cfg) -> tuple:
    h, I, L, V = (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size)
    hd = getattr(cfg, 'head_dim', None) or h // cfg.num_attention_heads
    q, kv = (cfg.num_attention_heads * hd, getattr(cfg, 'num_key_value_heads', cfg.num_attention_heads) * hd)
    grams = 4.0 * L * (2 * h * h + q * q + I * I)
    g = 4.0 * L * (q + 2 * kv + h + 2 * I + h)
    fixed = grams + g + 2.0 * V * h
    per_tok = STATS_ACT_COEF * 2.0 * L * (5 * h + 2 * q + 2 * kv + 3 * I)
    return (fixed, per_tok, STATS_HEAD_BYTES * V)

def auto_stats_batch(model, examples, names=None, compile_layers_fn=None, log=print, ntok: int=1 << 20, free=None) -> int:
    import random as _random
    from quantkit_r3.qat import batches as _batches
    dev = next(model.parameters()).device
    if free is None:
        free = torch.cuda.mem_get_info(dev)[0]
    fixed, per_tok, per_lab = stats_memory(model.config)
    if compile_layers_fn is None:
        per_tok *= 2.75
    budget = STATS_MEM_FRACTION * free - fixed
    nlab = [sum((1 for x in e[1][1:] if x != -100)) for e in examples]
    share = sum(nlab) / max(1, sum((len(e[0]) for e in examples)))
    lo, hi = (1024, 32768)
    if budget <= lo * (per_tok + per_lab):
        log(f'stats batch {lo} tokens: only {budget / 2 ** 30:.1f} GiB after the fixed {fixed / 2 ** 30:.1f} GiB (Grams) of {free / 2 ** 30:.1f} GiB free; this will likely run out of memory')
        return lo
    bt = int(budget / (per_tok + share * per_lab))
    for _ in range(8):
        bt = max(lo, min(hi, bt // 256 * 256))
        got, need = (0, 0.0)
        for b in _batches(examples, bt, _random.Random(1)):
            if got >= ntok:
                break
            n = max((len(examples[i][0]) for i in b))
            got += sum((len(examples[i][0]) for i in b))
            need = max(need, n * len(b) * per_tok + sum((nlab[i] for i in b)) * per_lab)
        if need <= budget or bt == lo:
            break
        bt = int(bt * budget / need * 0.99)
    log(f'stats batch {bt} tokens (formula: {free / 2 ** 30:.1f} GiB free, fixed {fixed / 2 ** 30:.1f} GiB, {per_tok / 2 ** 20:.2f} MiB per token + {per_lab / 2 ** 20:.2f} MiB per label, label share {share:.2f}; fullest batch {need / 2 ** 30:.1f} of {budget / 2 ** 30:.1f} GiB)')
    return bt

def onepass_batch(cfg, free: float, grams_here: bool=True, label_share: float=0.5, lo: int=2048, hi: int=4096) -> int:
    fixed, per_tok, per_lab = stats_memory(cfg)
    if not grams_here:
        h, I, L = (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers)
        hd = getattr(cfg, 'head_dim', None) or h // cfg.num_attention_heads
        q = cfg.num_attention_heads * hd
        fixed -= 4.0 * L * (2 * h * h + q * q + I * I)
    bt = int((STATS_MEM_FRACTION * free - fixed) / (2.75 * per_tok + label_share * per_lab))
    return max(lo, min(hi, bt // 256 * 256))

def gram_bytes(cfg, untied: bool=True) -> float:
    h, I, L = (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers)
    hd = getattr(cfg, 'head_dim', None) or h // cfg.num_attention_heads
    q = cfg.num_attention_heads * hd
    one = 4.0 * (L * (2 * h * h + q * q + I * I) + (h * h if untied else 0))
    return one + 4 * 4.0 * max(I * I, h * h, q * q)
