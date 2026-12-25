import json
import math
import os
import torch
from quantkit_r3 import sep
KEYS = ('V_FLAT', 'V_PRUNE_FILE', 'V_ROT', 'V_GEXP', 'V_CEXP', 'V_ALLOC', 'V_COLDROP', 'V_COLDROP_MODE', 'V_HEADS', 'V_PRUNE', 'V_PRUNE_LAYERS', 'V_PRUNE_MODE', 'V_VOCAB', 'V_VOCAB_RARE', 'V_VOCAB_GATE', 'V_DROP_LAYERS')

def active() -> bool:
    return any((os.environ.get(k) for k in KEYS))

@torch.no_grad()
def apply(pl, tp: dict, groups: dict, G: dict, teacher, examples, embed, log=print, calib=None) -> dict:
    dev = next(teacher.parameters()).device
    n_layers = len(teacher.model.layers)
    info = {}
    if os.environ.get('V_GEXP'):
        gam = float(os.environ['V_GEXP'])
        for n in list(pl.a):
            a = pl.a[n].float().clamp_min(1e-30)
            la = a.log()
            pl.a[n] = (gam * la + (1.0 - gam) * la.mean()).exp()
        info['gexp'] = gam
        log(f'L6b row-step exponent {gam}')
    if os.environ.get('V_CEXP'):
        dl = float(os.environ['V_CEXP'])
        done = set()
        for n in list(pl.b):
            if pl.owner.get(n) is None or pl.owner[n] in done:
                continue
            own = pl.owner[n]
            done.add(own)
            lb = pl.b[n].float().clamp_min(1e-30).log()
            nb = (dl * lb + (1.0 - dl) * lb.mean()).exp().to(torch.bfloat16).float()
            for m in pl.groups[own].names:
                pl.b[m] = nb
        info['cexp'] = dl
        log(f'L6c column-step exponent {dl}')
    if os.environ.get('V_FLAT'):
        info['flat'] = flat_alloc(pl, tp, float(os.environ['V_FLAT']), os.environ.get('V_FLAT_OFF', ''), dev, log)
    if os.environ.get('V_ALLOC'):
        fac = json.load(open(os.environ['V_ALLOC']))
        for n, f in fac.items():
            if n in pl.a:
                pl.a[n] = pl.a[n] * float(f)
        info['alloc'] = {k: fac[k] for k in list(fac)[:4]}
        log(f"L6 allocation: {len(fac)} factors from {os.environ['V_ALLOC']}")
    if os.environ.get('V_PRUNE_FILE'):
        hj = json.load(open(os.environ['V_PRUNE_FILE']))
        k = 0
        for lay_s, js in hj.get('pruned', {}).items():
            if not js:
                continue
            lay = int(lay_s)
            idx = torch.tensor(js, device=dev)
            for nm in ('gate_proj', 'up_proj'):
                n = f'model.layers.{lay}.mlp.{nm}.weight'
                w = tp[n].clone()
                w[idx] = 0
                tp[n] = w
                if len(js) % 8 == 0:
                    km = torch.ones(w.shape[0], dtype=torch.bool, device=dev)
                    km[idx] = False
                    sep.ROW_KEEP[n] = km
            dn = f'model.layers.{lay}.mlp.down_proj.weight'
            b_ = pl.b[dn].clone()
            b_[idx.to(b_.device)] *= 10000.0
            pl.b[dn] = b_.to(torch.bfloat16).float()
            k += len(js)
        info['prune_file'] = dict(neurons=k, row_masks=len(sep.ROW_KEEP))
        log(f"prune list from {os.environ['V_PRUNE_FILE']}: {k} MLP neurons at zero bits")
    if float(os.environ.get('V_PRUNE', '0')) > 0:
        frac = float(os.environ['V_PRUNE'])
        lay_rng = os.environ.get('V_PRUNE_LAYERS')
        lo_, hi_ = (int(x) for x in lay_rng.split('-')) if lay_rng else (0, n_layers - 1)
        cand = []
        for lay in range(lo_, hi_ + 1):
            dn = f'model.layers.{lay}.mlp.down_proj.weight'
            g = groups[pl.owner[dn]]
            U = g.U.float()
            hinv_d = U.pow(2).sum(0)
            W = tp[dn].float()
            s = (G[dn].float()[:, None] * W.pow(2)).sum(0) / hinv_d.clamp_min(1e-30)
            cand += [(float(v), lay, j) for j, v in enumerate(s.tolist())]
        by = {}
        if os.environ.get('V_PRUNE_MODE', 'global') == 'perlayer':
            per = {}
            for v, lay, j in cand:
                per.setdefault(lay, []).append((v, j))
            k = 0
            for lay, lst in per.items():
                lst.sort()
                m = int(frac * len(lst))
                by[lay] = [j for _, j in lst[:m]]
                k += m
        else:
            cand.sort()
            k = int(frac * len(cand))
            for _, lay, j in cand[:k]:
                by.setdefault(lay, []).append(j)
        BIG = 10000.0
        for lay, js in by.items():
            idx = torch.tensor(js, device=dev)
            for nm in ('gate_proj', 'up_proj'):
                n = f'model.layers.{lay}.mlp.{nm}.weight'
                w = tp[n].clone()
                w[idx] = 0
                tp[n] = w
            dn = f'model.layers.{lay}.mlp.down_proj.weight'
            b = pl.b[dn].clone()
            b[idx.to(b.device)] = b[idx.to(b.device)] * BIG
            pl.b[dn] = b.to(torch.bfloat16).float()
        info['prune'] = dict(frac=frac, neurons=k, per_layer={l: len(v) for l, v in sorted(by.items())})
        log(f'L1 prune: {k} of {len(cand)} MLP neurons (layers {lo_}-{hi_}); per layer ' + ' '.join((f'{l}:{len(v)}' for l, v in sorted(by.items()))))
    if float(os.environ.get('V_COLDROP', '0')) > 0:
        frac = float(os.environ['V_COLDROP'])
        cand = []
        for own, g in pl.groups.items():
            ms = [n for n in g.names if 'down_proj' not in n]
            if not ms:
                continue
            hinv_d = g.U.float().pow(2).sum(0)
            sc = sum(((G[n].float()[:, None] * tp[n].float().pow(2)).sum(0) for n in ms)) / hinv_d.clamp_min(1e-30)
            cand += [(float(v), own, j) for j, v in enumerate(sc.tolist())]
        by = {}
        if os.environ.get('V_COLDROP_MODE', 'global') == 'pergroup':
            per = {}
            for v, own, j in cand:
                per.setdefault(own, []).append((v, j))
            k = 0
            for own, lst in per.items():
                lst.sort()
                m_ = int(frac * len(lst))
                by[own] = [j for _, j in lst[:m_]]
                k += m_
        else:
            cand.sort()
            k = int(frac * len(cand))
            for _, own, j in cand[:k]:
                by.setdefault(own, []).append(j)
        for own, js in by.items():
            if not js:
                continue
            for n in pl.groups[own].names:
                b_ = pl.b[n].clone()
                b_[torch.tensor(js, device=b_.device)] *= 10000.0
                pl.b[n] = b_.to(torch.bfloat16).float()
        info['coldrop'] = dict(frac=frac, columns=k, of=len(cand))
        log(f'L2-lite column drop: {k} of {len(cand)} input channels (q/k/v, gate/up, o groups) at zero bits')
    if float(os.environ.get('V_HEADS', '0')) > 0:
        frac = float(os.environ['V_HEADS'])
        hd = teacher.config.hidden_size // teacher.config.num_attention_heads
        nh = teacher.config.num_attention_heads
        cand = []
        for lay in range(n_layers):
            on = f'model.layers.{lay}.self_attn.o_proj.weight'
            g = groups[pl.owner[on]]
            hinv_d = g.U.float().pow(2).sum(0)
            sc = (G[on].float()[:, None] * tp[on].float().pow(2)).sum(0) / hinv_d.clamp_min(1e-30)
            cand += [(float(sc[h * hd:(h + 1) * hd].sum()), lay, h) for h in range(nh)]
        cand.sort()
        k = int(frac * len(cand))
        by = {}
        for _, lay, h in cand[:k]:
            by.setdefault(lay, []).append(h)
        for lay, hs in by.items():
            idx = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in hs]).to(dev)
            qn = f'model.layers.{lay}.self_attn.q_proj.weight'
            w = tp[qn].clone()
            w[idx] = 0
            tp[qn] = w
            if f'model.layers.{lay}.self_attn.q_proj.bias' in tp:
                pass
            on = f'model.layers.{lay}.self_attn.o_proj.weight'
            b_ = pl.b[on].clone()
            b_[idx.to(b_.device)] *= 10000.0
            pl.b[on] = b_.to(torch.bfloat16).float()
        info['heads'] = dict(frac=frac, heads=k, of=len(cand))
        log(f'L1b heads: {k} of {len(cand)} query heads at zero bits (o_proj input columns exact zeros)')
    if os.environ.get('V_ROT', '0') == '1':
        import zlib
        import dataclasses
        n_rot = 0
        pl.groups = dict(pl.groups)
        for own, g in list(pl.groups.items()):
            n = g.U.shape[0]
            bs = sep.rot_block(n)
            seed = zlib.crc32(own.encode()) & 2147483647
            UR = sep.rot_fwd(g.U.float(), seed, bs)
            T = torch.linalg.qr(UR.double())[1]
            T = (torch.sign(torch.diagonal(T))[:, None] * T).float()
            pl.groups[own] = dataclasses.replace(g, U=T.contiguous())
            bcol = (torch.diag(T) * math.sqrt(g.tokens)).to(torch.bfloat16).float()
            for nm in g.names:
                tp[nm] = sep.rot_fwd(tp[nm], seed, bs)
                pl.b[nm] = bcol
                sep.POST_ROT[nm] = (seed, bs)
                n_rot += 1
        info['rot'] = dict(matrices=n_rot)
        log(f'L2 rotation: {n_rot} matrices in {len(pl.groups)} groups (randomized block Hadamard, inverse-Gram factors by QR)')
    if os.environ.get('V_VOCAB_RARE') and embed:
        c_s, m_s = os.environ['V_VOCAB_RARE'].split(':')
        cnt = torch.zeros(teacher.config.vocab_size, dtype=torch.long)
        for e in examples:
            cnt += torch.bincount(torch.tensor(e[0], dtype=torch.long), minlength=cnt.numel())
        rare = (cnt > 0) & (cnt < int(c_s))
        a = pl.a[embed].clone()
        a[rare.to(a.device)] *= float(m_s)
        pl.a[embed] = a
        if embed in pl.cap:
            c = pl.cap[embed].clone()
            c[rare.to(c.device)] *= float(m_s)
            pl.cap[embed] = c
        info['vocab_rare'] = dict(rare=int(rare.sum()), below=int(c_s), mult=float(m_s))
        log(f'L5b rare tokens: {int(rare.sum())} seen fewer than {c_s} times, row steps x {m_s}')
    if os.environ.get('V_DROP_LAYERS'):
        lays = [int(x) for x in os.environ['V_DROP_LAYERS'].split(',') if x.strip()]
        for lay in lays:
            for n in list(tp):
                if n.startswith(f'model.layers.{lay}.') and n in pl.a:
                    tp[n] = torch.zeros_like(tp[n])
        info['drop_layers'] = lays
        log(f'depth: layers {lays} dropped (zero codes)')
    vocab_on = bool(os.environ.get('V_VOCAB')) and embed is not None
    if vocab_on:
        seen = torch.zeros(teacher.config.vocab_size, dtype=torch.bool)
        for e in examples:
            seen[torch.tensor(e[0], dtype=torch.long)] = True
        gate = os.environ.get('V_VOCAB_GATE')
        if gate is not None and calib is not None:
            lab = [x for r in calib for x in r['labels'][1:] if x != -100]
            share = sum((1 for x in lab if not bool(seen[x]))) / max(1, len(lab))
            for r in calib:
                seen[torch.tensor(r['input_ids'], dtype=torch.long)] = True
            info['vocab_gate'] = dict(unseen_label_share=share, gate=float(gate), on=share <= float(gate))
            log(f'L5 gate: {100 * share:.4f}% of calibration label tokens are absent from the training data (gate {100 * float(gate):.4f}%): ' + ('on' if share <= float(gate) else 'off'))
            vocab_on = share <= float(gate)
    if vocab_on:
        unseen = ~seen
        info['vocab'] = dict(seen=int(seen.sum()), vocab=int(seen.numel()))
        v = os.environ['V_VOCAB']
        if v == 'zero':
            sep.PLAIN_MASK[embed] = unseen.to(dev)
        elif v == 'mean':
            keep, fill = sep.fill_rows(embed, seen.to(dev), tp[embed])
            sep.PLAIN_FILL[embed] = (keep, fill)
            info['vocab']['kept'] = int(keep.sum())
        else:
            a = pl.a[embed].clone()
            a[unseen.to(a.device)] *= float(v)
            pl.a[embed] = a
            if embed in pl.cap:
                c = pl.cap[embed].clone()
                c[unseen.to(c.device)] *= float(v)
                pl.cap[embed] = c
        log(f'L5 vocab: {int(seen.sum())} of {seen.numel()} tokens seen in the training data; unseen rows {v}')
    return info

@torch.no_grad()
@torch.no_grad()
def flat_alloc(pl, tp: dict, beta: float, off_spec: str, dev, log=print) -> dict:
    offs = {}
    for kv in off_spec.replace('|', ',').split(','):
        if '=' in kv:
            k_, v_ = kv.split('=')
            offs[k_.strip()] = float(v_)
    cls_ = lambda n: n.split('.')[-2].replace('_proj', '')[:4]
    lr, nel = ({}, {})
    for n in list(pl.a):
        if pl.owner.get(n) is None:
            continue
        W = tp[n].to(dev).float()
        S = pl.a[n].to(dev).float()[:, None] * pl.b[n].to(dev).float()[None, :]
        lr[n] = float(torch.log2((W / S).pow(2).mean().sqrt()))
        nel[n] = W.numel()
    lev = sum((lr[n] * nel[n] for n in lr)) / sum(nel.values())
    moved = {}
    for n in lr:
        d = beta * (lr[n] - (lev + offs.get(cls_(n), 0.0)))
        pl.a[n] = pl.a[n] * 2.0 ** d
        moved.setdefault(cls_(n), []).append(d)
    out = {k: round(sum(v) / len(v), 3) for k, v in moved.items()}
    log(f'V_FLAT {beta} (offsets {offs}): mean step change in bits per class ' + ', '.join((f'{k} {v:+.2f}' for k, v in out.items())))
    return out

def vocab_mean(tp: dict, embed: str, examples, calib, gate: float | None, log=print) -> dict:
    v = tp[embed].shape[0]
    seen = torch.zeros(v, dtype=torch.bool)
    for e in examples:
        ids = torch.tensor(e[0], dtype=torch.long)
        seen[ids[(ids >= 0) & (ids < v)]] = True
    info = dict(seen_train=int(seen.sum()), vocab=v)
    if gate is not None and calib is not None:
        lab = [x for r in calib for x in r['labels'][1:] if x != -100]
        share = sum((1 for x in lab if not (0 <= x < v and bool(seen[x])))) / max(1, len(lab))
        info.update(unseen_label_share=share, gate=gate, on=share <= gate)
        if share > gate:
            return info
        for r in calib:
            ids = torch.tensor(r['input_ids'], dtype=torch.long)
            seen[ids[(ids >= 0) & (ids < v)]] = True
    keep, fill = sep.fill_rows(embed, seen.to(tp[embed].device), tp[embed])
    n_out = int((~keep).sum())
    info.update(seen=int(seen.sum()), kept=int(keep.sum()), left_out=n_out)
    if n_out == 0:
        info['on'] = False
        return info
    sep.PLAIN_FILL[embed] = (keep, fill)
    info['on'] = True
    return info

def l6_type(n: str) -> str:
    if '.self_attn.' in n or '.attention.' in n:
        if 'qkv_proj' in n or 'query_key_value' in n:
            return 'qkv'
        if 'q_proj' in n or 'k_proj' in n:
            return 'qk'
        if 'v_proj' in n:
            return 'v'
        if 'o_proj' in n or 'dense' in n:
            return 'o'
        return 'other'
    if 'down_proj' in n:
        return 'down'
    if 'gate_proj' in n or 'up_proj' in n or 'gate_up_proj' in n:
        return 'mlp_in'
    return 'other'

def l6_mode() -> tuple:
    mode = os.environ.get('SEP_L6_GROUPS', '').strip().lower()
    if mode in ('', '0', 'stock', 'off', 'none'):
        return ('stock', 0, 2)
    if mode != 'type':
        raise ValueError(f"SEP_L6_GROUPS={mode!r}: '' / stock or type")
    return ('type', max(0, int(os.environ.get('SEP_L6_FIRST', '2'))), max(1, int(os.environ.get('SEP_L6_BANDS', '2'))))

def l6_group(n: str, n_layers: int, fine: bool=False, mode: tuple | None=None) -> str:
    if 'embed' in n:
        return 'embed'
    if not n.startswith('model.layers.'):
        return 'head'
    lay = int(n.split('.')[2])
    if mode is not None and mode[0] == 'type':
        _, first, bands = mode
        if lay < first:
            band = 'e'
        else:
            k = min(bands - 1, (lay - first) * bands // max(1, n_layers - first))
            band = ('lo', 'hi')[k] if bands == 2 else f'b{k}'
        return f'{l6_type(n)}_{band}'
    if fine:
        c = 'attn' if '.self_attn.' in n else 'gate' if 'gate_proj' in n else 'up' if 'up_proj' in n else 'down'
        return f'{c}_q{4 * lay // n_layers}'
    c = 'attn' if '.self_attn.' in n else 'down' if 'down_proj' in n else 'mlp_in'
    return f"{c}_{('lo' if lay < n_layers // 2 else 'hi')}"

def alloc_from_slopes(base: dict, groups_pts: list, K: float=2.75, lo: float=0.6, hi: float=1.6, all_pts: bool=False) -> tuple:
    import math
    st = sum(base['rows']) / base['r']
    rows = []
    for p in groups_pts:
        dd = [a - b for a, b in zip(p['rows'], base['rows'])]
        n = len(dd)
        dr = sum(dd) / st
        mean = sum(dd) / n
        se = math.sqrt(sum(((d - mean) ** 2 for d in dd)) / max(1, n - 1) * n) / st
        dB = base['bytes'] - p['bytes']
        rows.append(dict(group=p['group'], members=p['members'], dr=dr, se=se, dB=dB, e=dr / dB if dB > 0 and dr > 0 else None))
    if all_pts:
        pos = [x['e'] for x in rows if x['e']]
        for x in rows:
            if x['e'] is None and x['dB'] > 0 and pos:
                x['e'] = min(pos)
    good = [x for x in rows if x['e'] and (all_pts or x['dr'] > 2 * x['se'])]
    g = math.exp(sum((math.log(x['e']) for x in good)) / len(good)) if good else None
    fac = {}
    for x in rows:
        f = min(hi, max(lo, (g / x['e']) ** (1.0 / K))) if g and x in good else 1.0
        x['factor'] = f
        for nm in x['members']:
            fac[nm] = f
    return (fac, rows)

def alloc_summary(path, n_layers: int) -> str:
    import struct
    import zstandard
    with open(path, 'rb') as f:
        assert f.read(4) == b'QKF2'
        hl = struct.unpack('<I', f.read(4))[0]
        h = json.loads(zstandard.ZstdDecompressor().decompress(f.read(hl), max_output_size=1 << 30))
    q = max(1, n_layers // 4)
    bands = ['L0', 'L1-3'] + [f'L{max(4, i * q)}-{min(n_layers, (i + 1) * q) - 1}' for i in range(4) if (i + 1) * q > 4]
    acc = {}
    for r in h['t']:
        if r['k'] in ('raw', 'zero'):
            continue
        nb = sum((r[k][1] for k in ('o', 'l', 'r', 'c', 't', 'q', 'b', 'h', 'mu', 'mag', 'g') if k in r))
        npar = math.prod(r['s'])
        n = r['n']
        if 'embed' in n or not n.startswith('model.layers.'):
            key = ('embed' if 'embed' in n else 'head', '')
        else:
            lay = int(n.split('.')[2])
            b = 'L0' if lay == 0 else 'L1-3' if lay < 4 else next((x for x in bands[2:] if lay <= int(x.split('-')[1])))
            key = (l6_type(n), b)
        a = acc.setdefault(key, [0, 0])
        a[0] += nb
        a[1] += npar
    tot_b, tot_p = (sum((v[0] for v in acc.values())), sum((v[1] for v in acc.values())))
    parts = []
    for t in ('qk', 'qkv', 'v', 'o', 'mlp_in', 'down', 'other'):
        cells = [f'{b} {8 * acc[t, b][0] / acc[t, b][1]:.2f}' for b in bands if (t, b) in acc]
        if cells:
            parts.append(f'{t}: ' + ' '.join(cells))
    for t in ('embed', 'head'):
        if (t, '') in acc:
            parts.append(f"{t} {8 * acc[t, ''][0] / acc[t, ''][1]:.2f}")
    return f'{tot_b / 1000000.0:.1f} MB coded, {8 * tot_b / max(1, tot_p):.3f} b/p; ' + '; '.join(parts)
