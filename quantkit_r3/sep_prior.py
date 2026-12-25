import os
import re
EMB_MARK = 'embed_tokens'
HEAD = 'lm_head.weight'
EMB_STEP_MULT = 0.6

def emb_default_for(huge: bool, vocab_auto: bool=False) -> float:
    return EMB_STEP_MULT if huge and (not vocab_auto) else 1.0

def rules_from_env(emb_default: float=1.0) -> list:
    out = []
    h = os.environ.get('SEP_HEAD_STEP_MULT', '').strip()
    e = os.environ.get('SEP_EMB_STEP_MULT', '').strip() or (repr(float(emb_default)) if float(emb_default) != 1.0 else '')
    if h and float(h) != 1.0:
        out.append(('set', re.compile('^' + re.escape(HEAD) + '$'), float(h), float(h)))
    if e and float(e) != 1.0:
        out.append(('set', re.compile(re.escape(EMB_MARK)), float(e), float(e)))
    for part in os.environ.get('SEP_STEP_PRIOR', '').split(';'):
        part = part.strip()
        if not part:
            continue
        lhs, rhs = part.rsplit('=', 1)
        if lhs.startswith('ramp:'):
            f0, f1 = (float(x) for x in rhs.split(':'))
            out.append(('ramp', re.compile(lhs[len('ramp:'):]), f0, f1))
        else:
            out.append(('set', re.compile(lhs), float(rhs), float(rhs)))
    return out

def _layer(name: str):
    p = name.split('.')
    if len(p) > 3 and p[0] == 'model' and (p[1] == 'layers') and p[2].isdigit():
        return int(p[2])
    return None

def factors(names, n_layers: int, rules: list) -> dict:
    out = {}
    for kind, rx, f0, f1 in rules:
        for n in names:
            if not rx.search(n):
                continue
            if kind == 'ramp':
                lay = _layer(n)
                if lay is None:
                    continue
                f = f0 + (f1 - f0) * (lay / max(1, n_layers - 1))
            else:
                f = f0
            out[n] = out.get(n, 1.0) * f
    return out

def apply(pl, n_layers: int, log=print, emb_default: float=1.0) -> dict:
    rules = rules_from_env(emb_default)
    if not rules:
        return {}
    fac = factors(list(pl.a), n_layers, rules)
    for n, f in fac.items():
        pl.a[n] = pl.a[n] * f
    caps = getattr(pl, 'cap', {})
    if not os.environ.get('SEP_EMB_STEP_MULT', '').strip() and float(emb_default) > 1.0:
        for n in fac:
            if EMB_MARK in n and n in caps:
                caps[n] = caps[n] * float(emb_default)
    if fac:
        vals = sorted(fac.values())
        log(f"sep step prior: {len(fac)} of {len(pl.a)} coded matrices scaled (factor {vals[0]:.3f}..{vals[-1]:.3f}); rules: head {os.environ.get('SEP_HEAD_STEP_MULT', '-')}, embedding {os.environ.get('SEP_EMB_STEP_MULT', '').strip() or ('%g (default)' % emb_default if float(emb_default) != 1.0 else '-')}, SEP_STEP_PRIOR {os.environ.get('SEP_STEP_PRIOR', '-')!r}")
    else:
        log('sep step prior: rules set but no coded matrix matched')
    return fac
