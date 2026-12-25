"""Zero-bit and allocation variants of the sep plan (2x plan, 11-29), shared by dev/sep_curve.py (untrained
curves) and dev/sep_run.py (the flow, e.g. stage-3 recovery on pruned starts). Each acts on the plan's steps or on a
copy of the teacher's weights; the artifact format is unchanged (exact zero codes ride the existing coder).
  V_GEXP=gamma        L6b: row steps a^gamma within each matrix (geometric mean kept)
  V_CEXP=delta        L6c: column steps b^delta within each group (geometric mean kept)
  V_ALLOC=FILE.json   L6: {weight name: factor on its row steps}
  V_PRUNE=frac        L1: MLP neurons (OBS score of the down column): gate/up rows zeroed, down column at a huge step
  V_PRUNE_LAYERS=a-b  L1 only in those layers
  V_PRUNE_MODE=perlayer  L1 with the same share in every layer (ranked within it), not one global ranking
  V_COLDROP=frac      L2-lite: input channels of q/k/v, gate/up, o groups at a huge column step (exact zeros)
  V_HEADS=frac        L1b: query heads: q rows zeroed, o_proj input columns at a huge step
  V_ROT=1             L2: randomized block-Hadamard rotation of each group's inputs (the decoder rotates back)
  V_VOCAB_GATE=share  L5 only when at most that share of the calibration's label tokens is absent from the training
                      data (calibration tokens then count as seen)
  V_DROP_LAYERS=i,j   depth: those decoder layers at zero bits (identity on the residual)
  V_VOCAB_RARE=C:M    L5b: tokens seen fewer than C times: row steps x M
  V_VOCAB=mult|zero|mean  L5: embedding rows of tokens absent from the training data at mult x their step, exact zeros,
                      or (mean) not coded at all and decoded as their mean row (kind e8m)
"""
import json
import math
import os

import torch

from quantkit_c72 import sep

KEYS = ("V_PRUNE_FILE", "V_ROT", "V_GEXP", "V_CEXP", "V_ALLOC", "V_COLDROP", "V_COLDROP_MODE", "V_HEADS", "V_PRUNE", "V_PRUNE_LAYERS", "V_PRUNE_MODE", "V_VOCAB", "V_VOCAB_RARE", "V_VOCAB_GATE", "V_DROP_LAYERS")


def active() -> bool:
    return any(os.environ.get(k) for k in KEYS)


@torch.no_grad()
def apply(pl, tp: dict, groups: dict, G: dict, teacher, examples, embed, log=print, calib=None) -> dict:
    """Apply the V_* variants in place to the plan `pl` and the weight dict `tp` (entries replaced by modified copies,
    the teacher's tensors untouched). Returns a summary."""
    dev = next(teacher.parameters()).device
    n_layers = len(teacher.model.layers)
    info = {}
    if os.environ.get("V_GEXP"):  # L6b: row steps a^gamma (a ~ G^-1/2 from the plan), each matrix's geometric mean kept
        gam = float(os.environ["V_GEXP"])
        for n in list(pl.a):
            a = pl.a[n].float().clamp_min(1e-30)
            la = a.log()
            pl.a[n] = (gam * la + (1.0 - gam) * la.mean()).exp()
        info["gexp"] = gam
        log(f"L6b row-step exponent {gam}")
    if os.environ.get("V_CEXP"):  # L6c: column steps b^delta (b ~ diag U from the plan), each group's geometric mean kept
        dl = float(os.environ["V_CEXP"])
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
        info["cexp"] = dl
        log(f"L6c column-step exponent {dl}")
    if os.environ.get("V_ALLOC"):  # L6
        fac = json.load(open(os.environ["V_ALLOC"]))
        for n, f in fac.items():
            if n in pl.a:
                pl.a[n] = pl.a[n] * float(f)
        info["alloc"] = {k: fac[k] for k in list(fac)[:4]}
        log(f"L6 allocation: {len(fac)} factors from {os.environ['V_ALLOC']}")
    if os.environ.get("V_PRUNE_FILE"):  # prune + heal (dev/heal.py): its neuron list; gate/up rows are zero in the healed
        # weights already, the down columns get a huge step (exact zero codes)
        hj = json.load(open(os.environ["V_PRUNE_FILE"]))
        k = 0
        for lay_s, js in hj.get("pruned", {}).items():
            if not js:
                continue
            lay = int(lay_s)
            idx = torch.tensor(js, device=dev)
            for nm in ("gate_proj", "up_proj"):
                n = f"model.layers.{lay}.mlp.{nm}.weight"
                w = tp[n].clone()
                w[idx] = 0
                tp[n] = w
                if len(js) % 8 == 0:  # the dead rows not coded at all (kind e8m: a bitmap and a zero fill row)
                    km = torch.ones(w.shape[0], dtype=torch.bool, device=dev)
                    km[idx] = False
                    sep.ROW_KEEP[n] = km
            dn = f"model.layers.{lay}.mlp.down_proj.weight"
            b_ = pl.b[dn].clone()
            b_[idx.to(b_.device)] *= 1e4
            pl.b[dn] = b_.to(torch.bfloat16).float()
            k += len(js)
        info["prune_file"] = dict(neurons=k, row_masks=len(sep.ROW_KEEP))
        log(f"prune list from {os.environ['V_PRUNE_FILE']}: {k} MLP neurons at zero bits")
    if float(os.environ.get("V_PRUNE", "0")) > 0:  # L1
        frac = float(os.environ["V_PRUNE"])
        lay_rng = os.environ.get("V_PRUNE_LAYERS")
        lo_, hi_ = (int(x) for x in lay_rng.split("-")) if lay_rng else (0, n_layers - 1)
        cand = []
        for lay in range(lo_, hi_ + 1):
            dn = f"model.layers.{lay}.mlp.down_proj.weight"
            g = groups[pl.owner[dn]]
            U = g.U.float()
            hinv_d = U.pow(2).sum(0)  # [H^-1]_jj = sum_k U_kj^2 (H^-1 = U^T U)
            W = tp[dn].float()
            s = (G[dn].float()[:, None] * W.pow(2)).sum(0) / hinv_d.clamp_min(1e-30)  # OBS cost of removing column j
            cand += [(float(v), lay, j) for j, v in enumerate(s.tolist())]
        by = {}
        if os.environ.get("V_PRUNE_MODE", "global") == "perlayer":  # the same share in every layer, ranked within it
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
        BIG = 1e4
        for lay, js in by.items():
            idx = torch.tensor(js, device=dev)
            for nm in ("gate_proj", "up_proj"):
                n = f"model.layers.{lay}.mlp.{nm}.weight"
                w = tp[n].clone()
                w[idx] = 0
                tp[n] = w
            dn = f"model.layers.{lay}.mlp.down_proj.weight"
            b = pl.b[dn].clone()
            b[idx.to(b.device)] = b[idx.to(b.device)] * BIG
            pl.b[dn] = b.to(torch.bfloat16).float()
        info["prune"] = dict(frac=frac, neurons=k, per_layer={l: len(v) for l, v in sorted(by.items())})
        log(f"L1 prune: {k} of {len(cand)} MLP neurons (layers {lo_}-{hi_}); per layer " + " ".join(f"{l}:{len(v)}" for l, v in sorted(by.items())))
    if float(os.environ.get("V_COLDROP", "0")) > 0:  # L2-lite: input channels below the water level, zero bits
        frac = float(os.environ["V_COLDROP"])
        cand = []
        for own, g in pl.groups.items():
            ms = [n for n in g.names if "down_proj" not in n]
            if not ms:
                continue
            hinv_d = g.U.float().pow(2).sum(0)
            sc = sum((G[n].float()[:, None] * tp[n].float().pow(2)).sum(0) for n in ms) / hinv_d.clamp_min(1e-30)
            cand += [(float(v), own, j) for j, v in enumerate(sc.tolist())]
        by = {}
        if os.environ.get("V_COLDROP_MODE", "global") == "pergroup":  # the same share in every group (the global
            # ranking put 1425 of layer 0's 1536 gate/up inputs at zero: G underweights the first layers)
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
                b_[torch.tensor(js, device=b_.device)] *= 1e4
                pl.b[n] = b_.to(torch.bfloat16).float()
        info["coldrop"] = dict(frac=frac, columns=k, of=len(cand))
        log(f"L2-lite column drop: {k} of {len(cand)} input channels (q/k/v, gate/up, o groups) at zero bits")
    if float(os.environ.get("V_HEADS", "0")) > 0:  # L1b: attention (query) heads at zero bits
        frac = float(os.environ["V_HEADS"])
        hd = teacher.config.hidden_size // teacher.config.num_attention_heads
        nh = teacher.config.num_attention_heads
        cand = []
        for lay in range(n_layers):
            on = f"model.layers.{lay}.self_attn.o_proj.weight"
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
            qn = f"model.layers.{lay}.self_attn.q_proj.weight"
            w = tp[qn].clone()
            w[idx] = 0
            tp[qn] = w
            if f"model.layers.{lay}.self_attn.q_proj.bias" in tp:
                pass  # the q bias of a pruned head stays: its scores still exist, their values get zero weight in o
            on = f"model.layers.{lay}.self_attn.o_proj.weight"
            b_ = pl.b[on].clone()
            b_[idx.to(b_.device)] *= 1e4
            pl.b[on] = b_.to(torch.bfloat16).float()
        info["heads"] = dict(frac=frac, heads=k, of=len(cand))
        log(f"L1b heads: {k} of {len(cand)} query heads at zero bits (o_proj input columns exact zeros)")
    if os.environ.get("V_ROT", "0") == "1":  # L2: randomized block-Hadamard incoherence rotation of every group's inputs
        import zlib

        import dataclasses

        n_rot = 0
        pl.groups = dict(pl.groups)  # the stats' groups are shared (other variants): rotated copies only in this plan
        for own, g in list(pl.groups.items()):
            n = g.U.shape[0]
            bs = sep.rot_block(n)
            seed = zlib.crc32(own.encode()) & 0x7FFFFFFF
            UR = sep.rot_fwd(g.U.float(), seed, bs)  # rows of U times R: (UR)^T (UR) = R^T H^-1 R
            T = torch.linalg.qr(UR.double())[1]
            T = (torch.sign(torch.diagonal(T))[:, None] * T).float()  # T^T T unchanged; positive diagonal
            pl.groups[own] = dataclasses.replace(g, U=T.contiguous())
            bcol = (torch.diag(T) * math.sqrt(g.tokens)).to(torch.bfloat16).float()
            for nm in g.names:
                tp[nm] = sep.rot_fwd(tp[nm], seed, bs)
                pl.b[nm] = bcol
                sep.POST_ROT[nm] = (seed, bs)
                n_rot += 1
        info["rot"] = dict(matrices=n_rot)
        log(f"L2 rotation: {n_rot} matrices in {len(pl.groups)} groups (randomized block Hadamard, inverse-Gram factors by QR)")
    if os.environ.get("V_VOCAB_RARE") and embed:  # L5b: tokens seen fewer than C times in the training data, steps x M
        c_s, m_s = os.environ["V_VOCAB_RARE"].split(":")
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
        info["vocab_rare"] = dict(rare=int(rare.sum()), below=int(c_s), mult=float(m_s))
        log(f"L5b rare tokens: {int(rare.sum())} seen fewer than {c_s} times, row steps x {m_s}")
    if os.environ.get("V_DROP_LAYERS"):  # NAS/depth: whole decoder layers at zero bits (o_proj = down_proj = 0: the layer
        # passes the residual through; the decoded shapes stay the same)
        lays = [int(x) for x in os.environ["V_DROP_LAYERS"].split(",") if x.strip()]
        for lay in lays:
            for n in list(tp):
                if n.startswith(f"model.layers.{lay}.") and n in pl.a:
                    tp[n] = torch.zeros_like(tp[n])
        info["drop_layers"] = lays
        log(f"depth: layers {lays} dropped (zero codes)")
    vocab_on = bool(os.environ.get("V_VOCAB")) and embed is not None
    if vocab_on:  # L5
        seen = torch.zeros(teacher.config.vocab_size, dtype=torch.bool)
        for e in examples:
            seen[torch.tensor(e[0], dtype=torch.long)] = True
        gate = os.environ.get("V_VOCAB_GATE")
        if gate is not None and calib is not None:  # the task's own calibration decides: target tokens absent from the
            # training data above `gate` (share of label positions) -> no L5 (t9ba1 0.27%: catastrophic; t26a8 0.003%: -3.7%)
            lab = [x for r in calib for x in r["labels"][1:] if x != -100]
            share = sum(1 for x in lab if not bool(seen[x])) / max(1, len(lab))
            for r in calib:  # tokens of the calibration count as seen
                seen[torch.tensor(r["input_ids"], dtype=torch.long)] = True
            info["vocab_gate"] = dict(unseen_label_share=share, gate=float(gate), on=share <= float(gate))
            log(f"L5 gate: {100 * share:.4f}% of calibration label tokens are absent from the training data (gate {100 * float(gate):.4f}%): "
                + ("on" if share <= float(gate) else "off"))
            vocab_on = share <= float(gate)
    if vocab_on:
        unseen = ~seen
        info["vocab"] = dict(seen=int(seen.sum()), vocab=int(seen.numel()))
        v = os.environ["V_VOCAB"]
        if v == "zero":
            sep.PLAIN_MASK[embed] = unseen.to(dev)
        elif v == "mean":  # kind e8m: only the seen rows coded, the others = their mean (exp(mean) <= mean exp)
            keep, fill = sep.fill_rows(embed, seen.to(dev), tp[embed])
            sep.PLAIN_FILL[embed] = (keep, fill)
            info["vocab"]["kept"] = int(keep.sum())
        else:
            a = pl.a[embed].clone()
            a[unseen.to(a.device)] *= float(v)
            pl.a[embed] = a
            if embed in pl.cap:  # the row cap scales with them (else it clamps them back)
                c = pl.cap[embed].clone()
                c[unseen.to(c.device)] *= float(v)
                pl.cap[embed] = c
        log(f"L5 vocab: {int(seen.sum())} of {seen.numel()} tokens seen in the training data; unseen rows {v}")

    return info


@torch.no_grad()
def vocab_mean(tp: dict, embed: str, examples, calib, gate: float | None, log=print) -> dict:
    """L5 (V_VOCAB=mean with the V_VOCAB_GATE gate) for the container path (quantkit_c72.sep_freeform), as apply() does it:
    rows of the embedding whose token never occurs in the training examples are left out of the code (kind e8mx) and
    decode to their mean row; the gate: when more than `gate` of the calibration's label tokens are absent from the
    training data, nothing changes (the calibration's tokens count as seen otherwise). Sets sep.PLAIN_FILL[embed]."""
    v = tp[embed].shape[0]
    seen = torch.zeros(v, dtype=torch.bool)
    for e in examples:
        ids = torch.tensor(e[0], dtype=torch.long)
        seen[ids[(ids >= 0) & (ids < v)]] = True
    info = dict(seen_train=int(seen.sum()), vocab=v)
    if gate is not None and calib is not None:
        lab = [x for r in calib for x in r["labels"][1:] if x != -100]
        share = sum(1 for x in lab if not (0 <= x < v and bool(seen[x]))) / max(1, len(lab))
        info.update(unseen_label_share=share, gate=gate, on=share <= gate)
        if share > gate:
            return info
        for r in calib:
            ids = torch.tensor(r["input_ids"], dtype=torch.long)
            seen[ids[(ids >= 0) & (ids < v)]] = True
    keep, fill = sep.fill_rows(embed, seen.to(tp[embed].device), tp[embed])
    n_out = int((~keep).sum())
    info.update(seen=int(seen.sum()), kept=int(keep.sum()), left_out=n_out)
    if n_out == 0:  # every row coded: nothing to gain (and no rows to average)
        info["on"] = False
        return info
    sep.PLAIN_FILL[embed] = (keep, fill)
    info["on"] = True
    return info


def l6_group(n: str, n_layers: int, fine: bool = False) -> str:
    """L6 groups: {attn, mlp_in, down} x depth halves + embed; fine: {attn, gate, up, down} x depth quarters + embed."""
    if "embed" in n:
        return "embed"
    if not n.startswith("model.layers."):  # an untied head (coded in the container path)
        return "head"
    lay = int(n.split(".")[2])
    if fine:
        c = "attn" if ".self_attn." in n else "gate" if "gate_proj" in n else "up" if "up_proj" in n else "down"
        return f"{c}_q{4 * lay // n_layers}"
    c = "attn" if ".self_attn." in n else "down" if "down_proj" in n else "mlp_in"
    return f"{c}_{'lo' if lay < n_layers // 2 else 'hi'}"


def alloc_from_slopes(base: dict, groups_pts: list, K: float = 2.75, lo: float = 0.6, hi: float = 1.6, all_pts: bool = False) -> tuple:
    """L6 factors from slope measurements: base = dict(rows=[per-row losses], bytes, r), groups_pts = [dict(group,
    members, rows, bytes)] (each group's steps x f). Paired r rise dr and its SE per group, bytes saved dB, marginal
    cost e = dr / dB; equal marginal cost: f_g = (gmean(e) / e_g)^(1/K), clamped; a group under 2 paired SE keeps 1
    (all_pts: every point estimate, dr <= 0 taken as the cheapest seen). Returns ({name: factor}, table rows)."""
    import math

    st = sum(base["rows"]) / base["r"]
    rows = []
    for p in groups_pts:
        dd = [a - b for a, b in zip(p["rows"], base["rows"])]
        n = len(dd)
        dr = sum(dd) / st
        mean = sum(dd) / n
        se = math.sqrt(sum((d - mean) ** 2 for d in dd) / max(1, n - 1) * n) / st
        dB = base["bytes"] - p["bytes"]
        rows.append(dict(group=p["group"], members=p["members"], dr=dr, se=se, dB=dB, e=dr / dB if dB > 0 and dr > 0 else None))
    if all_pts:
        pos = [x["e"] for x in rows if x["e"]]
        for x in rows:
            if x["e"] is None and x["dB"] > 0 and pos:
                x["e"] = min(pos)
    good = [x for x in rows if x["e"] and (all_pts or x["dr"] > 2 * x["se"])]
    g = math.exp(sum(math.log(x["e"]) for x in good) / len(good)) if good else None
    fac = {}
    for x in rows:
        f = min(hi, max(lo, (g / x["e"]) ** (1.0 / K))) if g and x in good else 1.0
        x["factor"] = f
        for nm in x["members"]:
            fac[nm] = f
    return fac, rows
