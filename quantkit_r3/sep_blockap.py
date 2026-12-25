import os
import random
import time
import torch
from quantkit_r3 import sep
from quantkit_r3.blockwise import _out, cache_inputs
from quantkit_r3.e8 import nearest

def _env(k, d):
    return os.environ.get(k, d)

def settings() -> dict:
    return dict(sec=float(_env('SEP_BLOCKAP_SEC', '20')), steps=int(_env('SEP_BLOCKAP_STEPS', '0')), lr=float(_env('SEP_BLOCKAP_LR', '5e-3')), lr_scale=float(_env('SEP_BLOCKAP_LR_SCALE', '1e-3')), lr_norm=float(_env('SEP_BLOCKAP_NORM_LR', '0')), w=float(_env('SEP_BLOCKAP_W', '2.0')), rows=int(_env('SEP_BLOCKAP_ROWS', '512')), length=int(_env('SEP_BLOCKAP_LEN', '512')), batch=int(_env('SEP_BLOCKAP_BATCH', '16')), hold=float(_env('SEP_BLOCKAP_HOLD', '0.1')), init=_env('SEP_BLOCKAP_INIT', 'codes'), seed=int(_env('SEP_BLOCKAP_SEED', '0')))

class APLinear(torch.nn.Module):

    def __init__(self, q: 'sep.SepLinear', init: str='codes', w: float=2.0, weight=None):
        super().__init__()
        self.q = q
        self.out_features, self.in_features = (q.out_features, q.in_features)
        self.bias = q.bias
        P0 = q.p2.float() * 0.5
        if init == 'weights' and weight is not None:
            ra, cb = q.steps()
            V0 = weight.float().to(P0.device) / (ra[:, None] * cb[None, :])
        else:
            V0 = P0.clone()
        self.register_buffer('lo', P0 - w)
        self.register_buffer('hi', P0 + w)
        self.V = torch.nn.Parameter(V0.clamp(P0 - w, P0 + w))
        self.m = torch.nn.Parameter(q.scale.detach().float().clone())

    def codes(self) -> torch.Tensor:
        with torch.no_grad():
            return (2.0 * nearest(self.V)).round().to(torch.int16)

    def weight_now(self):
        P = nearest(self.V.detach())
        Ph = self.V + (P - self.V).detach()
        m = self.m.clamp(*sep.MULT_LIMIT)
        o = self.out_features
        return Ph * (self.q.a * m[:o])[:, None] * (self.q.b * m[o:])[None, :]

    def forward(self, x):
        b = None if self.bias is None else self.bias.to(x.dtype)
        return torch.nn.functional.linear(x, self.weight_now().to(x.dtype), b)

    @torch.no_grad()
    def project(self):
        self.V.data = torch.minimum(torch.maximum(self.V.data, self.lo), self.hi)
        self.m.data.clamp_(*sep.MULT_LIMIT)

    @torch.no_grad()
    def export(self) -> dict:
        new = self.codes()
        moved = new != self.q.p2
        far = (new.int() - self.q.p2.int()).abs() > 2
        self.q.p2.copy_(new)
        self.q.scale.data.copy_(self.m.data.clamp(*sep.MULT_LIMIT))
        self.q.cached = None
        if hasattr(self.q, '_p8c'):
            self.q._p8c = None
        return dict(moved=int(moved.sum()), far=int(far.sum()), total=moved.numel())

def _samples(examples, rows, length, seed):
    rng = random.Random(seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    out = []
    for k in idx[:rows]:
        ids = examples[k][0][:length]
        if len(ids) >= 2:
            out.append(torch.tensor(ids, dtype=torch.long)[None, :])
    return out

def _pad(xs):
    L = max((h.shape[1] for h, _ in xs))
    H = torch.zeros(len(xs), L, xs[0][0].shape[2], dtype=xs[0][0].dtype, device=xs[0][0].device)
    M = torch.zeros(len(xs), L, dtype=torch.bool, device=H.device)
    for r, (h, _) in enumerate(xs):
        H[r, :h.shape[1]] = h[0]
        M[r, :h.shape[1]] = True
    kw = max(xs, key=lambda x: x[0].shape[1])[1]
    return (H, M, kw)

def run_layer(layer, H, kw, chunk=8):
    return torch.cat([_out(layer(H[a:a + chunk], **kw)) for a in range(0, H.shape[0], chunk)])

def block_ap(student, teacher, ql: dict, examples, log=print, cfg: dict | None=None) -> dict:
    cfg = cfg or settings()
    t_all = time.time()
    samples = _samples(examples, cfg['rows'], cfg['length'], cfg['seed'])
    xs_t = cache_inputs(teacher, samples)
    xs_s = cache_inputs(student, samples)
    Ht, M, kw_t = _pad(xs_t)
    Hs, _, kw = _pad(xs_s)
    del xs_t, xs_s
    tw = {n: p for n, p in teacher.named_parameters()}
    rng = torch.Generator().manual_seed(cfg['seed'])
    n_all = Hs.shape[0]
    n_hold = int(round(cfg.get('hold', 0.0) * n_all)) if n_all > 1 else 0
    perm = torch.randperm(n_all, generator=torch.Generator().manual_seed(cfg['seed'] + 1))
    fit_idx, hold_idx = (perm[n_hold:], perm[:n_hold])
    layers_s, layers_t = (student.model.layers, teacher.model.layers)
    report = []
    for li in range(len(layers_s)):
        layer, tl = (layers_s[li], layers_t[li])
        with torch.no_grad():
            Yt = run_layer(tl, Ht, kw_t)
            norm2 = (Yt.float().pow(2).mean(-1) * M).sum(1) / M.sum(1)
        prefix = f'model.layers.{li}.'
        swaps = {}
        for n, q in ql.items():
            if n.startswith(prefix):
                sub = n[len(prefix):-len('.weight')]
                parent, leaf = sub.rsplit('.', 1)
                ap = APLinear(q, cfg['init'], cfg['w'], tw.get(n))
                setattr(layer.get_submodule(parent), leaf, ap)
                swaps[n] = (parent, leaf, ap)
        if not swaps:
            with torch.no_grad():
                Hs, Ht = (run_layer(layer, Hs, kw), Yt)
            continue
        for p in layer.parameters():
            p.requires_grad_(False)
        lat = [ap.V for _, _, ap in swaps.values()]
        mul = [ap.m for _, _, ap in swaps.values()]
        for p in lat + mul:
            p.requires_grad_(True)
        norms = [p for nm, p in layer.named_parameters() if 'norm' in nm] if cfg['lr_norm'] > 0 else []
        masters = [p.detach().float().clone().requires_grad_(True) for p in norms]
        groups = [{'params': lat, 'lr': cfg['lr']}, {'params': mul, 'lr': cfg['lr_scale']}]
        if masters:
            groups.append({'params': masters, 'lr': cfg['lr_norm']})
        opt = torch.optim.Adam(groups, betas=(0.9, 0.95))

        def loss_on(rows):
            if masters:
                for p, mp in zip(norms, masters):
                    p.data.copy_(mp.data.to(p.dtype))
            y = run_layer(layer, Hs[rows], kw)
            e = (y.float() - Yt[rows].float()).pow(2).mean(-1) * M[rows]
            return (e.sum(1) / M[rows].sum(1) / norm2[rows].clamp_min(1e-12)).mean()

        def full_loss(idx):
            if len(idx) == 0:
                return float('nan')
            with torch.no_grad():
                return float(sum((loss_on(idx[a:a + 8]) * len(idx[a:a + 8]) for a in range(0, len(idx), 8))) / len(idx))
        loss0, hold0 = (full_loss(fit_idx), full_loss(hold_idx))
        t0, step = (time.time(), 0)
        while (cfg['steps'] <= 0 or step < cfg['steps']) and (cfg['steps'] > 0 or time.time() - t0 < cfg['sec']):
            rows = fit_idx[torch.randperm(len(fit_idx), generator=rng)[:cfg['batch']]]
            opt.zero_grad(set_to_none=True)
            if masters:
                for p in norms:
                    p.requires_grad_(True)
            loss = loss_on(rows)
            loss.backward()
            if masters:
                for p, mp in zip(norms, masters):
                    mp.grad = None if p.grad is None else p.grad.float()
                    p.grad = None
            opt.step()
            for _, _, ap in swaps.values():
                ap.project()
            step += 1
            if step == 1:
                t0 = time.time()
        loss1, hold1 = (full_loss(fit_idx), full_loss(hold_idx))
        mv = dict(moved=0, far=0, total=0)
        for n, (parent, leaf, ap) in swaps.items():
            r = ap.export()
            for k in mv:
                mv[k] += r[k]
            setattr(layer.get_submodule(parent), leaf, ap.q)
        if masters:
            with torch.no_grad():
                for p, mp in zip(norms, masters):
                    p.data.copy_(mp.data.to(p.dtype))
                    p.requires_grad_(False)
        with torch.no_grad():
            for q in (ql[n] for n in swaps):
                q.cached = None
            Hs, Ht = (run_layer(layer, Hs, kw), Yt)
            loss_exp = float((((Hs.float() - Yt.float()).pow(2).mean(-1) * M).sum(1) / M.sum(1) / norm2.clamp_min(1e-12)).mean())
        report.append(dict(layer=li, loss0=loss0, loss1=loss1, hold0=hold0, hold1=hold1, loss_exported=loss_exp, steps=step, **mv))
        log(f"sep Block-AP layer {li}: block loss {loss0:.5f} -> {loss1:.5f}, held-out rows {hold0:.5f} -> {hold1:.5f} (exported, all rows on the quantised prefix {loss_exp:.5f}) in {step} steps; codes moved {mv['moved'] / max(mv['total'], 1):.2%} (more than one level {mv['far'] / max(mv['total'], 1):.3%})")
    return dict(layers=report, seconds=time.time() - t_all)
