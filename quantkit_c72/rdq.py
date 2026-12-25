"""Rate-distortion quantisation for the freeform track: uniform integer levels with one learned step per output row,
trained straight-through with a decoupled pull toward zero, then entropy coded. At about 1-2 bits per weight a uniform
quantiser plus an entropy coder is close to the best scalar quantiser, and per-row steps cost almost nothing."""

import os

import torch

from quantkit_c72.qat import QLinear
from quantkit_c72.quant import GroupQuant


def rd_init(w: torch.Tensor, alpha: float, k: int = 63, group: int | None = None) -> GroupQuant:
    """Step = alpha x rms per row (or per group); levels clamped to [-k, k]."""
    o, i = w.shape
    g = group or i
    wg = w.float().view(o, i // g, g)
    s = (wg.pow(2).mean(-1, keepdim=True).sqrt() * alpha).to(torch.bfloat16).float().clamp_min(1e-8)
    q = (wg / s).round().clamp(-k, k)
    return GroupQuant(q.view(o, i).to(torch.int8), s.squeeze(-1).to(torch.bfloat16), torch.zeros(o, i // g, dtype=torch.int8, device=w.device), 8, g)


class RDExport:
    """Levels, row steps and column steps of one trained tensor (CPU); dequant() is what the decoder produces."""

    def __init__(self, q, scale, col):
        self.q, self.scale, self.col = q, scale, col  # int8 [o, i], bf16 [o, 1], float [i] or None
        self.bits, self.group_size, self.zero = 8, q.shape[1], None

    def levels(self):
        return self.q

    def dequant(self):
        w = self.q.float() * self.scale.float()
        return w if self.col is None else w * self.col.float()


class RDLinear(QLinear):
    lattice = None  # "e8": the levels are E8 points of 8-row stripes (quantkit_c72.e8), set where the layer is built

    def __init__(self, lin, gq, k: int = 63, dead: float = 0.0):
        super().__init__(lin, gq)
        self.lo, self.hi, self.dead = -k, k, dead

    def _steps(self) -> torch.Tensor:
        S = self.scale.to(torch.bfloat16).float()
        return S * self.col.reshape(1, -1) if self.col is not None else S

    def quantised_weight(self) -> torch.Tensor:
        if self.lattice == "e8":
            if self.cached is not None:
                return self.cached
            from quantkit_c72.e8 import STE

            # bf16 as the scalar path (_FakeQuant): the latent is float32 and the activations bf16 (8B te54d block-wise
            # crashed "mat1 and mat2 ... BFloat16 != float" and fell back to the block_run path).
            return STE.apply(self.weight, self._steps()).to(torch.bfloat16)
        return super().quantised_weight()

    def begin_step(self) -> None:
        """E8 layers take the scalar layers' protocol: the step's fake-quantised weight is a bf16 leaf whose gradient the
        fused update (FusedLatentAdam, block-wise and train()) or end_step() turns into the latent's. Without it the
        fused paths found no q.cached (8B block-wise and 1.5B QAT both crashed with E8 on and fell back). The fused
        update's straight-through range |x| <= 63.5 differs from E8's |V| <= 62.5 only beyond 62.5 (no level gets there
        at ~2 bits); the step gradient it leaves is cleared (train(): steps frozen, as STE gives them none)."""
        if self.lattice == "e8":
            with torch.no_grad():
                if self.weight.is_cuda and os.environ.get("SN56_E8_KERNEL", "1") == "1":
                    from quantkit_c72.e8_triton import e8_fq, triton

                    from quantkit_c72.e8 import K as _K

                    w = e8_fq(self.weight, self.scale, self.col, lim=float(_K - 1)) if triton is not None else None
                else:
                    w = None
                if w is None:  # the torch reference (CPU, or no Triton): the same arithmetic, bit for bit
                    from quantkit_c72.e8 import quantise

                    S = self._steps()
                    w = (quantise(self.weight.float() / S) * S).to(torch.bfloat16)
            self.cached = w.requires_grad_(True)
            return
        super().begin_step()

    def end_step(self) -> None:
        if self.lattice == "e8":
            from quantkit_c72.e8 import K

            g, self.cached = (None if self.cached is None else self.cached.grad), None
            if g is not None:
                with torch.no_grad():
                    inside = (self.weight.float() / self._steps()).abs() <= K - 0.5
                    self.weight.grad = g.float() * inside
                    self.scale.grad = torch.zeros_like(self.scale)
            return
        super().end_step()

    @torch.no_grad()
    def points(self) -> torch.Tensor:
        from quantkit_c72.e8 import quantise

        return quantise(self.weight.float() / self._steps())

    @torch.no_grad()
    def export(self) -> RDExport:
        return RDExport(self.levels().cpu(), self.scale.detach().to(torch.bfloat16).cpu(), None if self.col is None else self.col.cpu())

    @torch.no_grad()
    def levels(self) -> torch.Tensor:
        o, i = self.weight.shape
        sb = self.scale.to(torch.bfloat16).float()
        x = self.weight.float().view(o, sb.shape[1], -1) / sb.unsqueeze(-1)
        if self.col is not None:
            x = x / self.col
        if self.dead:
            x = x - torch.sign(x) * self.dead
        return x.round().clamp(self.lo, self.hi).view(o, i).to(torch.int8)


def level_bits(q) -> float:
    """Size estimate (bits) of a trained layer's levels: scalar entropy, or the E8 estimate for E8 layers."""
    if getattr(q, "lattice", None) == "e8":
        from quantkit_c72.e8 import size_bits

        return size_bits(q.points())
    return entropy_bits(q.levels())


def entropy_bits(q: torch.Tensor) -> float:
    """Zeroth-order entropy of the levels, in bits for the whole tensor."""
    c = torch.bincount((q.flatten().to(torch.int64) + 128), minlength=256).double()
    p = c[c > 0] / c.sum()
    return float(-(p * p.log2()).sum() * c.sum())


@torch.no_grad()
def shrink(mods, kappa: float) -> None:
    """Decoupled L1 pull on W / step: move every latent toward zero by kappa steps' fraction, never past it."""
    for m in mods:
        o, i = m.weight.shape
        t = (kappa * m.scale.data).unsqueeze(-1)
        w = m.weight.data.view(o, m.scale.shape[1], -1)
        w.sub_(torch.maximum(torch.minimum(w, t), -t))


class _Rows(torch.autograd.Function):
    """table[idx] where only the trained (seen) rows carry a gradient, accumulated compactly: forward reads the full
    table (base with the seen rows' current levels written in place), backward adds the gradient of every looked-up
    seen row into a [n_seen, dim] float32 tensor (pos_of: vocabulary id -> seen position, -1 for unseen). No full-table
    clone and no dense vocabulary-sized gradient per step (8B freeform: ~4 GB less per step for its two tables)."""

    @staticmethod
    def forward(ctx, idx, q, base, pos_of):
        ctx.save_for_backward(idx, pos_of)
        ctx.n = q.shape[0]
        return base.index_select(0, idx.reshape(-1)).view(*idx.shape, base.shape[1])

    @staticmethod
    def backward(ctx, g):
        idx, pos_of = ctx.saved_tensors
        pos = pos_of.index_select(0, idx.reshape(-1))
        keep = pos >= 0
        gq = torch.zeros(ctx.n, g.shape[-1], dtype=torch.float32, device=g.device)
        gq.index_add_(0, pos[keep], g.reshape(-1, g.shape[-1])[keep].float())
        return None, gq, None, None


class RDEmbedding(torch.nn.Module):
    """Tied or untied vocabulary table. Rows the task uses (seen) get trained integer levels with one step per row; the
    rest are a frozen cheap stand-in (mean + sign x row magnitude) that costs one bit per value."""

    def __init__(self, weight: torch.Tensor, seen: torch.Tensor, alpha: float, k: int = 63, keep: torch.Tensor | None = None):
        """keep: among the unseen rows, those stored as signs (None = all); the others become the mean row (no bytes)."""
        super().__init__()
        self.vocab, self.dim = weight.shape
        dev = weight.device
        self.register_buffer("seen", seen.to(dev))
        # The used rows as indices, once: boolean-mask indexing in every step's begin/end was two stream syncs per step
        # (1.5B freeform on H100: 23 ms of a 245 ms step).
        self.register_buffer("seen_idx", self.seen.nonzero().squeeze(1))
        w = weight.detach().float()
        s = (w[self.seen].pow(2).mean(1).sqrt() * alpha).to(torch.bfloat16).float().clamp_min(1e-8)
        self.latent = torch.nn.Parameter(w[self.seen].clone())
        self.step = torch.nn.Parameter(s)
        self.k = k
        un_all = (~self.seen).nonzero().squeeze(1)
        keep_m = torch.ones(self.vocab, dtype=torch.bool, device=dev) if keep is None else keep.to(dev)
        self.register_buffer("kept", (~self.seen) & keep_m)
        un = self.kept.nonzero().squeeze(1)
        U = w[un_all]
        mu = U.mean(0) if len(un_all) else w.mean(0)
        C = w[un] - mu
        self.register_buffer("mu", mu.to(torch.bfloat16))
        self.register_buffer("mag", C.abs().mean(1).to(torch.bfloat16) if len(un) else torch.zeros(0, dtype=torch.bfloat16, device=dev))
        self.register_buffer("_un", un)
        table = torch.zeros(self.vocab, self.dim, dtype=torch.bfloat16, device=dev)
        if len(un_all):
            table[un_all] = self.mu  # dropped rows: the mean row
        if len(un):
            sg = torch.where(C >= 0, 1.0, -1.0)
            table[un] = (self.mu.float() + sg * self.mag.float().unsqueeze(1)).to(torch.bfloat16)
        self.register_buffer("base", table)
        self.cached = None
        # SN56_TABLE_COMPACT (default on): seen rows' gradients accumulate compactly (_Rows) instead of through a full
        # table clone with a dense gradient.
        self.compact = __import__("os").environ.get("SN56_TABLE_COMPACT", "1") == "1"
        pos = torch.full((self.vocab,), -1, dtype=torch.long, device=dev)
        pos[self.seen_idx] = torch.arange(len(self.seen_idx), device=dev)
        self.register_buffer("pos_of", pos)
        self.cq = None

    def _q(self):
        sb = self.step.to(torch.bfloat16).float().unsqueeze(1)
        return ((self.latent / sb).round().clamp(-self.k, self.k) * sb).to(torch.bfloat16)

    @torch.no_grad()
    def begin_step(self):
        if self.compact:
            q = self._q()
            self.base.index_copy_(0, self.seen_idx, q)  # the seen rows of base are only ever these levels
            self.cq = q.requires_grad_(True)
            return
        t = self.base.clone()
        t.index_copy_(0, self.seen_idx, self._q())
        self.cached = t.requires_grad_(True)

    def rows(self, idx):
        """table[idx] (the head's softmax rows) with the compact gradient while a step is open."""
        if self.cq is not None:
            return _Rows.apply(idx, self.cq, self.base, self.pos_of)
        return self.weight.index_select(0, idx)

    @torch.no_grad()
    def end_step(self):
        if self.compact:
            g, self.cq = (None if self.cq is None else self.cq.grad), None
            if g is None:
                return
            g = g.float()
        else:
            g, self.cached = self.cached.grad, None
            if g is None:
                return
            g = g.index_select(0, self.seen_idx).float()
        x = self.latent / self.step.to(torch.bfloat16).float().unsqueeze(1)
        inside = x.abs() <= self.k + 0.5
        self.latent.grad = g * inside
        r = x.round().clamp(-self.k, self.k)
        self.step.grad = (g * torch.where(inside, r - x, r)).sum(1)

    @property
    def weight(self):
        if self.cq is not None:  # compact step open: the full table, its gradient still accumulated compactly
            if getattr(self, "_all", None) is None or self._all.device != self.base.device:
                self._all = torch.arange(self.vocab, device=self.base.device)
            return _Rows.apply(self._all, self.cq, self.base, self.pos_of)
        if self.cached is not None:
            return self.cached
        t = self.base.clone()
        t.index_copy_(0, self.seen_idx, self._q())
        return t

    out_scale = None  # set by wrap_embedding when the replaced module scaled its output (Gemma: sqrt(hidden))

    def forward(self, ids):
        x = self.rows(ids) if self.cq is not None else torch.nn.functional.embedding(ids, self.weight)
        return x if self.out_scale is None else x * self.out_scale.to(x.dtype)

    @torch.no_grad()
    def rate_bits(self) -> float:
        sb = self.step.to(torch.bfloat16).float().unsqueeze(1)
        q = (self.latent / sb).round().clamp(-self.k, self.k).to(torch.int8)
        return entropy_bits(q) + 16 * len(self.step) + (int(self.kept.sum()) * self.dim + 16 * int(self.kept.sum()))


class Head(torch.nn.Module):
    """lm_head sharing a vocabulary table (tied models)."""

    def __init__(self, table: RDEmbedding):
        super().__init__()
        self._t = [table]

    @property
    def weight(self):
        return self._t[0].weight

    def rows(self, idx):
        return self._t[0].rows(idx)

    def forward(self, h):
        return torch.nn.functional.linear(h, self.weight)


def wrap_embedding(model, seen: torch.Tensor, alpha: float, k: int = 63, keep: torch.Tensor | None = None) -> dict[str, RDEmbedding]:
    """Replace the embedding table (and the head: shared when tied, its own table when not) by trained tables.
    Returns {tensor name: table}."""
    tied = model.config.tie_word_embeddings
    e = model.get_input_embeddings()
    # Both tables are built while the original modules still exist, then installed: installing the input table first and
    # building the head table afterwards gave an 8B run a broken start (r 6.3 instead of 1.07) that training had to repair.
    t = RDEmbedding(e.weight.data, seen, alpha, k, keep)
    scale = getattr(e, "embed_scale", None)  # Gemma2/3 scaled embeddings multiply the looked-up rows
    if scale is not None:
        t.out_scale = torch.as_tensor(scale, device=e.weight.device).detach().clone()
    h = None if tied else RDEmbedding(model.lm_head.weight.data, seen, alpha, k, keep)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    model.set_input_embeddings(t)
    model.lm_head = Head(t if tied else h)
    out = {"model.embed_tokens.weight": t}
    if h is not None:
        out["lm_head.weight"] = h
    return out


def activation_stats(model, batch_list, names, loss_fn):
    """E[x_j^2] of every Linear's inputs and E[delta_i^2] of its output gradients (per token), on the bf16 input model."""
    X, D, hooks, mods = {}, {}, [], dict(model.named_modules())

    def make(n):
        def fh(mod, inp, out):
            X[n] = X.get(n, 0) + inp[0].detach().float().pow(2).sum((0, 1))
            out.register_hook(lambda g: D.__setitem__(n, D.get(n, 0) + (g.float() * 1e3).pow(2).sum((0, 1))))
        return fh

    for n in names:
        hooks.append(mods[n[: -len(".weight")]].register_forward_hook(make(n)))
    for p in model.parameters():
        p.requires_grad_(False)
    e = model.get_input_embeddings().weight
    e.requires_grad_(True)
    for b in batch_list:
        loss_fn(model, *b).backward()
        e.grad = None
    for h in hooks:
        h.remove()
    e.requires_grad_(False)
    return X, D


def allocate(weights: dict, X: dict, D: dict, target_bits: float, row_pow: float = 0.2, col_pow: float = 0.35, tensor_pow: float = 0.10,
             lo: float = 0.1, hi: float = 2.5, k: int = 63, iters: int = 26, rms_pow: float = 1.0):
    """Row steps and column steps per tensor at a target entropy: row ~ rms x D^-row_pow, column ~ X^-col_pow (geometric-mean
    normalised, clamped), tensor ~ (mean D x mean X)^-tensor_pow. rms_pow < 1 lowers the weight-size term (0: pure
    sensitivity, step ~ D^-row_pow X^-col_pow, the high-rate optimum with all powers 0.5). Returns ({name: row steps},
    {name: column steps}, c)."""
    norm = lambda v: (v.clamp_min(v.mean() * 1e-4) / v.clamp_min(v.mean() * 1e-4).log().mean().exp())
    col = {n: norm(X[n]).pow(-col_pow).clamp(0.2, 5.0).to(torch.bfloat16).float() for n in weights}
    sens = {n: float(D[n].mean() * X[n].mean()) for n in weights}
    gm = sum(torch.tensor(list(sens.values())).log()) / len(sens)
    tf = {n: (sens[n] / float(gm.exp())) ** -tensor_pow for n in weights}
    base = {}
    for n, w in weights.items():
        V = w.float() / col[n]
        rms = V.pow(2).mean(1).sqrt().clamp_min(1e-8)
        base[n] = (norm(D[n]).pow(-row_pow) * rms.pow(rms_pow) * (rms.mean() ** (1 - rms_pow)) * tf[n], rms)  # rms_pow 0: sensitivity only
    pick = {n: torch.arange(0, w.shape[0], max(1, w.shape[0] // 128), device=w.device) for n, w in weights.items()}
    sub = {n: (w[pick[n]].float() / col[n]) for n, w in weights.items()}
    n_tot = sum(w.numel() for w in weights.values())

    def steps(c):
        return {n: torch.minimum(torch.maximum(base[n][0] * c, lo * base[n][1]), hi * base[n][1]) for n in weights}

    def bits(c):
        st, tot = steps(c), 0.0
        for n, w in weights.items():
            x = sub[n] / st[n][pick[n]].unsqueeze(1)
            tot += entropy_bits(x.round().clamp(-k, k).to(torch.int8)) / x.numel() * w.numel()
        return tot / n_tot

    a, b = 1e-3, 1e3
    for _ in range(iters):
        mid = (a * b) ** 0.5
        a, b = (mid, b) if bits(mid) > target_bits else (a, mid)
    c = (a * b) ** 0.5
    return steps(c), col, c
