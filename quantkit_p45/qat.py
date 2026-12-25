"""Training after quantisation for group-wise int formats (straight-through estimator, learned scales).

Every quantised Linear keeps a float32 latent weight; the forward pass uses (q - z) * s with q = clamp(round(W/s + z)),
s rounded to bf16 exactly as it is stored. Scales, norms, embeddings (and optionally biases) train too: the fixed format
prescribes their names, dtypes and shapes only. The loss mixes the true next token (what is scored) with the bf16 input
model's distribution, on the supervised positions. Only the task's own train split is used.
"""

import math
import os
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from quantkit_p45.quant import GroupQuant


class _FakeQuant(torch.autograd.Function):
    """(clamp(round(W/s + z)) - z) * s. Saves only W, s, z; the range mask is recomputed in backward (memory)."""

    @staticmethod
    def forward(ctx, W, s, z, lo, hi, dead=0.0, col=None):
        ctx.save_for_backward(W, s, z)
        ctx.lo, ctx.hi, ctx.col = lo, hi, col
        o, i = W.shape
        sb = s.to(torch.bfloat16).float()
        x = W.view(o, z.shape[1], -1) / sb.unsqueeze(-1)
        if col is not None:  # (row step) x (column step): only with one group per row
            x = x / col
        if dead:
            x = x.sub_(torch.sign(x), alpha=dead)  # rounding threshold 0.5 + dead on both sides of every integer (z = 0)
        x = x.add_(z.unsqueeze(-1)).round_().clamp_(lo, hi).sub_(z.unsqueeze(-1)).mul_(sb.unsqueeze(-1))
        if col is not None:
            x = x.mul_(col)
        return x.view(o, i).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, g):
        W, s, z = ctx.saved_tensors
        o, i = W.shape
        sb = s.to(torch.bfloat16).float().unsqueeze(-1)
        zz = z.unsqueeze(-1)
        x = W.view(o, z.shape[1], -1) / sb
        if ctx.col is not None:
            x = x / ctx.col
        x = x + zz
        g = g.float().view_as(x)
        inside = (x >= ctx.lo - 0.5) & (x <= ctx.hi + 0.5)
        r = x.round().clamp_(ctx.lo, ctx.hi)
        d = g * torch.where(inside, r - x, r - zz)
        gs = (d if ctx.col is None else d * ctx.col).sum(-1)  # LSQ gradient of the scale
        return (g * inside).view(o, i), gs, None, None, None, None, None


def _fused_update(W, m, v, g, s, z, col, lo, hi, lr, b1, b2, c1, c2, eps, scale_g):
    """Straight-through gradient, Adam and the scale's LSQ gradient in one elementwise pass (compiled on CUDA).
    W, m, v are float32 [o, G, n] and updated in place; g is the bf16 gradient of the fake-quantised weight."""
    t = s.to(torch.bfloat16).float().unsqueeze(-1)
    t = t * col
    x = W / t + z.unsqueeze(-1)
    inside = (x >= lo - 0.5) & (x <= hi + 0.5)
    gf = g.float() * scale_g
    r = x.round().clamp(lo, hi)
    gs = (gf * torch.where(inside, r - x, r - z.unsqueeze(-1)) * col).sum(-1)
    gw = gf * inside
    m.copy_(m * b1 + gw * (1 - b1))
    v.copy_(v * b2 + gw * gw * (1 - b2))
    W.copy_(W - lr * (m / c1) / ((v / c2).sqrt() + eps))
    return gs


_compiled: dict = {}

# torch.fx keeps "an FX trace is running" in one process-wide flag, and AOTAutograd's make_fx sets it while compiling.
# With two paired replicas training in two threads, one thread compiling made the other thread's call of an already
# compiled function raise "Detected that you are using FX to symbolically trace a dynamo-optimized function" (every
# such crash on the H100 was a two-GPU run; reproduced on CPU with two threads: dev/fx_race.py). Turning that error off
# (error_on_nested_fx_trace=False) made the call run uncompiled, which broke checkpoint recomputation (CheckpointError,
# different tensor metadata). Instead the flag dynamo consults is made per thread: a trace in one thread no longer
# affects the other, and a real nested trace in the same thread still errors.
import threading  # noqa: E402

import torch.fx._symbolic_trace as _fxst  # noqa: E402

_fx_local = threading.local()


def _thread_fx_symbolic_tracing() -> bool:
    return getattr(_fx_local, "depth", 0) > 0 and not torch.compiler.is_compiling()


if os.environ.get("SN56_FX_THREADLOCAL", "1") == "1" and not getattr(_fxst.Tracer.trace, "_sn56_thread_local", False):
    _orig_trace = _fxst.Tracer.trace

    def _trace(self, *a, **k):
        _fx_local.depth = getattr(_fx_local, "depth", 0) + 1
        try:
            return _orig_trace(self, *a, **k)
        finally:
            _fx_local.depth -= 1

    _trace._sn56_thread_local = True
    _fxst.Tracer.trace = _trace
    _fxst.is_fx_symbolic_tracing = _thread_fx_symbolic_tracing  # eval_frame reads this module attribute at call time


def compiled(fn, static: bool = False):
    """torch.compile once per process (train() runs several times per task).

    static=True for functions over weight-shaped tensors (a handful of shapes per model): one specialised, autotuned
    kernel per shape. Measured on an H100, 8B layers: the in-place update ran at 0.93 TB/s compiled with dynamic shapes,
    1.61 TB/s static, 2.03 TB/s static + max-autotune (121 -> 55 ms per 8B step; dev/update_bench.py), for 17-27 s of
    compiling. SN56_STATIC_MODE picks the mode ("default" to skip autotuning), SN56_STATIC_COMPILE=0 restores dynamic."""
    static = static and os.environ.get("SN56_STATIC_COMPILE", "1") == "1"
    key = (fn, static)
    if key not in _compiled:
        if static:
            from torch import _dynamo  # not "import torch._dynamo": that would make `torch` local to this function

            _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 64)
            mode = os.environ.get("SN56_STATIC_MODE", "max-autotune-no-cudagraphs")
            _compiled[key] = torch.compile(fn, dynamic=False, mode=None if mode == "default" else mode)
        else:
            _compiled[key] = torch.compile(fn, dynamic=True)
    return _compiled[key]


class FusedLatentAdam:
    """Adam for every QLinear's latent, fused with the straight-through backward. Matches AdamW(weight_decay=0)."""

    def __init__(self, qlinears, betas, use_compile: bool):
        self.q = [q for q in qlinears if q.trains_latent]
        self.b1, self.b2 = betas
        self.t = 0
        self.m = [torch.zeros_like(q.weight) for q in self.q]
        self.v = [torch.zeros_like(q.weight) for q in self.q]
        self.fn = compiled(_fused_update, static=True) if use_compile else _fused_update
        self.one = None

    @torch.no_grad()
    def warm(self) -> None:
        """Compile the update for every weight shape on scratch copies (no state changes), so a statically compiled,
        autotuned kernel (17-27 s per model) is not built inside a timed training loop."""
        if self.fn is _fused_update:
            return
        dev = self.q[0].weight.device
        one = torch.ones(1, device=dev)
        t = torch.zeros(4, device=dev)
        seen = set()
        for q in self.q:
            o, i = q.weight.shape
            G = q.zero.shape[1]
            key = (o, i, G, q.col is None)
            if key in seen:
                continue
            seen.add(key)
            sh = (o, G, i // G)
            W = q.weight.detach().clone().view(sh)
            self.fn(W, torch.zeros_like(W), torch.zeros_like(W), torch.zeros(sh, dtype=torch.bfloat16, device=dev), q.scale.detach().clone(),
                    q.zero, one if q.col is None else q.col, q.lo, q.hi, t[0], self.b1, self.b2, t[1] + 1, t[2] + 1, 1e-8, t[3] + 1)

    @torch.no_grad()
    def step(self, lr: float, scale_g: float, dev_scalars=None):
        """Consumes every q.cached.grad, updates q.weight, leaves q.scale.grad set and q.cached cleared.
        dev_scalars: (lr, 1 - b1^t, 1 - b2^t) as device tensors the caller fills (CUDA-graph replay: no host values in
        the captured work); the caller then also advances self.t."""
        dev = self.q[0].weight.device
        if self.one is None:
            self.one = torch.ones(1, device=dev)
        if dev_scalars is not None:
            (lr_t, c1, c2), sg = dev_scalars, scale_g
        else:
            self.t += 1
            # One asynchronous copy from pinned memory, not three blocking ones (each a full stream sync) per step.
            vals = [lr, 1 - self.b1**self.t, 1 - self.b2**self.t] + ([] if torch.is_tensor(scale_g) else [scale_g])
            host = torch.tensor(vals, dtype=torch.float32)
            if dev.type == "cuda":
                host = host.pin_memory()
            t = host.to(dev, non_blocking=True)
            self._host = host  # alive until the copy is done
            lr_t, c1, c2, sg = t[0], t[1], t[2], (scale_g if torch.is_tensor(scale_g) else t[3])
        for q, m, v in zip(self.q, self.m, self.v):
            g, q.cached = q.cached.grad, None
            if g is None:
                continue
            o, i = q.weight.shape
            G = q.zero.shape[1]
            sh = (o, G, i // G)
            q.scale.grad = self.fn(q.weight.data.view(sh), m.view(sh), v.view(sh), g.view(sh), q.scale.data, q.zero,
                                   self.one if q.col is None else q.col, q.lo, q.hi, lr_t, self.b1, self.b2, c1, c2, 1e-8, sg)


_EAGER_LOSS = [False]  # set with uncompile_layers: compiled loss chunks under recomputation also crashed on the GPU


def uncompile_layers(model) -> None:
    """Undo compile_layers and keep train() from compiling them again, and keep the loss chunks eager too: with
    activation recomputation, both compiled layers and compiled loss chunks crashed on an H100 ("FX to symbolically
    trace a dynamo-optimized function", not reproducible on CPU); eager layers + eager loss + compiled update ran."""
    for layer in model.model.layers:
        layer._compiled_call_impl = None
    model._layers_compiled = False
    model._no_layer_compile = True
    _EAGER_LOSS[0] = True


def compile_layers(model) -> None:
    """torch.compile every decoder layer once (dynamic shapes; one set of graphs serves all layers). Compiled layers
    also save ~2.8x fewer activations for backward (156 vs 429 KiB per token per 7B layer, dev/act_memory.py), so call
    this before probing the micro-batch size."""
    if getattr(model, "_layers_compiled", False) or getattr(model, "_no_layer_compile", False):
        return
    # SN56_RECOMPILE_LIMIT: the student (grad) and the teacher (no grad) share the layers' code object, so their variants
    # exhaust dynamo's default recompile limit (8; "hit config.recompile_limit" in every latent R3 log) and later variants
    # run EAGER for the rest of the run. 0 = leave torch's default.
    lim = int(os.environ.get("SN56_RECOMPILE_LIMIT", "0"))
    if lim > 0:
        from torch import _dynamo

        for k in ("recompile_limit", "cache_size_limit"):
            if hasattr(_dynamo.config, k):
                setattr(_dynamo.config, k, max(int(getattr(_dynamo.config, k)), lim))
    # SN56_EMB_GRAD: with a frozen embedding the first layer's input has requires_grad=0 and every later layer's has 1:
    # two more variants of the shared code object. Marking the embedding output as needing grad (grad mode only) keeps
    # one training variant; the cost is layer 0's input gradient, which nothing reads.
    if os.environ.get("SN56_EMB_GRAD", "1") == "1" and model.get_input_embeddings() is not None:
        def _need_grad(_m, _a, out):
            if torch.is_grad_enabled() and isinstance(out, torch.Tensor) and not out.requires_grad:
                return out.requires_grad_(True)
            return None
        model.get_input_embeddings().register_forward_hook(_need_grad)
    for layer in model.model.layers:
        layer.compile(dynamic=True)
    model._layers_compiled = True


def _fq_plain(W, s, z, col, lo, hi):
    """_FakeQuant.forward without autograd and without a dead zone: one fused kernel when compiled. Same operation order
    as _FakeQuant (divide by the step, then by the column step), so the result is bit-identical to it and to the range
    mask its backward recomputes."""
    o, i = W.shape
    sb = s.to(torch.bfloat16).float().unsqueeze(-1)
    x = W.view(o, z.shape[1], -1) / sb / col
    x = (x + z.unsqueeze(-1)).round().clamp(lo, hi) - z.unsqueeze(-1)
    return (x * sb * col).view(o, i).to(torch.bfloat16)


class _Ctx:
    """Stands in for the autograd context when _FakeQuant is called by hand."""

    def save_for_backward(self, *t):
        self.saved_tensors = t


# How far into its code's cell a QLinear latent may start (fraction of a step). 0.45 keeps most of the original weight's
# offset; an error-feedback (GPTQ) start sits far from its levels, so 0.45 puts most latents at a rounding edge where the
# first updates flip them back towards plain rounding (run_qat_fixed sets SN56_FIXED_LAT_MARGIN around wrap()).
LAT_MARGIN = 0.45


class QLinear(torch.nn.Module):
    trains_latent = True

    def __init__(self, lin: torch.nn.Linear, gq: GroupQuant):
        super().__init__()
        dev = lin.weight.device
        self.bits, self.group = gq.bits, gq.group_size
        self.lo, self.hi, self.dead = -(1 << (gq.bits - 1)), (1 << (gq.bits - 1)) - 1, 0.0
        w = lin.weight.data.float()
        o, i = w.shape
        s = gq.scale.to(dev).float()
        z = (gq.zero if gq.zero is not None else torch.zeros_like(gq.scale)).to(dev).float()
        q = gq.q.to(dev).float().view(o, -1, gq.group_size)
        deq = (q - z.unsqueeze(-1)) * s.unsqueeze(-1)
        # Latent: the point of the original weight's direction that still rounds to the given q, at most LAT_MARGIN steps
        # from the level (0: the level centre).
        lim = LAT_MARGIN * s.unsqueeze(-1)
        lat = deq + torch.maximum(torch.minimum(w.view_as(deq) - deq, lim), -lim)
        self.weight = torch.nn.Parameter(lat.view(o, i).contiguous())
        self.scale = torch.nn.Parameter(s.clone())
        self.register_buffer("zero", z)
        self.bias = lin.bias
        self.in_features, self.out_features = i, o

    col: torch.Tensor | None = None  # column steps [in] (freeform only)
    cached: torch.Tensor | None = None  # bf16 leaf used by every micro-batch of a step (begin_step .. end_step)

    def quantised_weight(self) -> torch.Tensor:
        if self.cached is not None:
            return self.cached
        return _FakeQuant.apply(self.weight, self.scale, self.zero, self.lo, self.hi, self.dead, self.col)

    fq_compiled = False  # set by train() on CUDA

    @torch.no_grad()
    def begin_step(self) -> None:
        if self.fq_compiled and not self.dead:
            one = self.zero.new_ones(1) if self.col is None else self.col
            self.cached = compiled(_fq_plain, static=True)(self.weight, self.scale, self.zero, one, self.lo, self.hi).requires_grad_(True)
            return
        self.cached = _FakeQuant.forward(_Ctx(), self.weight, self.scale, self.zero, self.lo, self.hi, self.dead, self.col).requires_grad_(True)

    @torch.no_grad()
    def end_step(self) -> None:
        """Straight-through: turn the cached leaf's gradient into the latent's and the scale's."""
        g, self.cached = self.cached.grad, None
        if g is None:
            return
        ctx = _Ctx()
        ctx.saved_tensors, ctx.lo, ctx.hi, ctx.col = (self.weight, self.scale, self.zero), self.lo, self.hi, self.col
        self.weight.grad, self.scale.grad = _FakeQuant.backward(ctx, g)[:2]

    def forward(self, x):
        return F.linear(x, self.quantised_weight(), None if self.bias is None else self.bias.to(x.dtype))

    @torch.no_grad()
    def export(self) -> GroupQuant:
        o, i = self.weight.shape
        sb = self.scale.to(torch.bfloat16).float()
        x = self.weight.float().view(o, sb.shape[1], -1) / sb.unsqueeze(-1) + self.zero.unsqueeze(-1)
        q = x.round().clamp(self.lo, self.hi).view(o, i).to(torch.int8)
        return GroupQuant(q.cpu(), sb.to(torch.bfloat16).cpu(), self.zero.to(torch.int8).cpu(), self.bits, self.group)


def mse_init(w: torch.Tensor, bits: int, group: int, zeros=(-1, 0), ratios=None) -> GroupQuant:
    """Per group: the (zero point, scale) pair with the smallest rounding MSE over a grid."""
    o, i = w.shape
    wg = w.float().view(o, i // group, group)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    amax = wg.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    if ratios is None:
        ratios = [0.18 + 0.03 * k for k in range(15)] if bits == 2 else [0.10 + 0.01 * k for k in range(22)]
    best = None
    for z in zeros:
        for r in ratios:
            s = (amax * r).to(torch.bfloat16).float().clamp_min(1e-8)
            q = (wg / s + z).round_().clamp_(lo, hi)
            e = ((q - z) * s - wg).pow_(2).sum(-1, keepdim=True)
            if best is None:
                best = [e, q, s, torch.full_like(s, z)]
            else:
                t = e < best[0]
                best = [torch.where(t, a, b) for a, b in zip((e, q, s, torch.full_like(s, z)), best)]
    return GroupQuant(best[1].view(o, i).to(torch.int8), best[2].squeeze(-1).to(torch.bfloat16), best[3].squeeze(-1).to(torch.int8), bits, group)


@dataclass
class QATConfig:
    seconds: float = 600.0
    max_steps: int = 10**9
    batch_tokens: int = 4096  # per micro-batch
    accum: int = 2
    lr: float = 1e-4
    lr_scale_mult: float = 0.1
    lr_rest: float = 2e-5
    ce_weight: float = 0.0  # distillation only: labels make it memorise the train split (test r 1.0409 vs 1.0595 at 0.5)
    warmup: float = 0.02
    floor: float = 0.02
    clip: float = 1.0
    betas: tuple = (0.9, 0.98)
    train_bias: bool = False
    train_vocab: bool = True  # False: embedding and head stay frozen (large models: their float32 masters cost 17 GB at 8B)
    negatives: int = 4096
    prompt_kl: float = 0.0  # weight of the prompt positions relative to the completion (distillation only)
    # torch.compile every decoder layer (student and teacher): RMSNorm, rotary, SiLU and residual ops fuse (about a quarter
    # of a 7B e2e step in eager mode, dev/cost_model.py). Graphs are shared by all layers; no breaks on any pool family.
    compile_layers: bool = field(default_factory=lambda: os.environ.get("SN56_COMPILE_LAYERS", "1") == "1")
    fused: bool = True  # one-pass STE + Adam for the latents
    compile: bool | None = None  # None: on CUDA
    cache_teacher_gb: float = 24.0  # host memory allowed for teacher hidden states (reused from the second epoch on)
    seed: int = 0
    log_every: int = 50
    eval_at: tuple = ()  # fractions of the time budget at which to call evaluate()
    watch_every: float = 0.0  # seconds between watch() calls (held-out KL), 0: never
    watch_stop: float = 0.0  # > 0: stop once watch() is this fraction above its minimum at two checks in a row
    history: list = field(default_factory=list)
    lr_gain: list = field(default_factory=lambda: [1.0])  # mutable: a caller's guard can scale every group's lr mid-run


def wrap(model, inits: dict[str, GroupQuant], make=None) -> dict[str, QLinear]:
    """Replace every Linear named in inits (full '...weight' names) by a QLinear."""
    out = {}
    mods = dict(model.named_modules())
    for name, gq in inits.items():
        path = name[: -len(".weight")]
        parent, leaf = path.rsplit(".", 1)
        q = (make or QLinear)(mods[path], gq)
        setattr(mods[parent], leaf, q)
        out[name] = q
    return out


def batches(examples: list[tuple[list[int], list[int]]], batch_tokens: int, rng):
    """Length-bucketed padded batches covering one epoch, in random order. Examples longer than batch_tokens are left
    out: alone in a batch they would exceed the micro-batch the memory probe measured (te54d on H100: the probe chose
    1,024 tokens and a 2,048-token example ran the first step out of memory)."""
    order = [i for i in range(len(examples)) if len(examples[i][0]) <= batch_tokens] or list(range(len(examples)))  # none fits: as before
    rng.shuffle(order)
    chunks = [sorted(order[k : k + 2048], key=lambda i: len(examples[i][0])) for k in range(0, len(order), 2048)]
    out = []
    for ch in chunks:
        cur, longest = [], 0
        for i in ch:
            n = len(examples[i][0])
            if cur and max(longest, n) * (len(cur) + 1) > batch_tokens:
                out.append(cur)
                cur, longest = [], 0
            cur.append(i)
            longest = max(longest, n)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


# SN56_PAD_MULT: pad the batch frame to a multiple of this many tokens. Inductor specialises the compiled layers on
# "seq % 8 == 0" (is_aligned_realized), so unpadded lengths cost two graph variants per grad mode and, with the grad-mode
# and mask variants, overflow dynamo's recompile limit (8) in every latent R3 (gemma ran eager from the 5th variant). The
# extra positions are tail padding (attention 0, label -100): the causal layers never let them reach a real position.
_PAD_MULT = max(1, int(os.environ.get("SN56_PAD_MULT", "8")))


def _frame(examples, idx) -> int:
    n = max(len(examples[i][0]) for i in idx)
    return -(-n // _PAD_MULT) * _PAD_MULT


def collate(examples, idx, device):
    n = _frame(examples, idx)
    ids = torch.zeros(len(idx), n, dtype=torch.long)
    lab = torch.full((len(idx), n), -100, dtype=torch.long)
    att = torch.zeros(len(idx), n, dtype=torch.long)
    for r, i in enumerate(idx):
        a, b = examples[i]
        ids[r, : len(a)] = torch.tensor(a)
        lab[r, : len(b)] = torch.tensor(b)
        att[r, : len(a)] = 1
    return ids.to(device, non_blocking=True), lab.to(device, non_blocking=True), att.to(device, non_blocking=True)


def _hidden(model, ids, att, pos):
    """Last hidden states at the distilled positions. pos: boolean mask [b, n-1] (a device sync), or flat indices into
    the [b, n] frame from positions() (no sync)."""
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state
    if pos.dtype == torch.bool:
        return h[:, :-1][pos]
    return h.view(-1, h.shape[-1]).index_select(0, pos)


def positions(examples, idx, prompts: bool, dev):
    """Gather indices of the positions train() distils, built on the CPU from the example lists, in the boolean mask's
    (row-major) order: (flat index into the [b, n] frame, flat index into the [b, n-1] frame, count per row). Boolean
    mask indexing on the GPU would block the CPU (a stream sync) three times per micro-batch."""
    n = _frame(examples, idx)
    fa, fb, counts = [], [], []
    for r, i in enumerate(idx):
        ids, lab = examples[i]
        js = range(len(ids) - 1) if prompts else [j for j in range(len(lab) - 1) if lab[j + 1] != -100]
        fa.extend(r * n + j for j in js)
        fb.extend(r * (n - 1) + j for j in js)
        counts.append(len(js))
    t = torch.tensor([fa, fb], dtype=torch.long)
    if torch.device(dev).type == "cuda":
        t = t.pin_memory()
    t = t.to(dev, non_blocking=True)
    return t[0], t[1], counts


def _no_packed_check():
    """Our batches are right-padded, never packed: skip transformers' per-forward packed-sequence check, which reads a
    device value (a stream sync) on every forward without an attention mask. Only this process is affected."""
    try:
        import transformers.masking_utils as mu
    except ImportError:
        return
    if hasattr(mu, "find_packed_sequence_indices") and not getattr(mu, "_sn56_no_pack", False):
        mu.find_packed_sequence_indices = lambda position_ids: None
        mu._sn56_no_pack = True


def _chunk_losses(Ws, Wt, hs, ht, tgt, w, logit_scale, softcap=None, ce_nll=0.0, lab=None):
    """ce_nll > 0: at label positions (lab, bool; None = all) where the teacher's own loss on the label exceeds ce_nll
    nats, the distillation term is the label loss instead of the KL (the teacher never learnt that token: e.g. an eval
    template's decoration that its training data lacked, which it gives ~17 nats). Prompt positions (distilled with
    SN56_PKL) always keep the KL: label loss there memorises the training prompts (t9ba1: 1.6% of positions switched,
    vs 0.15% with labels only)."""
    from quantkit_p45.heads import apply

    ls = F.log_softmax(apply(F.linear(hs, Ws).float(), logit_scale, softcap), -1)
    ce = -ls.gather(1, tgt.unsqueeze(1)).squeeze(1)
    if Wt is None:
        return (w * ce).sum(), (w * ce).sum() * 0, (w * ce).sum().detach() * 0
    with torch.no_grad():
        tl = F.log_softmax(apply(F.linear(ht, Wt).float(), logit_scale, softcap), -1)
    kl = (tl.exp() * (tl - ls)).sum(-1)
    sw = (w * ce).sum().detach() * 0
    if ce_nll > 0:
        hit = -tl.gather(1, tgt.unsqueeze(1)).squeeze(1) > ce_nll
        if lab is not None:
            hit = hit & lab
        kl, sw = torch.where(hit, ce, kl), hit.sum().float()
    return (w * ce).sum(), (w * kl).sum(), sw


def chunked_losses(Ws, Wt, hs, ht, tgt, w, chunk=1024, logit_scale=1.0, softcap=None, ce_nll=None, lab=None):
    """Weighted CE and KL over the supervised positions, on a subset of the vocabulary (Ws, Wt: head rows), and the
    number of positions switched to the label loss. ce_nll: _chunk_losses (None: SN56_CE_TEACHER_NLL, default 0 = off)."""
    ce = kl = sw = 0.0
    ce_nll = float(os.environ.get("SN56_CE_TEACHER_NLL", "0")) if ce_nll is None else ce_nll
    # Compiled on CUDA (SN56_COMPILE_LOSS, default on; "force" also on CPU): the float32 log-softmax / exp / KL over the
    # head's ~50k columns fuse into a few passes instead of one per op (~8% of a 1.5B step in eager mode).
    cl = os.environ.get("SN56_COMPILE_LOSS", "1")
    fn = compiled(_chunk_losses) if cl == "force" or (cl == "1" and hs.is_cuda and not _EAGER_LOSS[0]) else _chunk_losses
    for k in range(0, tgt.numel(), chunk):
        args = (Ws, Wt, hs[k : k + chunk], None if ht is None else ht[k : k + chunk], tgt[k : k + chunk], w[k : k + chunk], logit_scale,
                softcap, ce_nll, None if lab is None else lab[k : k + chunk])
        try:
            a, b, c = torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            # gemma-2-2b, 11-30: with the head's logit soft cap the compiled loss needs a C++ compiler (InductorError:
            # InvalidCxxCompiler), and the trainer image has gcc only: the whole QAT died and the 6.25-bit fallback was
            # what got scored. A compile failure must cost the fusion, not the run: eager loss from here on.
            if fn is _chunk_losses:
                raise
            _EAGER_LOSS[0] = True
            fn = _chunk_losses
            print(f"[quantkit] compiled loss failed ({type(e).__name__}: {str(e)[:160]!r}); eager loss from here", flush=True)
            a, b, c = torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        ce, kl, sw = ce + a, kl + b, sw + c
    return ce, kl, sw


@torch.no_grad()
def heldout_kl(student, examples, cache, teacher_head, prompt_kl: float, batch_tokens: int = 4096) -> float:
    """Mean distillation KL to the teacher (full vocabulary, the training loss's per-example weights) on examples the
    student never trains on. Rising while the training KL falls = fitting the train split, not the teacher."""
    import random

    from quantkit_p45.heads import transform

    dev = teacher_head.device
    sc, cap = transform(student.config)
    Ws = student.lm_head.weight
    tot = tot_w = 0.0
    for idx in batches(examples, batch_tokens, random.Random(0)):
        ht = cache.get(idx, dev)
        if ht is None:
            continue
        ids, lab, att = collate(examples, idx, dev)
        scored = lab[:, 1:] != -100
        pos = att[:, 1:].bool() if prompt_kl > 0 else scored
        fa, fb, _ = positions(examples, idx, prompt_kl > 0, dev)
        w = scored / scored.sum(1, keepdim=True).clamp_min(1)
        if prompt_kl > 0:
            pr = pos & ~scored
            w = w + prompt_kl * pr / pr.sum(1, keepdim=True).clamp_min(1)
        w = w.reshape(-1).index_select(0, fb)
        hs = _hidden(student, ids, att, fa)
        tgt = ids.view(-1).index_select(0, fa + 1)
        for k in range(0, tgt.numel(), 512):
            _, kl, _ = _chunk_losses(Ws, teacher_head, hs[k : k + 512], ht[k : k + 512], tgt[k : k + 512], w[k : k + 512], sc, cap)
            tot += float(kl)
        tot_w += float(w.sum())
    return tot / max(tot_w, 1e-9)


class TeacherCache:
    """Teacher hidden states at the scored positions, kept in host memory per example: the teacher runs once per example.
    Positions are ordered row by row, so a batch is the concatenation of its examples' pieces."""

    def __init__(self, gb: float):
        self.room, self.d = gb * 2**30, {}
        self._bufs, self._turn = [None, None], 0  # two staging buffers: (tensor, event of the copy that read it)
        self._pending, self._pend_ids = [], set()  # GPU -> host copies in flight: (idx, counts, pinned buffer, event)

    def get(self, idx, dev):
        """The batch's states on dev. On a GPU they are gathered into one of two pinned staging buffers and copied
        asynchronously: a copy from pageable memory waits for the GPU's queue to drain (an implicit stream sync) once it
        exceeds the driver's small staging buffer (27 MB per 7B micro-batch)."""
        if self._pending:
            self._settle(block=any(i in self._pend_ids for i in idx))
        if not all(i in self.d for i in idx):
            return None
        parts = [self.d[i] for i in idx]
        cuda = torch.device(dev).type == "cuda"
        n, d = sum(p.shape[0] for p in parts), parts[0].shape[1]
        self._turn ^= 1
        buf, ev = self._bufs[self._turn] or (None, None)
        if ev is not None:
            ev.synchronize()  # the copy two batches ago that read this buffer (long done)
        if buf is None or buf.numel() < n * d or buf.dtype != parts[0].dtype:
            buf = torch.empty(int(n * d * 1.25) + 1, dtype=parts[0].dtype, pin_memory=cuda)
        view = buf[: n * d].view(n, d)
        torch.cat(parts, out=view)
        if not cuda:
            self._bufs[self._turn] = (buf, None)
            return view.clone()
        out = view.to(dev, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(torch.device(dev)))  # the stream that ran the copy (cuda:1 for a replica)
        self._bufs[self._turn] = (buf, ev)
        return out

    def put(self, idx, counts, ht) -> None:
        need = ht.numel() * ht.element_size()
        if need > self.room:
            return
        self.room -= need
        if ht.device.type != "cuda":
            for i, t in zip(idx, ht.cpu().split(counts)):
                self.d[i] = t
            return
        # Asynchronous copy into pinned memory; entries land in d once the copy is done (a blocking .cpu() here waited
        # for the GPU queue on every teacher batch).
        self._settle(block=False)
        buf = torch.empty(ht.shape, dtype=ht.dtype, pin_memory=True)
        buf.copy_(ht, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(ht.device))
        self._pending.append((list(idx), list(counts), buf, ev))
        self._pend_ids.update(idx)

    def _settle(self, block: bool) -> None:
        keep = []
        for idx, counts, buf, ev in self._pending:
            if block or ev.query():
                ev.synchronize()
                for i, t in zip(idx, buf.split(counts)):
                    self.d[i] = t.clone()  # pageable; the pinned buffer returns to the allocator
                self._pend_ids.difference_update(idx)
            else:
                keep.append((idx, counts, buf, ev))
        self._pending = keep

    def flush(self) -> None:
        """Wait for every copy in flight (before reading d directly)."""
        self._settle(block=True)


def train(student, teacher, qlinears, examples, cfg: QATConfig, evaluate=None, log=print, after_step=None, tables=(), cache=None, clock=None, teacher_head=None, pair=None,
          watch=None):
    """Train in place. evaluate() -> float (calibration r) is called at cfg.eval_at fractions; the best state is kept by
    the caller through its own snapshot inside evaluate.
    pair: (quantkit.pair.Pair, rank) to train as one of two replicas (in-place layers only): replica 0's clock decides when
    to stop, every gradient is averaged with the other replica's, and each micro-batch has tokens to score."""
    import random

    pr_, rank = pair if pair is not None else (None, 0)

    dev = next(student.parameters()).device
    rng = random.Random(cfg.seed)
    inplace = clock is not None  # InplaceLinear layers: they update themselves inside backward
    qset = {id(p) for q in qlinears.values() for p in (q.weight, q.scale) if p is not None} | {id(p) for t in tables for p in (t.latent, t.step)}
    latents = [q.weight for q in qlinears.values() if q.trains_latent and not inplace] + [t.latent for t in tables]
    scales = [q.scale for q in qlinears.values() if not inplace] + [t.step for t in tables]
    rest = []
    for n, p in student.named_parameters():
        if id(p) in qset:
            continue
        vocab_param = "embed_tokens" in n or n.startswith("lm_head")
        p.requires_grad_((cfg.train_bias or not n.endswith("bias")) and (cfg.train_vocab or not vocab_param))
        if p.requires_grad:
            rest.append(p)
    # bf16 parameters are trained through float32 masters so small updates are not lost.
    masters = [p.detach().float().clone().requires_grad_(True) for p in rest]
    do_compile = dev.type == "cuda" if cfg.compile is None else cfg.compile
    trained_q = [q for q in qlinears.values() if q.trains_latent and not inplace]
    fused = FusedLatentAdam(trained_q, cfg.betas, do_compile) if cfg.fused and trained_q else None
    for q in qlinears.values():
        if isinstance(q, QLinear):
            q.fq_compiled = do_compile
    if cfg.compile_layers and do_compile:
        # SN56_COMPILE_TEACHER=0: compile the student's layers only. Both models share the decoder layer's code object, so
        # the teacher's no-grad variants use up dynamo's recompile limit and the student's later variants run eager
        # (gemma3 g3ft profile: GPU busy 43 %, 50k kernel launches per step). The teacher's hidden states are cached
        # after the first epoch, so it runs eager only for that epoch.
        for m in (student, teacher) if os.environ.get("SN56_COMPILE_TEACHER", "1") == "1" else (student,):
            if m is not None:
                compile_layers(m)
    table_latents = [t.latent for t in tables]
    dummy = [torch.zeros(1, device=dev, requires_grad=True)]
    opt = torch.optim.AdamW(
        [{"params": (table_latents or dummy) if fused or inplace else latents, "lr": cfg.lr}, {"params": scales or [torch.zeros(1, device=dev, requires_grad=True)], "lr": cfg.lr * cfg.lr_scale_mult}, {"params": masters, "lr": cfg.lr_rest}],
        betas=cfg.betas, weight_decay=0.0, fused=dev.type == "cuda")
    base = [g["lr"] for g in opt.param_groups]
    n_long = sum(len(e[0]) > cfg.batch_tokens for e in examples)
    if n_long and n_long < len(examples):
        log(f"qat: {n_long} of {len(examples)} examples are longer than the {cfg.batch_tokens}-token micro-batch: left out")
    report_tokens = getattr(after_step, 'report_tokens', None)
    if report_tokens is not None:
        epoch_tokens = sum(len(e[0]) for e in examples if len(e[0]) <= cfg.batch_tokens)
    t0, step, run, seen, todo = time.time(), 0, [], 0, list(cfg.eval_at)
    computed = 0
    w_last, w_hist, w_best, w_up, w_stop = time.time(), [], float("inf"), 0, False
    neg_gen = torch.Generator(device=dev).manual_seed(cfg.seed + 104729) if pr_ is not None else None
    cfg.watch_history = w_hist
    epoch, cache = [], TeacherCache(cfg.cache_teacher_gb) if cache is None else cache
    vocab = student.lm_head.weight.shape[0]
    seen_ids = torch.zeros(vocab, dtype=torch.bool)
    for ids_, _ in examples:
        seen_ids[torch.tensor(ids_)] = True
    used, unseen = seen_ids.nonzero().squeeze(1).to(dev), (~seen_ids).nonzero().squeeze(1).to(dev)
    pos_of = torch.full((vocab,), -1, dtype=torch.long, device=dev)
    pos_of[used] = torch.arange(used.numel(), device=dev)
    # Head width a multiple of 64 (a few more random negatives): an unaligned width sends the head's matmuls to a slow
    # legacy kernel (cutlass_75 ... align1, ~10% of a 1.5B step on an H100).
    n_neg = min(cfg.negatives, unseen.numel())
    if unseen.numel() and (used.numel() + n_neg) % 64:
        n_neg = min(unseen.numel(), n_neg + (-(used.numel() + n_neg)) % 64)
    log(f"qat vocabulary: {used.numel()} of {vocab} ids used; softmax over them plus {n_neg} random others")
    from quantkit_p45.heads import transform

    head_scale, head_cap = transform(student.config)
    student.train()
    _no_packed_check()
    from quantkit_p45.mfu import Meter, attn_width, matmul_weights, trained_tokens

    meter = Meter("qat", dev)
    from quantkit_p45.prof import StepProfiler

    prof = StepProfiler("qat", (20, 26), log)
    # One profiler per process: a second one (the paired replica's thread) crashes CUPTI. A DDP rank 1 is its own process.
    if rank != 0 and not (type(pr_).__name__ == "DistPair" and os.environ.get("SN56_PROFILE_RANK1") == "1"):
        prof.on = False
    n_dec, n_layers = matmul_weights(student.model.layers, student.config), len(student.model.layers)
    a_w = attn_width(student.config)
    ckpt = sum(bool(getattr(l, "gradient_checkpointing", False)) for l in student.model.layers) / max(n_layers, 1)
    while True:
        frac = 1.0 if w_stop else max((time.time() - t0) / cfg.seconds, step / cfg.max_steps)
        if pr_ is not None:
            frac = pr_.value(("frac", step), rank, frac)
            if frac is None:  # replica 0 gone
                break
        if frac >= 1.0:
            break
        if watch is not None and cfg.watch_every > 0 and time.time() - w_last >= cfg.watch_every:
            student.eval()
            from quantkit_p45 import timeline

            prev_tag = timeline.set_phase("held-out kl")  # the timeline attributes this pause to its cause
            try:
                v = watch()
            except torch.OutOfMemoryError:
                v = None
                torch.cuda.empty_cache()
            finally:
                timeline.set_phase(prev_tag)
            student.train()
            w_last = time.time()
            if v is not None:
                k = run[-cfg.log_every :]
                tr = float(torch.stack(k).mean(0)[1]) if k else float("nan")
                w_hist.append((round(frac, 3), step, v))
                w_best = min(w_best, v)
                rising = cfg.watch_stop > 0 and v > w_best * (1 + cfg.watch_stop)
                w_up = w_up + 1 if rising else 0
                log(f"qat {frac:5.1%} step {step}: held-out kl {v:.4f} (train kl {tr:.4f}, best held-out {w_best:.4f})")
                if w_up >= 2:
                    log("held-out kl rising at two checks in a row: stopping")
                    w_stop = True
                    continue  # through the loop top, so a paired replica sees frac 1.0 and stops with this one
        if todo and frac >= todo[0]:
            todo.pop(0)
            if evaluate is not None:
                student.eval()
                r = evaluate()
                student.train()
                cfg.history.append((round(frac, 3), step, r))
                log(f"qat {frac:5.1%} step {step}: calibration r {r:.4f}")
        mult = min(1.0, frac / cfg.warmup) if frac < cfg.warmup else cfg.floor + (1 - cfg.floor) * 0.5 * (1 + math.cos(math.pi * (frac - cfg.warmup) / (1 - cfg.warmup)))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * max(mult, 1e-3) * cfg.lr_gain[0]
        if inplace:
            clock.start(step + 1, opt.param_groups[0]["lr"], opt.param_groups[1]["lr"], cfg.accum, cfg.clip)
        for q in list(qlinears.values()) + list(tables):
            q.begin_step()
        # Paired replicas run in two threads: each draws from its own generator (the global one would interleave them
        # nondeterministically); one GPU keeps the global generator, as before.
        neg = unseen[torch.randint(0, unseen.numel(), (n_neg,), device=dev, generator=neg_gen)] if unseen.numel() else unseen
        sub = torch.cat([used, neg])
        head_mod = student.lm_head
        Ws = head_mod.rows(sub) if hasattr(head_mod, "rows") else head_mod.weight.index_select(0, sub)
        Ws_leaf = Ws.detach().requires_grad_(True)
        th = teacher.lm_head.weight if teacher is not None else teacher_head
        Wt = th.index_select(0, sub) if cfg.ce_weight < 1.0 and th is not None else None
        ce_sum = kl_sum = 0.0
        sw_n = n_pos = 0.0
        for _ in range(cfg.accum):
            if not epoch:
                epoch = batches(examples, cfg.batch_tokens, rng)
            while True:  # replicas must run the same number of backward passes: draw again past an empty batch
                idx = epoch.pop()
                ids, lab, att = collate(examples, idx, dev)
                scored = lab[:, 1:] != -100
                pos = att[:, 1:].bool() if cfg.prompt_kl > 0 else scored
                fa, fb, counts = positions(examples, idx, cfg.prompt_kl > 0, dev)
                tgt = pos_of[ids.view(-1).index_select(0, fa + 1)]
                if tgt.numel() or pr_ is None:
                    break
                if not epoch:
                    epoch = batches(examples, cfg.batch_tokens, rng)
            if tgt.numel() == 0:
                continue
            ht, t_ran = None, False
            if Wt is not None:
                with torch.no_grad():
                    ht = cache.get(idx, dev)
                    if ht is None:  # teacher given, or a cache that covers every example
                        ht = _hidden(teacher, ids, att, fa)
                        cache.put(idx, counts, ht)
                        t_ran = True
            hs = _hidden(student, ids, att, fa)
            # The score is the mean over examples of each example's mean token loss: weight tokens accordingly.
            w = scored / scored.sum(1, keepdim=True).clamp_min(1)
            if cfg.prompt_kl > 0:
                pr = pos & ~scored
                w = w + cfg.prompt_kl * pr / pr.sum(1, keepdim=True).clamp_min(1)
            lab_pos = scored.reshape(-1).index_select(0, fb) if cfg.prompt_kl > 0 else None  # label positions (CE switch)
            w = w.reshape(-1).index_select(0, fb)
            w = w / w.sum()
            ce, kl, sw = chunked_losses(Ws_leaf, Wt, hs, ht, tgt, w, logit_scale=head_scale, softcap=head_cap, lab=lab_pos)
            sw_n, n_pos = sw_n + sw, n_pos + tgt.numel()
            ((cfg.ce_weight * ce + (1 - cfg.ce_weight) * kl) / cfg.accum).backward()
            ce_sum, kl_sum = ce_sum + ce.detach() / cfg.accum, kl_sum + kl.detach() / cfg.accum
            lens = [len(examples[i][0]) for i in idx]
            seen += sum(lens)
            computed += max(lens) * len(lens)  # right-padded to the batch's longest: the padding share in the logs
            f_lin, f_att = trained_tokens(n_dec, a_w, n_layers, lens)
            f_head = 2.0 * Ws.shape[0] * Ws.shape[1] * tgt.numel()
            meter.add(3 * (f_lin + f_att) + 3 * f_head + (f_head if Wt is not None else 0.0) + (f_lin + f_att if t_ran else 0.0),
                      recompute=ckpt * (f_lin + f_att))
        if inplace:
            clock.flush()  # overlap mode: the last layer's deferred update (no-op otherwise)
        if Ws_leaf.grad is not None and Ws.requires_grad:
            Ws.backward(Ws_leaf.grad)
        if fused:
            norms = [q.cached.grad.norm(dtype=torch.float32) for q in trained_q if q.cached.grad is not None]
            # On the GPU in float64, as the Python float it replaces (bit-identical): no sync per step.
            coef = (cfg.clip / (torch.stack(norms).norm().double() + 1e-6)).clamp(max=1.0).float()
            fused.step(opt.param_groups[0]["lr"], coef)
            for q in qlinears.values():
                if not q.trains_latent:
                    q.end_step()
                elif getattr(q, "lattice", None) == "e8" and q.scale.grad is not None:
                    q.scale.grad.zero_()  # E8 steps stay frozen (the fused update's step gradient is the scalar grid's)
            for t in tables:
                t.end_step()
        else:
            for q in list(qlinears.values()) + list(tables):
                q.end_step()
        if pr_ is not None and not pr_.aborted:
            with torch.no_grad():
                ps_ = [p for g in opt.param_groups[:2] for p in g["params"]] + rest  # group 2 holds the masters of rest
                if getattr(pr_, "flat", False):  # quantkit.sep_ddp.FlatPair: one all-reduce of every gradient per step
                    for p in ps_:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                    pr_.avg_flat_(("g", step), rank, [p.grad for p in ps_])
                else:
                    for i, p in enumerate(ps_):
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        if not pr_.avg_(("g", step, i), rank, p.grad):
                            break
        with torch.no_grad():
            for m, p in zip(masters, rest):
                m.grad = None if p.grad is None else p.grad.float()
                p.grad = None
        if fused:
            torch.nn.utils.clip_grad_norm_([p for p in table_latents + scales + masters if p.grad is not None], cfg.clip)
        else:
            torch.nn.utils.clip_grad_norm_(latents + scales + masters, cfg.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for m, p in zip(masters, rest):
                p.data.copy_(m.data)
            for s in scales:
                s.data.clamp_(min=1e-7)
        if report_tokens is not None:
            report_tokens(seen, epoch_tokens)
        if after_step is not None and after_step(frac):  # True: stop (the loop top then sees frac 1.0)
            w_stop = True
        step += 1
        prof.step(step)
        run.append(torch.stack([torch.as_tensor(ce_sum, dtype=torch.float32, device=dev), torch.as_tensor(kl_sum, dtype=torch.float32, device=dev),
                                torch.as_tensor(sw_n, dtype=torch.float32, device=dev) / max(n_pos, 1)]))
        if step % cfg.log_every == 0:  # the only read of the losses: one sync per log line, not two per step
            k = torch.stack(run[-cfg.log_every :]).mean(0).tolist()
            run = run[-cfg.log_every :]
            el = time.time() - t0
            swt = f" label-loss positions {k[2]:.2%}" if os.environ.get("SN56_CE_TEACHER_NLL", "0") not in ("", "0") else ""
            log(f"qat step {step} {frac:5.1%} ce {k[0]:.4f} kl {k[1]:.4f}{swt} {seen / el:.0f} tok/s {meter.text()}")
    student.eval()
    log(f"qat done: {step} steps, {seen / 1e6:.2f} M tokens, {time.time() - t0:.0f} s, padding {1 - seen / max(computed, 1):.1%}")
    meter.done(log)
    return step


@torch.no_grad()
def label_nll_share(model, examples, nll: float, n_examples: int = 96, chunk: int = 2048, seed: int = 0) -> float:
    """Share of label positions where the model's own loss on the label exceeds nll nats, over a sample of training
    examples (bf16 teacher before quantisation). Measured shares: t1328 0.12-0.17% (normal task), taa77 ~1.0% (the
    Qwen3 eval template's empty think block the teacher never learnt). A high share means the label-CE switch
    (SN56_CE_TEACHER_NLL) will lower r far below the teacher's: freeform then has slack to spend on bytes."""
    import random

    import torch.nn.functional as F

    from quantkit_p45.heads import logits as head_logits

    dev = next(model.parameters()).device
    pick = random.Random(seed).sample(range(len(examples)), min(n_examples, len(examples)))
    hit = tot = 0
    for k in pick:
        ids, lab = examples[k]
        x = torch.tensor([ids], device=dev)
        y = torch.tensor(lab[1:], device=dev)
        pos = (y != -100).nonzero().squeeze(1)
        if pos.numel() == 0:
            continue
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, :-1].index_select(0, pos)
        tgt = y.index_select(0, pos)
        for a in range(0, tgt.numel(), chunk):
            loss = F.cross_entropy(head_logits(model, h[a : a + chunk]).float(), tgt[a : a + chunk], reduction="none")
            hit += int((loss > nll).sum())
        tot += int(tgt.numel())
    return hit / max(tot, 1)
