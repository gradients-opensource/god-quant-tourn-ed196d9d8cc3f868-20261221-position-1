import math
import os
import time
from dataclasses import dataclass, field
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from quantkit.bf16 import bf16_round as _bf16_round_bits
from quantkit.quant import GroupQuant, bf16_round, sdpa_ctx
_QBF_CAST = os.environ.get('SN56_QAT_BF16', '') == 'cast'

def _qbf(x):
    return x.to(torch.bfloat16).float() if _QBF_CAST else bf16_round(x)

class _FakeQuant(torch.autograd.Function):

    @staticmethod
    def forward(ctx, W, s, z, lo, hi, dead=0.0, col=None):
        ctx.save_for_backward(W, s, z)
        ctx.lo, ctx.hi, ctx.col = (lo, hi, col)
        o, i = W.shape
        sb = _qbf(s)
        x = W.view(o, z.shape[1], -1) / sb.unsqueeze(-1)
        if col is not None:
            x = x / col
        if dead:
            x = x.sub_(torch.sign(x), alpha=dead)
        x = x.add_(z.unsqueeze(-1)).round_().clamp_(lo, hi).sub_(z.unsqueeze(-1)).mul_(sb.unsqueeze(-1))
        if col is not None:
            x = x.mul_(col)
        return x.view(o, i).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, g):
        W, s, z = ctx.saved_tensors
        o, i = W.shape
        sb = _qbf(s).unsqueeze(-1)
        zz = z.unsqueeze(-1)
        x = W.view(o, z.shape[1], -1) / sb
        if ctx.col is not None:
            x = x / ctx.col
        x = x + zz
        g = g.float().view_as(x)
        inside = (x >= ctx.lo - 0.5) & (x <= ctx.hi + 0.5)
        r = x.round().clamp_(ctx.lo, ctx.hi)
        d = g * torch.where(inside, r - x, r - zz)
        gs = (d if ctx.col is None else d * ctx.col).sum(-1)
        return ((g * inside).view(o, i), gs, None, None, None, None, None)

def _fused_update(W, m, v, g, s, z, col, lo, hi, lr, b1, b2, c1, c2, eps, scale_g):
    t = _qbf(s).unsqueeze(-1)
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

def _scale_grad(W, g, s, z, col, lo, hi, scale_g):
    t = _qbf(s).unsqueeze(-1)
    t = t * col
    x = W / t + z.unsqueeze(-1)
    inside = (x >= lo - 0.5) & (x <= hi + 0.5)
    gf = g.float() * scale_g
    r = x.round().clamp(lo, hi)
    return (gf * torch.where(inside, r - x, r - z.unsqueeze(-1)) * col).sum(-1)
_OV: dict = {'side': None}

def overlap_sync() -> None:
    if _OV.get('side') is not None:
        torch.cuda.current_stream().wait_stream(_OV['side'])
_compiled: dict = {}
if os.environ.get('SN56_AOT_CACHE_CUSTOM', '0') == '1':
    import torch._functorch.config as _fcfg
    _fcfg.autograd_cache_allow_custom_autograd_functions = True
import threading
import torch.fx._symbolic_trace as _fxst
_fx_local = threading.local()

def _thread_fx_symbolic_tracing() -> bool:
    return getattr(_fx_local, 'depth', 0) > 0 and (not torch.compiler.is_compiling())
if os.environ.get('SN56_FX_THREADLOCAL', '1') == '1' and (not getattr(_fxst.Tracer.trace, '_sn56_thread_local', False)):
    _orig_trace = _fxst.Tracer.trace

    def _trace(self, *a, **k):
        _fx_local.depth = getattr(_fx_local, 'depth', 0) + 1
        try:
            return _orig_trace(self, *a, **k)
        finally:
            _fx_local.depth -= 1
    _trace._sn56_thread_local = True
    _fxst.Tracer.trace = _trace
    _fxst.is_fx_symbolic_tracing = _thread_fx_symbolic_tracing

def cache_key() -> tuple:
    try:
        from torch._dynamo.utils import counters
        aot, ind, st = (counters.get('aot_autograd', {}), counters.get('inductor', {}), counters.get('stats', {}))
        return (st.get('unique_graphs', 0), aot.get('autograd_cache_hit', 0), aot.get('autograd_cache_miss', 0), aot.get('autograd_cache_bypass', 0), ind.get('fxgraph_cache_hit', 0), ind.get('fxgraph_cache_miss', 0))
    except Exception:
        return ()

def cache_stats(log, tag: str) -> None:
    try:
        from torch._dynamo.utils import counters
        aot, ind, st = (counters.get('aot_autograd', {}), counters.get('inductor', {}), counters.get('stats', {}))
        log(f"compile cache ({tag}): dynamo frames {st.get('unique_graphs', 0)} graphs / {st.get('calls_captured', 0)} calls; aot cache hit {aot.get('autograd_cache_hit', 0)} miss {aot.get('autograd_cache_miss', 0)} bypass {aot.get('autograd_cache_bypass', 0)}; fx cache hit {ind.get('fxgraph_cache_hit', 0)} miss {ind.get('fxgraph_cache_miss', 0)} bypass {ind.get('fxgraph_cache_bypass', 0)}")
    except Exception as ex:
        log(f'compile cache ({tag}): no counters ({type(ex).__name__})')

def compiled(fn, static: bool=False):
    static = static and os.environ.get('SN56_STATIC_COMPILE', '1') == '1'
    key = (fn, static)
    if key not in _compiled:
        if static:
            from torch import _dynamo
            _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 64)
            mode = os.environ.get('SN56_STATIC_MODE', 'max-autotune-no-cudagraphs')
            _compiled[key] = torch.compile(fn, dynamic=False, mode=None if mode == 'default' else mode)
        else:
            _compiled[key] = torch.compile(fn, dynamic=True)
    return _compiled[key]

class FusedLatentAdam:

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
            self.fn(W, torch.zeros_like(W), torch.zeros_like(W), torch.zeros(sh, dtype=torch.bfloat16, device=dev), q.scale.detach().clone(), q.zero, one if q.col is None else q.col, q.lo, q.hi, t[0], self.b1, self.b2, t[1] + 1, t[2] + 1, 1e-08, t[3] + 1)

    @torch.no_grad()
    def step(self, lr: float, scale_g: float, dev_scalars=None):
        dev = self.q[0].weight.device
        if self.one is None:
            self.one = torch.ones(1, device=dev)
        if dev_scalars is not None:
            (lr_t, c1, c2), sg = (dev_scalars, scale_g)
        else:
            self.t += 1
            vals = [lr, 1 - self.b1 ** self.t, 1 - self.b2 ** self.t] + ([] if torch.is_tensor(scale_g) else [scale_g])
            host = torch.tensor(vals, dtype=torch.float32)
            if dev.type == 'cuda':
                host = host.pin_memory()
            t = host.to(dev, non_blocking=True)
            self._host = host
            lr_t, c1, c2, sg = (t[0], t[1], t[2], scale_g if torch.is_tensor(scale_g) else t[3])
        for q, m, v in zip(self.q, self.m, self.v):
            g, q.cached = (q.cached.grad, None)
            if g is None:
                continue
            o, i = q.weight.shape
            G = q.zero.shape[1]
            sh = (o, G, i // G)
            q.scale.grad = self.fn(q.weight.data.view(sh), m.view(sh), v.view(sh), g.view(sh), q.scale.data, q.zero, self.one if q.col is None else q.col, q.lo, q.hi, lr_t, self.b1, self.b2, c1, c2, 1e-08, sg)
            if getattr(q, '_qn_mask', None) is not None:
                q.scale.grad.masked_fill_(q._qn_mask, 0)
                q._qn_mask = None

    @torch.no_grad()
    def scale_grads(self, scale_g) -> None:
        if self.one is None:
            self.one = torch.ones(1, device=self.q[0].weight.device)
        fa = compiled(_scale_grad, static=True)
        self._held = []
        for q in self.q:
            g, q.cached = (q.cached.grad, None)
            if g is None:
                self._held.append(None)
                continue
            o, i = q.weight.shape
            sh = (o, q.zero.shape[1], i // q.zero.shape[1])
            s_old = q.scale.detach().clone()
            q.scale.grad = fa(q.weight.data.view(sh), g.view(sh), s_old, q.zero, self.one if q.col is None else q.col, q.lo, q.hi, scale_g)
            self._held.append((g, s_old))

    @torch.no_grad()
    def latent_updates(self, lr: float, scale_g, side, on_layer) -> None:
        dev = self.q[0].weight.device
        self.t += 1
        host = torch.tensor([lr, 1 - self.b1 ** self.t, 1 - self.b2 ** self.t], dtype=torch.float32).pin_memory()
        t = host.to(dev, non_blocking=True)
        self._host = host
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for q, m, v, held in zip(self.q, self.m, self.v, self._held):
                if held is None:
                    continue
                g, s_old = held
                g.record_stream(side)
                s_old.record_stream(side)
                o, i = q.weight.shape
                sh = (o, q.zero.shape[1], i // q.zero.shape[1])
                self.fn(q.weight.data.view(sh), m.view(sh), v.view(sh), g.view(sh), s_old, q.zero, self.one if q.col is None else q.col, q.lo, q.hi, t[0], self.b1, self.b2, t[1], t[2], 1e-08, scale_g)
                q.begin_step()
                ev = torch.cuda.Event()
                ev.record(side)
                on_layer(q, ev)
        self._held = []
_EAGER_LOSS = [False]

def uncompile_layers(model) -> None:
    for layer in model.model.layers:
        layer._compiled_call_impl = None
    model._layers_compiled = False
    model._no_layer_compile = True
    _EAGER_LOSS[0] = True

def _layer_compile_kw() -> dict:
    mode = os.environ.get('SN56_LAYER_COMPILE_MODE', '')
    return {'mode': mode} if mode else {}

def compile_layers(model) -> None:
    if getattr(model, '_layers_compiled', False) or getattr(model, '_no_layer_compile', False):
        return
    raise_recompile_limit()
    if os.environ.get('SN56_EMB_GRAD', '1') == '1' and model.get_input_embeddings() is not None:

        def _need_grad(_m, _a, out):
            if torch.is_grad_enabled() and isinstance(out, torch.Tensor) and (not out.requires_grad):
                return out.requires_grad_(True)
            return None
        model.get_input_embeddings().register_forward_hook(_need_grad)
    scope = os.environ.get('SN56_COMPILE_SCOPE', 'layer')
    for layer in model.model.layers:
        if scope == 'mlp' and hasattr(layer, 'mlp'):
            layer.mlp.compile(dynamic=True, **_layer_compile_kw())
        else:
            layer.compile(dynamic=True, **_layer_compile_kw())
    model._layers_compiled = True

def raise_recompile_limit() -> int | None:
    v = os.environ.get('SN56_DYNAMO_LIMIT', '')
    if not v:
        return None
    n = int(v)
    import torch._dynamo
    cfg = torch._dynamo.config
    for k in ('recompile_limit', 'cache_size_limit'):
        if hasattr(cfg, k) and getattr(cfg, k) < n:
            setattr(cfg, k, n)
    if hasattr(cfg, 'accumulated_recompile_limit') and cfg.accumulated_recompile_limit < 4 * n:
        cfg.accumulated_recompile_limit = 4 * n
    return n

def _fq_plain(W, s, z, col, lo, hi):
    o, i = W.shape
    sb = _qbf(s).unsqueeze(-1)
    x = W.view(o, z.shape[1], -1) / sb / col
    x = (x + z.unsqueeze(-1)).round().clamp(lo, hi) - z.unsqueeze(-1)
    return (x * sb * col).view(o, i).to(torch.bfloat16)

class _Ctx:

    def save_for_backward(self, *t):
        self.saved_tensors = t
LAT_MARGIN = 0.45

class QLinear(torch.nn.Module):
    trains_latent = True

    def __init__(self, lin: torch.nn.Linear, gq: GroupQuant):
        super().__init__()
        dev = lin.weight.device
        self.bits, self.group = (gq.bits, gq.group_size)
        self.lo, self.hi, self.dead = (-(1 << gq.bits - 1), (1 << gq.bits - 1) - 1, 0.0)
        w = lin.weight.data.float()
        o, i = w.shape
        s = gq.scale.to(dev).float()
        z = (gq.zero if gq.zero is not None else torch.zeros_like(gq.scale)).to(dev).float()
        q = gq.q.to(dev).float().view(o, -1, gq.group_size)
        deq = (q - z.unsqueeze(-1)) * s.unsqueeze(-1)
        lim = LAT_MARGIN * s.unsqueeze(-1)
        lat = deq + torch.maximum(torch.minimum(w.view_as(deq) - deq, lim), -lim)
        self.weight = torch.nn.Parameter(lat.view(o, i).contiguous())
        self.scale = torch.nn.Parameter(s.clone())
        self.register_buffer('zero', z)
        self.bias = lin.bias
        self.in_features, self.out_features = (i, o)
    col: torch.Tensor | None = None
    cached: torch.Tensor | None = None
    _qn_mask = None

    def quantised_weight(self) -> torch.Tensor:
        if self.cached is not None and (self._qn_mask is None or self.training):
            return self.cached
        return _FakeQuant.apply(self.weight, self.scale, self.zero, self.lo, self.hi, self.dead, self.col)
    fq_compiled = False

    @torch.no_grad()
    def begin_step(self) -> None:
        if self.fq_compiled and (not self.dead):
            one = self.zero.new_ones(1) if self.col is None else self.col
            self.cached = compiled(_fq_plain, static=True)(self.weight, self.scale, self.zero, one, self.lo, self.hi).requires_grad_(True)
        else:
            self.cached = _FakeQuant.forward(_Ctx(), self.weight, self.scale, self.zero, self.lo, self.hi, self.dead, self.col).requires_grad_(True)
        self._qn_mask = None
        if _QN['p'] > 0 and self.trains_latent and self.training:
            o, i = self.weight.shape
            G = self.zero.shape[1]
            mk = torch.rand(o, G, device=self.weight.device) < _QN['p']
            w = torch.where(mk.unsqueeze(-1), self.weight.detach().view(o, G, -1).to(torch.bfloat16), self.cached.detach().view(o, G, -1))
            self.cached = w.view(o, i).contiguous().requires_grad_(True)
            self._qn_mask = mk
        if _STATIC_CACHED:
            torch._dynamo.mark_static(self.cached)

    @torch.no_grad()
    def end_step(self) -> None:
        g, self.cached = (self.cached.grad, None)
        if g is None:
            return
        ctx = _Ctx()
        ctx.saved_tensors, ctx.lo, ctx.hi, ctx.col = ((self.weight, self.scale, self.zero), self.lo, self.hi, self.col)
        self.weight.grad, self.scale.grad = _FakeQuant.backward(ctx, g)[:2]
        if self._qn_mask is not None:
            self.scale.grad.masked_fill_(self._qn_mask, 0)
            self._qn_mask = None

    def forward(self, x):
        return F.linear(x, self.quantised_weight(), None if self.bias is None else self.bias.to(x.dtype))

    @torch.no_grad()
    def export(self, host: bool=True) -> GroupQuant:
        o, i = self.weight.shape
        sb = self.scale.to(torch.bfloat16).float()
        x = self.weight.float().view(o, sb.shape[1], -1) / sb.unsqueeze(-1) + self.zero.unsqueeze(-1)
        q = x.round().clamp(self.lo, self.hi).view(o, i).to(torch.int8)
        if not host:
            return GroupQuant(q, sb.to(torch.bfloat16), self.zero.to(torch.int8, copy=True), self.bits, self.group)
        return GroupQuant(q.cpu(), sb.to(torch.bfloat16).cpu(), self.zero.to(torch.int8).cpu(), self.bits, self.group)

def group_to_host(g: GroupQuant) -> GroupQuant:
    if g.q.device.type == 'cpu':
        return g
    from dataclasses import replace
    return replace(g, q=g.q.cpu(), scale=g.scale.cpu(), zero=None if g.zero is None else g.zero.cpu())

def mse_init(w: torch.Tensor, bits: int, group: int, zeros=(-1, 0), ratios=None) -> GroupQuant:
    o, i = w.shape
    wg = w.float().view(o, i // group, group)
    lo, hi = (-(1 << bits - 1), (1 << bits - 1) - 1)
    amax = wg.abs().amax(-1, keepdim=True).clamp_min(1e-08)
    if ratios is None:
        ratios = [0.18 + 0.03 * k for k in range(15)] if bits == 2 else [0.1 + 0.01 * k for k in range(22)]
    best = None
    for z in zeros:
        for r in ratios:
            s = (amax * r).to(torch.bfloat16).float().clamp_min(1e-08)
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
    max_steps: int = 10 ** 9
    schedule: str = 'cosine'
    paused_s: float = 0.0
    frac: float = 0.0
    good: object = None
    batch_tokens: int = 4096
    accum: int = 2
    lr: float = 0.0001
    lr_scale_mult: float = 0.1
    lr_rest: float = 2e-05
    ce_weight: float = 0.0
    warmup: float = 0.02
    floor: float = 0.02
    wsd_decay: float = 0.3
    clip: float = 1.0
    betas: tuple = (0.9, 0.98)
    train_bias: bool = False
    train_vocab: bool = True
    negatives: int = 4096
    prompt_kl: float = 0.0
    compile_layers: bool = field(default_factory=lambda: os.environ.get('SN56_COMPILE_LAYERS', '1') == '1')
    fused: bool = True
    compile: bool | None = None
    cache_teacher_gb: float = 24.0
    seed: int = 0
    log_every: int = 50
    eval_at: tuple = ()
    watch_every: float = 0.0
    watch_stop: float = 0.0
    history: list = field(default_factory=list)
    ema: object = None
    distill_bits: int = 0
    ema_selected: bool = False

def wrap(model, inits: dict[str, GroupQuant], make=None) -> dict[str, QLinear]:
    out = {}
    mods = dict(model.named_modules())
    for name, gq in inits.items():
        path = name[:-len('.weight')]
        parent, leaf = path.rsplit('.', 1)
        q = (make or QLinear)(mods[path], gq)
        setattr(mods[parent], leaf, q)
        out[name] = q
    return out

def batches(examples: list[tuple[list[int], list[int]]], batch_tokens: int, rng, pool=None):
    src = range(len(examples)) if pool is None else pool
    order = [i for i in src if len(examples[i][0]) <= batch_tokens] or list(src)
    rng.shuffle(order)
    chunks = [sorted(order[k:k + 2048], key=lambda i: len(examples[i][0])) for k in range(0, len(order), 2048)]
    out = []
    for ch in chunks:
        cur, longest = ([], 0)
        for i in ch:
            n = len(examples[i][0])
            if cur and max(longest, n) * (len(cur) + 1) > batch_tokens:
                out.append(cur)
                cur, longest = ([], 0)
            cur.append(i)
            longest = max(longest, n)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out
_OOM_RETRY = os.environ.get('SN56_QAT_OOM_RETRY', '1') == '1'
_OOM_MAX_CHUNKS = int(os.environ.get('SN56_QAT_OOM_MAX_CHUNKS', '4') or 4)
_OOM_INJECT = {int(a): int(b) for a, b in (x.split(':') for x in os.environ.get('SN56_QAT_OOM_INJECT', '').split(',') if x)}

def _is_oom(e) -> bool:
    if isinstance(e, torch.OutOfMemoryError):
        return True
    m = str(e)
    return isinstance(e, RuntimeError) and any((k in m for k in ('CUDA out of memory', 'CUDA error: out of memory', 'CUBLAS_STATUS_ALLOC_FAILED')))

def split_rows(rows, k: int, lens) -> list:
    k = max(1, min(k, len(rows)))
    tot, parts, cur, acc = (sum((lens[i] for i in rows)), [], [], 0)
    for j, i in enumerate(rows):
        cur.append(i)
        acc += lens[i]
        left = k - len(parts) - 1
        if left > 0 and (acc * k >= tot * (len(parts) + 1) or len(rows) - j - 1 == left):
            parts.append(cur)
            cur = []
    if cur:
        parts.append(cur)
    return parts
PAD_MULT = max(1, int(os.environ.get('SN56_PAD_MULT', '8')))

def frame_len(idx_lens) -> int:
    n = max(idx_lens)
    return -(-n // PAD_MULT) * PAD_MULT if PAD_MULT > 1 else n

def _frame(examples, idx) -> int:
    return frame_len((len(examples[i][0]) for i in idx))

def collate(examples, idx, device):
    n = frame_len((len(examples[i][0]) for i in idx))
    ids = torch.zeros(len(idx), n, dtype=torch.long)
    lab = torch.full((len(idx), n), -100, dtype=torch.long)
    att = torch.zeros(len(idx), n, dtype=torch.long)
    for r, i in enumerate(idx):
        a, b = examples[i]
        ids[r, :len(a)] = torch.tensor(a)
        lab[r, :len(b)] = torch.tensor(b)
        att[r, :len(a)] = 1
    return (ids.to(device, non_blocking=True), lab.to(device, non_blocking=True), att.to(device, non_blocking=True))

def _hidden(model, ids, att, pos):
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state
    if pos.dtype == torch.bool:
        return h[:, :-1][pos]
    return h.view(-1, h.shape[-1]).index_select(0, pos)

def positions(examples, idx, prompts: bool, dev):
    n = frame_len((len(examples[i][0]) for i in idx))
    fa, fb, counts = ([], [], [])
    for r, i in enumerate(idx):
        ids, lab = examples[i]
        js = range(len(ids) - 1) if prompts else [j for j in range(len(lab) - 1) if lab[j + 1] != -100]
        fa.extend((r * n + j for j in js))
        fb.extend((r * (n - 1) + j for j in js))
        counts.append(len(js))
    t = torch.tensor([fa, fb], dtype=torch.long)
    if torch.device(dev).type == 'cuda':
        t = t.pin_memory()
    t = t.to(dev, non_blocking=True)
    return (t[0], t[1], counts)

def _no_packed_check():
    try:
        import transformers.masking_utils as mu
    except ImportError:
        return
    if hasattr(mu, 'find_packed_sequence_indices') and (not getattr(mu, '_sn56_no_pack', False)):
        mu.find_packed_sequence_indices = lambda position_ids: None
        mu._sn56_no_pack = True
_KL_REV = float(os.environ.get('SN56_KL_REV', '0') or 0)
_KL_ENTW = float(os.environ.get('SN56_KL_ENTW', '0') or 0)
_CE_ENT_MAX = float(os.environ.get('SN56_CE_ENT_MAX', '0') or 0)
_CE_ENT_BOOST = float(os.environ.get('SN56_CE_ENT_BOOST', '0') or 0)
_CE_ENT_BOOST_H = float(os.environ.get('SN56_CE_ENT_BOOST_H', '1.0') or 1.0)
_KD_T = float(os.environ.get('SN56_KD_TEMP', '1') or 1)
_GOLD_DELTA = 0.0
_SHORTQ_W = float(os.environ.get('SN56_SHORTQ_W', '1') or 1)
_CE_LATE = float(os.environ.get('SN56_CE_LATE', '1') or 1)
_CE_LATE_W = float(os.environ.get('SN56_CE_LATE_W', '0') or 0)
_CE_LABELS_ONLY = os.environ.get('SN56_CE_LABELS_ONLY', '0') == '1'
_SHORTQ_TOK = int(os.environ.get('SN56_SHORTQ_TOK', '100'))
_CE_SHORT = float(os.environ.get('SN56_CE_SHORT', '0') or 0)
_CE_FADE = float(os.environ.get('SN56_CE_FADE', '0') or 0)

def _ce_fade(frac: float) -> float:
    if not 0 < _CE_FADE < 1 or frac < _CE_FADE:
        return 1.0
    return max(0.0001, (1.0 - frac) / (1.0 - _CE_FADE))
_CE_SHORT_TOK = int(os.environ.get('SN56_CE_SHORT_TOK', '2'))
_NEFT = float(os.environ.get('SN56_NEFT', '0') or 0)
_NEFT_ON = [False]

def _neft_hook(module, inp, out):
    if not _NEFT_ON[0]:
        return out
    n = out.shape[-2] * out.shape[-1]
    return out + torch.empty_like(out).uniform_(-1.0, 1.0) * (_NEFT / math.sqrt(n))
_HARD_W = float(os.environ.get('SN56_HARD_W', '0') or 0)
_HARD_CLIP = float(os.environ.get('SN56_HARD_CLIP', '3') or 3)
_LR_RESTART = float(os.environ.get('SN56_LR_RESTART', '0') or 0)
_LR_RESTART_PEAK = float(os.environ.get('SN56_LR_RESTART_PEAK', '0.5') or 0.5)
_SNAP_AT = float(os.environ.get('SN56_SNAP_AT', '0') or 0)
_SNAP_W = float(os.environ.get('SN56_SNAP_W', '0.5') or 0.5)
_HL_AT = float(os.environ.get('SN56_HL_AT', '0') or 0)
_HL_EASY = float(os.environ.get('SN56_HL_EASY', '0.4') or 0.4)
_HL_KEEP = float(os.environ.get('SN56_HL_KEEP', '0.2') or 0.2)
_HO_ROWS = int(os.environ.get('SN56_HOLDOUT_ROWS', '0') or 0)
_HO_EVERY = int(os.environ.get('SN56_HOLDOUT_EVERY', '400') or 400)
_GEN_FRONT = float(os.environ.get('SN56_GEN_FRONT', '0') or 0)
_MON_FILE = os.environ.get('SN56_MONITOR_FILE', '')
_TSAMP = float(os.environ.get('SN56_TSAMP', '0') or 0)
_PCOR = float(os.environ.get('SN56_PCOR', '0') or 0)
_PCOR_B = float(os.environ.get('SN56_PCOR_B', '0.5') or 0.5)
_PCOR_MC = os.environ.get('SN56_PCOR_MC', '0') not in ('', '0')
_PCOR_CE = os.environ.get('SN56_PCOR_CE', '0') not in ('', '0')
_QN = {'p0': float(os.environ.get('SN56_QNOISE', '0') or 0), 'off': float(os.environ.get('SN56_QNOISE_OFF', '0.8') or 0.8), 'p': 0.0}
_DROP = float(os.environ.get('SN56_DROP', '0') or 0)
_DROP_MC = os.environ.get('SN56_DROP_MC', '0') == '1'
_DROP_ROWS = {'m': None, 'row': None, 'on': False}
_DROP_FROM = int(os.environ.get('SN56_DROP_FROM_EPOCH', '1') or 1)
_DROP_TOK = float(os.environ.get('SN56_DROP_TOK_NLL', '0') or 0)
_DROP_WHERE = os.environ.get('SN56_DROP_WHERE', 'both') or 'both'
NOSWITCH_FROM = None
_EXTRA_CE = os.environ.get('SN56_EXTRA_CE', '0') == '1'
_EXTRA_W = float(os.environ.get('SN56_EXTRA_W', '1') or 1)

@torch.no_grad()
def tsamp_replace(ids, lab, fa, fb, scored, ht, Wt_used, used, row_ok, logit_scale, softcap, gen, rate):
    from quantkit.heads import apply
    n = ids.shape[1]
    lab_k = scored.reshape(-1).index_select(0, fb)
    cand = lab_k & row_ok.index_select(0, torch.div(fa, n, rounding_mode='floor'))
    pick = cand & (torch.rand(fa.shape, device=fa.device, generator=gen) < rate)
    k = pick.nonzero().squeeze(1)
    if k.numel() == 0:
        return (ids, lab, 0, 0)
    z = apply(F.linear(ht.index_select(0, k), Wt_used).float(), logit_scale, softcap)
    new = used.index_select(0, torch.multinomial(torch.softmax(z, -1), 1, generator=gen).squeeze(1))
    flat = fa.index_select(0, k) + 1
    ids = ids.clone()
    changed = int((ids.view(-1).index_select(0, flat) != new).sum())
    ids.view(-1).index_copy_(0, flat, new)
    return (ids, lab, int(k.numel()), changed)

@torch.no_grad()
def holdout_rows(student, teacher, examples, idxs, dev, logit_scale, softcap, batch_tokens: int=4096):
    from quantkit.heads import apply
    Ws, Wt = (student.lm_head.weight, teacher.lm_head.weight)
    n = len(idxs)
    s_ce, tc, kl_r, cnt = (torch.zeros(n), torch.zeros(n), torch.zeros(n), torch.zeros(n))
    order = sorted(range(n), key=lambda k: len(examples[idxs[k]][0]))
    groups, cur, longest = ([], [], 0)
    for k in order:
        ln = len(examples[idxs[k]][0])
        if cur and max(longest, ln) * (len(cur) + 1) > batch_tokens:
            groups.append(cur)
            cur, longest = ([], 0)
        cur.append(k)
        longest = max(longest, ln)
    if cur:
        groups.append(cur)
    for g in groups:
        idx = [idxs[k] for k in g]
        ids, lab, att = collate(examples, idx, dev)
        fa, _, counts = positions(examples, idx, False, dev)
        if fa.numel() == 0:
            continue
        hs, ht = (_hidden(student, ids, att, fa), _hidden(teacher, ids, att, fa))
        tgt = ids.view(-1).index_select(0, fa + 1)
        rows = torch.repeat_interleave(torch.tensor(g), torch.tensor(counts))
        for c in range(0, tgt.numel(), 512):
            ls = F.log_softmax(apply(F.linear(hs[c:c + 512], Ws).float(), logit_scale, softcap), -1)
            tl = F.log_softmax(apply(F.linear(ht[c:c + 512], Wt).float(), logit_scale, softcap), -1)
            t_ = tgt[c:c + 512].unsqueeze(1)
            r_ = rows[c:c + 512]
            s_ce.index_add_(0, r_, (-ls.gather(1, t_).squeeze(1)).cpu())
            tc.index_add_(0, r_, (-tl.gather(1, t_).squeeze(1)).cpu())
            kl_r.index_add_(0, r_, (tl.exp() * (tl - ls)).sum(-1).cpu())
            cnt.index_add_(0, r_, torch.ones(r_.numel()))
    c = cnt.clamp_min(1)
    return (s_ce / c, tc / c, kl_r / c)

def _chunk_losses(Ws, Wt, hs, ht, tgt, w, logit_scale, softcap=None, ce_nll=0.0, lab=None, want_pos=False):
    from quantkit.heads import apply
    zs = apply(F.linear(hs, Ws).float(), logit_scale, softcap)
    ls = F.log_softmax(zs, -1)
    ce = -ls.gather(1, tgt.unsqueeze(1)).squeeze(1)
    if _CE_LABELS_ONLY and lab is not None:
        ce = ce * lab if lab.is_floating_point() else torch.where(lab, ce, torch.zeros_like(ce))
    if Wt is None:
        return ((w * ce).sum(), (w * ce).sum() * 0, (w * ce).sum().detach() * 0)
    with torch.no_grad():
        zt = apply(F.linear(ht, Wt).float(), logit_scale, softcap)
        tl = F.log_softmax(zt, -1)
        if _GOLD_DELTA > 0 and lab is not None:
            m_ = lab > 0 if lab.is_floating_point() else lab
            mf_ = m_.float()
            n_ = mf_.sum().clamp_min(1.0)
            pg_ = tl.gather(1, tgt.unsqueeze(1)).squeeze(1).clamp(max=-1e-06)
            q_ = -torch.expm1(pg_)
            goal_ = (-pg_ * mf_).sum() / n_ + _GOLD_DELTA
            lo_ = torch.zeros((), device=tl.device)
            hi_ = torch.full((), 20.0, device=tl.device)
            for _ in range(30):
                d_ = 0.5 * (lo_ + hi_)
                nll_ = -(pg_ - d_) + torch.log(torch.exp(pg_ - d_) + q_)
                up_ = (nll_ * mf_).sum() / n_ < goal_
                lo_, hi_ = (torch.where(up_, d_, lo_), torch.where(up_, hi_, d_))
            d_ = 0.5 * (lo_ + hi_) * mf_
            lz_ = torch.log(torch.exp(pg_ - d_) + q_)
            tl = tl - lz_.unsqueeze(1)
            tl = tl.scatter_add(1, tgt.unsqueeze(1), (-d_).unsqueeze(1))
    if _KD_T != 1.0:
        lt_T = F.log_softmax(zt / _KD_T, -1)
        ls_T = F.log_softmax(zs / _KD_T, -1)
        kl = (lt_T.exp() * (lt_T - ls_T)).sum(-1) * (_KD_T * _KD_T)
    else:
        kl = (tl.exp() * (tl - ls)).sum(-1)
    if _KL_REV > 0:
        kl = (1.0 - _KL_REV) * kl + _KL_REV * (ls.exp() * (ls - tl)).sum(-1)
    ce_sw = ce
    if _KL_ENTW > 0 or _CE_ENT_MAX > 0 or (_CE_ENT_BOOST > 0 and lab is not None):
        with torch.no_grad():
            ht_ent = -(tl.exp() * tl).sum(-1)
        if _CE_ENT_BOOST > 0 and lab is not None:
            with torch.no_grad():
                bst = (ht_ent >= _CE_ENT_BOOST_H) & (lab == 1.0 if lab.is_floating_point() else lab)
            ce = torch.where(bst, ce * _CE_ENT_BOOST, ce)
        if _CE_ENT_MAX > 0:
            ce = torch.where(ht_ent < _CE_ENT_MAX, ce, torch.zeros_like(ce))
        if _KL_ENTW > 0:
            with torch.no_grad():
                f = 1.0 + _KL_ENTW * ht_ent
                f = f * (w.sum() / (w * f).sum().clamp(min=1e-12) if w.numel() else 1.0)
            kl = kl * f
    sw = (w * ce).sum().detach() * 0
    if ce_nll > 0:
        hit = -tl.gather(1, tgt.unsqueeze(1)).squeeze(1) > ce_nll
        if lab is not None:
            hit = hit & (lab > 0 if lab.is_floating_point() else lab)
        kl, sw = (torch.where(hit, ce_sw, kl), hit.sum().float())
    if want_pos:
        return ((w * ce).sum(), (w * kl).sum(), sw, kl.detach())
    return ((w * ce).sum(), (w * kl).sum(), sw)
_NAN_DEBUG = os.environ.get('SN56_NAN_DEBUG', '0') == '1'
GUARD = [False]

class BrokenWeights(RuntimeError):
    pass

class Diverged(RuntimeError):
    pass

class LastGood:

    def __init__(self, qlinears, params, opt, dev, log):
        self.names = [(n, q) for n, q in qlinears.items() if hasattr(q, 'X')]
        self.q = [q for _, q in self.names]
        self.live = [t for q in self.q for t in (q.X, q.scale)] + [p.data for p in params]
        self.opt, self.dev, self.log, self.copy, self.host, self.step, self.off = (opt, dev, log, None, None, 0, False)
        self.bytes = sum((t.numel() * t.element_size() for t in self.live))

    @torch.no_grad()
    def save(self, step: int) -> None:
        if self.copy is None and (not self.off) and (self.dev.type == 'cuda'):
            room = torch.cuda.get_device_properties(self.dev).total_memory - torch.cuda.max_memory_reserved(self.dev)
            if room < self.bytes + 4 * 2 ** 30:
                self.off = True
        if self.off:
            if step - self.step >= 1000 or self.host is None:
                self.save_host(step)
            return
        if self.copy is None:
            self.copy, self.host = ([t.clone() for t in self.live], None)
        else:
            torch._foreach_copy_(self.copy, self.live)
        self.step = step

    @torch.no_grad()
    def save_host(self, step: int) -> None:
        from quantkit.e2e_run import host_gb_available
        try:
            if self.host is not None:
                for h, t in zip(self.host, self.live):
                    h.copy_(t)
            elif host_gb_available() > self.bytes / 2 ** 30 + 16:
                self.host = [t.detach().to('cpu', copy=True) for t in self.live]
            else:
                return
            self.step = step
        except Exception as e:
            self.host = None

    def broken(self) -> str:
        bad = [n for n, q in self.names if not all((bool(torch.isfinite(t).all()) for t in (q.scale, q.m, q.v)))]
        return f"{len(bad)} of {len(self.names)} layers not finite{(': ' + ', '.join(bad[:6]) if bad else '')}{(' ...' if len(bad) > 6 else '')}"

    def finite(self) -> bool:
        ts = self.live + [t for q in self.q for t in (q.m, q.v, q.sm, q.sv)]
        return all((bool(torch.isfinite(t).all()) for t in ts if t.is_floating_point()))

    @torch.no_grad()
    def restore(self) -> bool:
        src = self.copy or self.host
        if src is None:
            return False
        for t, c in zip(self.live, src):
            t.copy_(c)
        for q in self.q:
            q.reset_moments()
            q.requant()
        self.opt.state.clear()
        return True

    def drop(self) -> bool:
        had = self.copy is not None
        if had and self.host is None:
            try:
                self.host = [t.to('cpu') for t in self.copy]
            except Exception:
                self.host = None
        self.copy, self.off = (None, True)
        return had
_STATIC_CACHED = os.environ.get('SN56_STATIC_CACHED', '0') == '1'
_PROF = {'on': os.environ.get('SN56_STEP_PROFILE', '0') == '1', 'acc': {}, 'n': 0, 't': 0.0, 'active': False}

def _pmark(tag):
    if not _PROF['active']:
        return
    torch.cuda.synchronize()
    now = time.time()
    _PROF['acc'][tag] = _PROF['acc'].get(tag, 0.0) + now - _PROF['t']
    _PROF['t'] = now

def _loss_ckpt(hs, Ws, n) -> bool:
    mode = os.environ.get('SN56_LOSS_CKPT', 'auto')
    if mode in ('0', '1'):
        return mode == '1'
    if not hs.is_cuda or not torch.is_grad_enabled():
        return True
    need = 2 * n * Ws.shape[0] * 4
    free, _ = torch.cuda.mem_get_info(hs.device)
    free += torch.cuda.memory_reserved(hs.device) - torch.cuda.memory_allocated(hs.device)
    return need + (4 << 30) > free
CHUNK_REC: dict = {}
BATCH_PLAN: list | None = None

def compile_one_position_chunk(log) -> None:
    args = CHUNK_REC.get('args')
    if args is None:
        return
    t0 = time.time()
    Ws, Wt, hs, ht, tgt, w, sc, cap, ce_nll, lab, want = args
    n = hs.shape[0]

    def cat(x):
        return None if x is None else torch.cat([x, x[:1]]).detach()
    old = os.environ.get('SN56_LOSS_CKPT')
    try:
        for ck in ('0', '1'):
            os.environ['SN56_LOSS_CKPT'] = ck
            Ws1 = Ws.detach().requires_grad_(Ws.requires_grad)
            h0 = hs.detach().requires_grad_(hs.requires_grad)
            ce, kl, _ = chunked_losses(Ws1, Wt, torch.cat([h0, h0[:1]]), cat(ht), cat(tgt), cat(w), chunk=n, logit_scale=sc, softcap=cap, ce_nll=ce_nll, lab=cat(lab), pos_out=[] if want else None, distill_bits=CHUNK_REC.get('distill_bits', 0))
            loss = ce + kl
            if loss.requires_grad:
                loss.backward()
    finally:
        if old is None:
            os.environ.pop('SN56_LOSS_CKPT', None)
        else:
            os.environ['SN56_LOSS_CKPT'] = old
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    log(f'one-position loss chunk graphs compiled ({time.time() - t0:.0f} s)')

def chunked_losses(Ws, Wt, hs, ht, tgt, w, chunk=1024, logit_scale=1.0, softcap=None, ce_nll=None, lab=None, pos_out=None, distill_bits=0):
    ce = kl = sw = 0.0
    ce_nll = float(os.environ.get('SN56_CE_TEACHER_NLL', '0')) if ce_nll is None else ce_nll
    cl = os.environ.get('SN56_COMPILE_LOSS', '1')
    want = pos_out is not None and Wt is not None
    loss_fn = _chunk_losses
    if os.environ.get('SN56_QAT_FP32_HEAD', '0') == '1' and hs.is_cuda and (ht is not None) and (Wt is not None) and (hs.dtype == ht.dtype == Ws.dtype == Wt.dtype == torch.bfloat16) and (not (want or ce_nll or _KL_REV or _KL_ENTW or _CE_ENT_MAX or _CE_ENT_BOOST)) and (_KD_T == 1.0) and (not _GOLD_DELTA) and (not _EAGER_LOSS[0]):
        try:
            from quantkit.head_loss_triton import chunk_losses
        except ImportError:
            pass
        else:
            loss_fn = chunk_losses
    if distill_bits and Wt is not None and ht is not None and lab is not None and not want:
        from quantkit import distill as head
        if loss_fn is not _chunk_losses:
            from quantkit import distill_triton as head
        loss_fn = head.w2 if distill_bits == 2 else head.w3
    fn = compiled(loss_fn) if cl == 'force' or (cl == '1' and hs.is_cuda and (not _EAGER_LOSS[0])) else loss_fn
    ck = _loss_ckpt(hs, Ws, tgt.numel())
    n = tgt.numel()
    starts = list(range(0, n, chunk))
    if len(starts) > 1 and n - starts[-1] == 1 and (os.environ.get('SN56_CHUNK_MERGE1', '1') == '1'):
        starts.pop()
    for j, k in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n
        args = (Ws, Wt, hs[k:e], None if ht is None else ht[k:e], tgt[k:e], w[k:e], logit_scale, softcap, ce_nll, None if lab is None else lab[k:e], want)
        if CHUNK_REC.get('on'):
            CHUNK_REC['args'], CHUNK_REC['fn'] = (args, fn)
            CHUNK_REC['distill_bits'] = distill_bits
        r = torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False) if ck else fn(*args)
        if want:
            pos_out.append(r[3])
        ce, kl, sw = (ce + r[0], kl + r[1], sw + r[2])
    return (ce, kl, sw)

@torch.no_grad()
def heldout_kl(student, examples, cache, teacher_head, prompt_kl: float, batch_tokens: int=4096) -> float:
    import random
    from quantkit.heads import transform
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
            _, kl, _ = _chunk_losses(Ws, teacher_head, hs[k:k + 512], ht[k:k + 512], tgt[k:k + 512], w[k:k + 512], sc, cap)
            tot += float(kl)
        tot_w += float(w.sum())
    return tot / max(tot_w, 1e-09)

class TeacherCache:

    def __init__(self, gb: float, gpu_gb: float | None=None, record: bool=False):
        self.room, self.d = (gb * 2 ** 30, {})
        self.log = [] if record else None
        self._bufs, self._turn = ([None, None], 0)
        self._pending, self._pend_ids = ([], set())
        self._pre, self._pool = (None, None)
        self.gpu_want = float(os.environ.get('SN56_TCACHE_GPU_GB', '0')) if gpu_gb is None else gpu_gb
        self.gpu_room = 0.0
        self.partial = False

    def _gather(self, parts, slot):
        n, d = (sum((p.shape[0] for p in parts)), parts[0].shape[1])
        buf, ev = self._bufs[slot] or (None, None)
        if ev is not None:
            ev.synchronize()
        if buf is None or buf.numel() < n * d or buf.dtype != parts[0].dtype:
            buf = torch.empty(int(n * d * 1.25) + 1, dtype=parts[0].dtype, pin_memory=True)
        view = buf[:n * d].view(n, d)
        torch.cat(parts, out=view)
        return (buf, view)

    def prefetch(self, idx, dev) -> None:
        if self._pre is not None or torch.device(dev).type != 'cuda' or (not idx):
            return
        if any((i in self._pend_ids for i in idx)) or not all((i in self.d for i in idx)):
            return
        parts = [self.d[i] for i in idx]
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='tc-prefetch')
        self._pre = (list(idx), parts, self._pool.submit(self._gather, parts, self._turn ^ 1))

    def _take_prefetch(self, idx, parts):
        pre, self._pre = (self._pre, None)
        if pre is None:
            return None
        p_idx, p_parts, fut = pre
        try:
            buf, view = fut.result()
        except Exception:
            return None
        if parts is None or p_idx != list(idx) or len(p_parts) != len(parts) or any((a is not b for a, b in zip(p_parts, parts))):
            return None
        return (buf, view)

    def prefill(self, i, t) -> bool:
        need = t.numel() * t.element_size()
        if need > self.room:
            return False
        self.room -= need
        self.d[i] = t
        self.partial = True
        return True

    def gpu_ready(self, dev, need: float) -> float:
        if self.gpu_want <= 0 or torch.device(dev).type != 'cuda':
            return 0.0
        total = torch.cuda.get_device_properties(dev).total_memory
        margin = float(os.environ.get('SN56_TCACHE_GPU_MARGIN_GB', '8')) * 2 ** 30
        room = min(self.gpu_want * 2 ** 30, total - torch.cuda.max_memory_reserved(dev) - margin)
        if need > room:
            return 0.0
        self.flush()
        for i, t in list(self.d.items()):
            if t.device.type != 'cuda':
                self.d[i] = t.to(dev)
                self.room += t.numel() * t.element_size()
                room -= t.numel() * t.element_size()
        self.gpu_room = max(0.0, room)
        return self.gpu_room

    def get(self, idx, dev):
        if self._pending:
            self._settle(block=any((i in self._pend_ids for i in idx)))
        if not all((i in self.d for i in idx)):
            if self._pre is not None:
                self._take_prefetch(idx, None)
            return None
        parts = [self.d[i] for i in idx]
        if any((p.device.type == 'cuda' for p in parts)):
            return torch.cat([p.to(dev, non_blocking=True) for p in parts])
        cuda = torch.device(dev).type == 'cuda'
        n, d = (sum((p.shape[0] for p in parts)), parts[0].shape[1])
        self._turn ^= 1
        if self._pre is not None:
            got = self._take_prefetch(idx, parts)
            if got is not None and cuda:
                buf, view = got
                out = view.to(dev, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(torch.device(dev)))
                self._bufs[self._turn] = (buf, ev)
                return out
        buf, ev = self._bufs[self._turn] or (None, None)
        if ev is not None:
            ev.synchronize()
        if buf is None or buf.numel() < n * d or buf.dtype != parts[0].dtype:
            buf = torch.empty(int(n * d * 1.25) + 1, dtype=parts[0].dtype, pin_memory=cuda)
        view = buf[:n * d].view(n, d)
        torch.cat(parts, out=view)
        if not cuda:
            self._bufs[self._turn] = (buf, None)
            return view.clone()
        out = view.to(dev, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(torch.device(dev)))
        self._bufs[self._turn] = (buf, ev)
        return out

    def put(self, idx, counts, ht) -> None:
        need = ht.numel() * ht.element_size()
        if ht.device.type == 'cuda' and self.gpu_room > 0:
            if need <= self.gpu_room:
                self.gpu_room -= need
                for i, t in zip(idx, ht.detach().split(counts)):
                    self.d[i] = t
                return
        if need > self.room:
            return
        self.room -= need
        if self.log is not None:
            self.log.append(list(idx))
        if ht.device.type != 'cuda':
            for i, t in zip(idx, ht.cpu().split(counts)):
                self.d[i] = t
            return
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
                    self.d[i] = t.clone()
                self._pend_ids.difference_update(idx)
            else:
                keep.append((idx, counts, buf, ev))
        self._pending = keep

    def flush(self) -> None:
        self._settle(block=True)

class _Prefetch:

    def __init__(self, examples, cache, prompts: bool, dev, want_ht: bool, nbuf: int=3):
        import concurrent.futures as cf
        self.ex, self.cache, self.prompts, self.dev, self.want_ht = (examples, cache, prompts, torch.device(dev), want_ht)
        self.cuda = self.dev.type == 'cuda'
        self.stream = torch.cuda.Stream(self.dev) if self.cuda else None
        self.pool = cf.ThreadPoolExecutor(1, thread_name_prefix='sn56-prefetch')
        self.fut, self.key = (None, None)
        self.bufs, self.k = ([None] * nbuf, 0)
        self.t_ids = [torch.tensor(a, dtype=torch.long) for a, _ in examples]
        self.t_lab = [torch.tensor(b, dtype=torch.long) for _, b in examples]
        self.js = []
        for a, b in examples:
            if prompts:
                self.js.append(torch.arange(max(len(a) - 1, 0), dtype=torch.long))
            else:
                lb = torch.tensor(b[1:], dtype=torch.long)
                self.js.append((lb != -100).nonzero().squeeze(1))

    def _prep(self, idx):
        n = frame_len((len(self.ex[i][0]) for i in idx))
        b = len(idx)
        pin = self.cuda
        ids = torch.zeros(b, n, dtype=torch.long, pin_memory=pin)
        lab = torch.full((b, n), -100, dtype=torch.long, pin_memory=pin)
        att = torch.zeros(b, n, dtype=torch.long, pin_memory=pin)
        fa_l, fb_l, counts = ([], [], [])
        for r, i in enumerate(idx):
            L = self.t_ids[i].numel()
            ids[r, :L] = self.t_ids[i]
            lab[r, :self.t_lab[i].numel()] = self.t_lab[i]
            att[r, :L] = 1
            j = self.js[i]
            fa_l.append(j + r * n)
            fb_l.append(j + r * (n - 1))
            counts.append(j.numel())
        fab = torch.empty(2, sum(counts), dtype=torch.long, pin_memory=pin)
        torch.cat(fa_l, out=fab[0])
        torch.cat(fb_l, out=fab[1])
        ht = None
        parts = [self.cache.d.get(i) for i in idx] if self.want_ht else []
        host_ht = self.want_ht and all((p is not None and p.device.type == 'cpu' for p in parts))
        if host_ht:
            tot, d = (sum((p.shape[0] for p in parts)), parts[0].shape[1])
            self.k = (self.k + 1) % len(self.bufs)
            buf, ev = self.bufs[self.k] or (None, None)
            if ev is not None:
                ev.synchronize()
            if buf is None or buf.numel() < tot * d or buf.dtype != parts[0].dtype:
                buf = torch.empty(int(tot * d * 1.25) + 1, dtype=parts[0].dtype, pin_memory=pin)
            view = buf[:tot * d].view(tot, d)
            torch.cat(parts, out=view)
            ht = view
        if not self.cuda:
            return (ids, lab, att, fab[0], fab[1], counts, ht.clone() if ht is not None else None, None)
        with torch.cuda.stream(self.stream):
            g = [t.to(self.dev, non_blocking=True) for t in (ids, lab, att, fab)]
            ht_d = ht.to(self.dev, non_blocking=True) if ht is not None else None
            ev = self.stream.record_event()
        if ht is not None:
            self.bufs[self.k] = (buf, ev)
        return (g[0], g[1], g[2], g[3][0], g[3][1], counts, ht_d, (ev, (ids, lab, att, fab)))

    def submit(self, idx):
        self.key = tuple(idx)
        self.fut = self.pool.submit(self._prep, list(idx))

    def take(self, idx):
        if GUARD[0] and self.fut is not None:
            try:
                self.fut.result()
            except Exception as e:
                self.fut = self.key = None
        if self.fut is not None and self.key == tuple(idx):
            r = self.fut.result()
        else:
            if self.fut is not None:
                self.fut.result()
            r = self._prep(list(idx))
        self.fut, self.key = (None, None)
        if self.cuda:
            ev = r[7][0]
            cur = torch.cuda.current_stream(self.dev)
            cur.wait_event(ev)
            for t in r[:5] + ((r[6],) if r[6] is not None else ()):
                t.record_stream(cur)
        return r[:7]

    def close(self):
        if self.fut is not None:
            try:
                self.fut.result()
            except Exception:
                if not GUARD[0]:
                    raise
        self.pool.shutdown(wait=True)

class LatentEMA:

    def __init__(self, params, halves, every: int=4, start: float=0.0):
        self.p = list(params)
        self.halves, self.every, self.start = (list(halves), max(1, every), start)
        self.avg = None
        self.n = 0
        self.swapped = None

    @torch.no_grad()
    def update(self, step: int, frac: float) -> None:
        if frac < self.start or step % self.every:
            return
        if self.avg is None:
            self.avg = [[p.detach().clone() for p in self.p] for _ in self.halves]
            return
        self.n += 1
        for h, a in zip(self.halves, self.avg):
            torch._foreach_lerp_(a, [p.detach() for p in self.p], 1.0 - 0.5 ** (self.every / h))

    @torch.no_grad()
    def swap(self, i: int) -> None:
        if self.avg is None:
            return
        a = self.avg[i]
        for k, p in enumerate(self.p):
            p.data, a[k] = (a[k], p.data)
        self.swapped = None if self.swapped == i else i

    def names(self):
        return [f'ema{h:g}' for h in self.halves]

class InplaceEMA:

    def __init__(self, layers, halves, every: int=4, start: float=0.0):
        self.q = list(layers)
        self.halves, self.every, self.start = (list(halves), max(1, every), start)
        self.avg = None
        self.n = 0
        self.swapped = None
        self.live = None

    @torch.no_grad()
    def update(self, step: int, frac: float) -> None:
        if frac < self.start or step % self.every:
            return
        if self.avg is None:
            self.avg = [([q.X.float() for q in self.q], [q.scale.clone() for q in self.q]) for _ in self.halves]
            return
        self.n += 1
        ws = [1.0 - 0.5 ** (self.every / h) for h in self.halves]
        for k, q in enumerate(self.q):
            x = q.X.float()
            for (ax, _), w in zip(self.avg, ws):
                ax[k].lerp_(x, w)
            del x
        for (_, as_), w in zip(self.avg, ws):
            torch._foreach_lerp_(as_, [q.scale for q in self.q], w)

    @torch.no_grad()
    def swap(self, i: int) -> None:
        if self.avg is None:
            return
        if self.swapped is None:
            self.live = [(q.X.clone(), q.scale.clone()) for q in self.q]
            ax, as_ = self.avg[i]
            for q, x, s in zip(self.q, ax, as_):
                q.X.copy_(x.round().clamp(-32767, 32767))
                q.scale.copy_(s.clamp(min=1e-07))
                q.requant()
            self.swapped = i
        else:
            for q, (x, s) in zip(self.q, self.live):
                q.X.copy_(x)
                q.scale.copy_(s)
                q.requant()
            self.live, self.swapped = (None, None)

    def names(self):
        return [f'ema{h:g}' for h in self.halves]

def train(*args, **kwargs):
    with sdpa_ctx('SN56_QAT_SDPA'):
        if _QN['p0'] > 0:
            (kwargs.get('log') or print)(f"qat SN56_QNOISE: p0={_QN['p0']} on the QLinear groups, linear to 0 at frac {_QN['off']}")
        try:
            return _train(*args, **kwargs)
        finally:
            _QN['p'] = 0.0

def _train(student, teacher, qlinears, examples, cfg: QATConfig, evaluate=None, log=print, after_step=None, tables=(), cache=None, clock=None, teacher_head=None, pair=None, watch=None, hooks=None, packed=0):
    import random
    if _NEFT > 0 and (not getattr(student, '_neft_hooked', False)):
        student.get_input_embeddings().register_forward_hook(_neft_hook)
        student._neft_hooked = True
        log(f'qat NEFT: student embedding noise alpha {_NEFT} (uniform, / sqrt(frame x hidden)), training forwards only')
    pr_, rank = pair if pair is not None else (None, 0)
    dev = next(student.parameters()).device
    rng = random.Random(cfg.seed)
    lr_replay = os.environ.get('SN56_QAT_LR_REPLAY', '')
    replay_progress = None
    if lr_replay:
        import json
        from pathlib import Path
        traces = json.loads(Path(__file__).with_name('w3diag_lr.json').read_text())
        replay_progress = traces[lr_replay]
        if cfg.max_steps < 1 or len(replay_progress) < cfg.max_steps:
            raise ValueError('LR replay requires a matching explicit step limit')
        log(f'qat LR replay: {lr_replay}, {cfg.max_steps} steps; shared step-indexed progress')
    merged = packed == 2
    accum = 1 if merged else cfg.accum
    oom_lv = oom_n = 0
    _lens = [len(e[0]) for e in examples]

    def oom_chunks(lv):
        return 2 ** (lv - 1) if merged else 2 ** lv

    def oom_desc(lv):
        parts = oom_chunks(lv)
        return ('micro-batches unmerged' if merged else 'micro-batches') + (f', each in {parts} parts' if parts > 1 else '')
    if packed:
        from quantkit import packed_sdpa
    inplace = clock is not None
    qset = {id(p) for q in qlinears.values() for p in (q.weight, q.scale) if p is not None} | {id(p) for t in tables for p in (t.latent, t.step)}
    latents = [q.weight for q in qlinears.values() if q.trains_latent and (not inplace)] + [t.latent for t in tables]
    scales = [q.scale for q in qlinears.values() if not inplace] + [t.step for t in tables]
    frozen_rest = cfg.lr_rest == 0.0 and os.environ.get('SN56_SKIP_FROZEN_REST', '1') == '1'
    skip_unused_rest_grads = inplace and frozen_rest and (not tables) and (pr_ is None) and (os.environ.get('SN56_SKIP_UNUSED_REST_GRADS', '0') == '1') and qlinears and all((q.bits in (2, 3) for q in qlinears.values()))
    if skip_unused_rest_grads:
        log('qat: skipping gradients for non-updated parameters (single-GPU in-place W2/W3 path)')
    rest = []
    for n, p in student.named_parameters():
        if id(p) in qset:
            continue
        vocab_param = 'embed_tokens' in n or n.startswith('lm_head')
        train_param = (cfg.train_bias or not n.endswith('bias')) and (cfg.train_vocab or not vocab_param)
        p.requires_grad_(train_param and (not skip_unused_rest_grads))
        if p.requires_grad:
            rest.append(p)
    frz_ = float(os.environ.get('SN56_FREEZE_FIRST', '0') or 0)
    if 0 < frz_ < 1 and inplace and skip_unused_rest_grads:
        import re as _re
        lay_ = {n: int(m_.group(1)) for n in qlinears if (m_ := _re.search('layers\\.(\\d+)\\.', n))}
        nl_ = max(lay_.values()) + 1 if lay_ else 0
        k_ = int(round(frz_ * nl_))
        nf_ = 0
        for n, q in qlinears.items():
            if lay_.get(n, nl_) < k_:
                q.weight.requires_grad_(False)
                nf_ += 1
        log(f'qat SN56_FREEZE_FIRST={frz_:g}: layers 0-{k_ - 1} of {nl_} frozen ({nf_} quantised weights; no backward below layer {k_})')
    masters = [p.detach().float().clone().requires_grad_(True) for p in rest]
    do_compile = dev.type == 'cuda' if cfg.compile is None else cfg.compile
    trained_q = [q for q in qlinears.values() if q.trains_latent and (not inplace)]
    fused = FusedLatentAdam(trained_q, cfg.betas, do_compile) if cfg.fused and trained_q else None
    lat_q = [q for q in qlinears.values() if getattr(q, 'lat_on', False)]
    lat_opt = None
    if lat_q:
        from quantkit import sep_latent
        lat_opt = sep_latent.LatentOpt(lat_q, pr_ is not None, log=log)
    for q in qlinears.values():
        if isinstance(q, QLinear):
            q.fq_compiled = do_compile
    if _DROP > 0:
        import torch.nn.functional as _F

        def _dr(o):
            if _DROP_ROWS.get('tok') is not None:
                mk = _DROP_ROWS['tok'][:o.shape[0] * o.shape[1]].view(o.shape[0], o.shape[1], *[1] * (o.dim() - 2))
                return torch.where(mk, _F.dropout(o, _DROP, True), o)
            if _DROP_ROWS['m'] is None:
                return _F.dropout(o, _DROP, True)
            mk = _DROP_ROWS['m'][:o.shape[0]].view(-1, *[1] * (o.dim() - 1))
            return torch.where(mk, _F.dropout(o, _DROP, True), o)

        def _drop_t(m, a, o):
            return _dr(o) if m.training else None

        def _drop_tuple(m, a, o):
            if not m.training:
                return None
            if isinstance(o, tuple):
                return (_dr(o[0]),) + tuple(o[1:])
            return _dr(o)
        if _DROP_TOK > 0:
            _DROP_ROWS['tok'] = torch.zeros(1 << 20, dtype=torch.bool, device=dev)
            _DROP_ROWS['tokc'], _DROP_ROWS['tokn'] = ({}, [0, 0])
            log(f'qat SN56_DROP_TOK_NLL: dropout only at distilled positions whose label the teacher gives >= {_DROP_TOK:g} nats')
        elif _DROP_MC:
            _DROP_ROWS['row'] = torch.tensor([sum((1 for x in lb_[1:] if x != -100)) <= _CE_SHORT_TOK for _, lb_ in examples])
            _DROP_ROWS['m'] = torch.zeros(8192, dtype=torch.bool, device=dev)
            log(f"qat SN56_DROP_MC: dropout on {int(_DROP_ROWS['row'].sum())} of {len(examples)} rows (<= {_CE_SHORT_TOK} label tokens) only")
        elif _DROP_FROM > 1:
            _DROP_ROWS['m'] = torch.zeros(8192, dtype=torch.bool, device=dev)
            log(f'qat SN56_DROP_FROM_EPOCH: dropout off until epoch {_DROP_FROM}')
        nh = 0
        for layer in student.model.layers:
            if hasattr(layer, 'mlp') and _DROP_WHERE in ('both', 'mlp'):
                layer.mlp.register_forward_hook(_drop_t)
                nh += 1
            if hasattr(layer, 'self_attn') and _DROP_WHERE in ('both', 'attn'):
                layer.self_attn.register_forward_hook(_drop_tuple)
                nh += 1
        log(f'qat SN56_DROP: residual dropout p={_DROP} on {nh} branch outputs (training forwards only)')
    if cfg.compile_layers and do_compile:
        for m in (student, teacher):
            if m is not None:
                compile_layers(m)
    table_latents = [t.latent for t in tables]
    dummy = [torch.zeros(1, device=dev, requires_grad=True)]
    groups = [{'params': table_latents or dummy if fused or inplace else latents, 'lr': cfg.lr}, {'params': scales or [torch.zeros(1, device=dev, requires_grad=True)], 'lr': cfg.lr * cfg.lr_scale_mult}]
    if not frozen_rest:
        groups.append({'params': masters, 'lr': cfg.lr_rest})
    opt = torch.optim.AdamW(groups, betas=cfg.betas, weight_decay=0.0, fused=dev.type == 'cuda')
    base = [g['lr'] for g in opt.param_groups]
    log('qat optimiser groups: ' + ', '.join((f"{len(g['params'])} tensors {sum((p.numel() for p in g['params'])) / 1000000.0:.1f} M {sorted({str(p.dtype)[6:] for p in g['params']})} lr {g['lr']:.2g}" for g in opt.param_groups)))
    halves = [float(x) for x in os.environ.get('SN56_EMA_HALF', '').split(',') if x.strip() and float(x) > 0]
    cfg.ema = LatentEMA([q.weight for q in trained_q] + [q.scale for q in trained_q], halves, int(os.environ.get('SN56_EMA_EVERY', '4')), float(os.environ.get('SN56_EMA_FROM', '0'))) if halves and trained_q else None
    if cfg.ema is None and halves and inplace:
        cfg.ema = InplaceEMA([q for q in qlinears.values() if hasattr(q, 'X')], halves, int(os.environ.get('SN56_EMA_EVERY', '4')), float(os.environ.get('SN56_EMA_FROM', '0')))
    if cfg.ema is not None:
        log(f'qat latent EMA: half-lives {halves} steps, every {cfg.ema.every} steps from {cfg.ema.start:.0%} of the schedule')
    n_long = sum((len(e[0]) > cfg.batch_tokens for e in examples))
    if n_long and n_long < len(examples):
        log(f'qat: {n_long} of {len(examples)} examples are longer than the {cfg.batch_tokens}-token micro-batch: left out')
    log(f'qat data: {len(examples)} examples, {sum((len(e[0]) for e in examples if len(e[0]) <= cfg.batch_tokens))} tokens per epoch')
    t0, step, run, seen, todo = (time.time(), 0, [], 0, list(cfg.eval_at))
    snap = None
    if _LR_RESTART or _SNAP_AT:
        log(f'qat one-run soup: lr restart at {_LR_RESTART:.0%} to {_LR_RESTART_PEAK:g} x peak, snapshot at {_SNAP_AT:.0%}, weight {_SNAP_W:g}')
    computed = 0
    w_last, w_hist, w_best, w_up, w_stop = (time.time(), [], float('inf'), 0, False)
    neg_gen = torch.Generator(device=dev).manual_seed(cfg.seed + 104729) if pr_ is not None else None
    cfg.watch_history = w_hist
    if dev.type == 'cuda' and os.environ.get('SN56_TCACHE_PEAK_RESET', '1') == '1':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        log(f'qat start: GPU memory {torch.cuda.memory_allocated(dev) / 2 ** 30:.1f} GB allocated, {torch.cuda.memory_reserved(dev) / 2 ** 30:.1f} GB reserved (models + what earlier stages left)')
    epoch, cache = ([], TeacherCache(cfg.cache_teacher_gb) if cache is None else cache)
    tc_prefetch = os.environ.get('SN56_TC_PREFETCH', '1') == '1' and hasattr(cache, 'prefetch')
    hard = hard_seen = None
    if _HARD_W > 0 or _HL_AT > 0:
        hard, hard_seen = (torch.zeros(len(examples)), torch.zeros(len(examples), dtype=torch.bool))
    if _HARD_W > 0:
        log(f'qat hard rows: weight = (row distillation loss / mean)^{_HARD_W:g}, clipped to [1/{_HARD_CLIP:g}, {_HARD_CLIP:g}]')
    pool, ho, ho_t, ho_q, ho_last, ho_ex = (None, None, None, None, -1, examples)
    if _MON_FILE and teacher is not None and (pr_ is None):
        import json as _j
        with open(_MON_FILE) as f_:
            ho_ex = [(d_['input_ids'], d_['labels']) for d_ in (_j.loads(x_) for x_ in f_ if x_.strip())]
        ho = [i for i in range(len(ho_ex)) if any((x != -100 for x in ho_ex[i][1][1:]))]
        log(f'qat monitor: {len(ho)} rows of {_MON_FILE} scored every {_HO_EVERY} steps, not trained on (gap = student CE - teacher CE on labels; lab analysis only); training data unchanged')
    elif _HO_ROWS > 0 and teacher is not None and (pr_ is None):
        import random as _r
        fit = [i for i in range(len(examples)) if len(examples[i][0]) <= cfg.batch_tokens and any((x != -100 for x in examples[i][1][1:]))]
        ho = sorted(_r.Random(cfg.seed + 7).sample(fit, min(_HO_ROWS, len(fit) // 10)))
        hs_ = set(ho)
        pool = [i for i in range(len(examples)) if i not in hs_]
        log(f'qat holdout: {len(ho)} rows never trained on, scored every {_HO_EVERY} steps (gap = student CE - teacher CE on labels)')
    hl_easy, hl_rng, n_ep = (None, random.Random(cfg.seed + 11), 0)
    if _HL_AT > 0:
        log(f'qat hard-late: after {_HL_AT:g} epochs the {_HL_EASY:.0%} of rows with the lowest distillation loss count as learned; later epochs draw the others plus {_HL_KEEP:.0%} of them')

    def draw():
        nonlocal hl_easy, n_ep
        n_ep += 1
        cfg.epochs_drawn = n_ep
        if BATCH_PLAN is not None:
            return [list(b) for b in reversed(BATCH_PLAN)]
        base_pool = pool if pool is not None else list(range(len(examples)))
        if _GEN_FRONT > 0 and NOSWITCH_FROM is not None and (n_ep > _GEN_FRONT):
            if n_ep == int(_GEN_FRONT) + 1 or n_ep - 1 < _GEN_FRONT:
                log(f'qat gen front: epoch {n_ep} (step {step}) on the {NOSWITCH_FROM} own rows only; the {len(examples) - NOSWITCH_FROM} extra rows were in epochs 1-{_GEN_FRONT:g}')
            base_pool = [i for i in base_pool if i < NOSWITCH_FROM]
            if _HL_AT <= 0:
                return batches(examples, cfg.batch_tokens, rng, pool=base_pool)
        if _HL_AT > 0 and hl_easy is None and (n_ep > _HL_AT) and (hard is not None) and bool(hard_seen.any()):
            cand = [i for i in base_pool if bool(hard_seen[i])]
            vals = hard[cand]
            k = max(1, int(len(cand) * _HL_EASY))
            thr = float(vals.kthvalue(k).values)
            hl_easy = [i for i in cand if float(hard[i]) <= thr]
            e_set = set(hl_easy)
            rest = [float(hard[i]) for i in cand if i not in e_set]
            log(f'qat hard-late: switch at epoch {n_ep} (step {step}): {len(hl_easy)} of {len(cand)} rows learned (row loss <= {thr:.4f}, mean {float(vals[vals <= thr].mean()):.4f}); the other {len(rest)} mean {sum(rest) / max(len(rest), 1):.4f}')
        if hl_easy is not None:
            e_set = set(hl_easy)
            keep = [i for i in base_pool if i not in e_set] + [i for i in hl_easy if hl_rng.random() < _HL_KEEP]
            return batches(examples, cfg.batch_tokens, rng, pool=keep)
        return batches(examples, cfg.batch_tokens, rng, pool=pool)
    if merged:
        draw = packed_sdpa.pack_epochs(draw)

    def holdout_eval(tag):
        nonlocal ho_t, ho_q
        student.eval()
        s, t_, k_ = holdout_rows(student, teacher, ho_ex, ho, dev, head_scale, head_cap)
        student.train()
        if ho_q is None:
            ho_t = t_
            o = sorted(range(len(ho)), key=lambda j: float(t_[j]))
            ho_q = [o[q * len(o) // 5:(q + 1) * len(o) // 5] for q in range(5)]
        g = s - ho_t
        gq = ','.join((f'{float(g[q].mean()):.4f}' for q in ho_q))
        kq = ','.join((f'{float(k_[q].mean()):.4f}' for q in ho_q))
        log(f'qat holdout {tag}: gap {float(g.mean()):.4f} kl {float(k_.mean()):.4f} | gap_q {gq} | kl_q {kq}')
    vocab = student.lm_head.weight.shape[0]
    seen_ids = torch.zeros(vocab, dtype=torch.bool)
    for ids_, _ in examples:
        seen_ids[torch.tensor(ids_)] = True
    used, unseen = (seen_ids.nonzero().squeeze(1).to(dev), (~seen_ids).nonzero().squeeze(1).to(dev))
    pos_of = torch.full((vocab,), -1, dtype=torch.long, device=dev)
    pos_of[used] = torch.arange(used.numel(), device=dev)
    n_neg = min(cfg.negatives, unseen.numel())
    if unseen.numel() and (used.numel() + n_neg) % 64:
        n_neg = min(unseen.numel(), n_neg + -(used.numel() + n_neg) % 64)
    log(f'qat vocabulary: {used.numel()} of {vocab} ids used; softmax over them plus {n_neg} random others')
    from quantkit.heads import transform
    head_scale, head_cap = transform(student.config)
    ts_seen = ts_gen = None
    ce_short_tail_step = int(os.environ.get('SN56_CE_SHORT_TAIL_STEP', '0'))
    ce_short_tail = float(os.environ.get('SN56_CE_SHORT_TAIL', '0'))
    if ce_short_tail_step or ce_short_tail:
        if not (0 < ce_short_tail_step < cfg.max_steps and 0 < ce_short_tail < 1 and (0 < _CE_SHORT < 1)):
            raise ValueError('Short-answer CE tail requires valid base and tail CE weights and a step inside the run')
    ce_short = None
    if 0 < _CE_FADE < 1:
        log(f'qat SN56_CE_FADE: label-CE weights (ce {cfg.ce_weight:g}, short-row {_CE_SHORT:g}) x 1 until {_CE_FADE:.0%}, then linear to 0 at the end')
    if _CE_SHORT > 0:
        if not (_CE_LABELS_ONLY and cfg.prompt_kl > 0 and (0 < cfg.ce_weight < 1) and (_CE_SHORT < 1)):
            log('qat SN56_CE_SHORT: off (needs SN56_CE_LABELS_ONLY=1, the prompt KL and 0 < ce weights < 1)')
        else:
            ce_short = torch.tensor([sum((1 for x in lb_[1:] if x != -100)) <= _CE_SHORT_TOK for _, lb_ in examples])
            log(f'qat SN56_CE_SHORT: {int(ce_short.sum())} of {len(examples)} rows have <= {_CE_SHORT_TOK} label tokens: label CE weight {_CE_SHORT} there, {cfg.ce_weight} elsewhere')
    pc_seen = pc_gen = pc_free = None
    pc_n = [0, 0, 0]
    if _PCOR > 0:
        if teacher is None:
            log('qat SN56_PCOR: off (no teacher model to run on the changed text)')
        else:
            pc_seen = torch.zeros(len(examples), dtype=torch.bool)
            pc_free = None if _PCOR_MC else torch.tensor([sum((1 for x in lb_[1:] if x != -100)) > _CE_SHORT_TOK for _, lb_ in examples])
            pc_gen = torch.Generator(device=dev)
            pc_gen.manual_seed(cfg.seed + 31)
            log(f"qat SN56_PCOR: from a row's second visit on, {_PCOR_B:.0%} of micro-batches get {_PCOR:.0%} of their prompt tokens replaced by other prompt tokens of the batch; fresh teacher pass, labels unchanged, label CE {('kept' if _PCOR_CE else 'off')} on changed rows; {('all rows' if pc_free is None else f'free-text rows only ({int(pc_free.sum())} of {len(examples)})')}")
    ts_n = [0, 0, 0, 0]
    if _TSAMP > 0:
        if teacher is None:
            log('qat teacher-sampled tokens: off (no teacher model to run on the changed text)')
        else:
            ts_seen = torch.zeros(len(examples), dtype=torch.bool)
            ts_lab = [sum((1 for x in lb_[1:] if x != -100)) for _, lb_ in examples]
            ts_gen = torch.Generator(device=dev)
            ts_gen.manual_seed(cfg.seed + 23)
            log(f"qat teacher-sampled tokens: from a row's second visit on, {_TSAMP:.0%} of its answer tokens are replaced by a token sampled from the teacher at that place; teacher and student run on the changed text")
    student.train()
    _no_packed_check()
    from quantkit.mfu import Meter, attn_width, matmul_weights, trained_tokens
    meter = Meter('qat', dev)
    from quantkit.prof import StepProfiler
    prof = StepProfiler('qat', (20, 26), log)
    if rank != 0 and (not (type(pr_).__name__ == 'DistPair' and os.environ.get('SN56_PROFILE_RANK1') == '1')):
        prof.on = False
    n_dec, n_layers = (matmul_weights(student.model.layers, student.config), len(student.model.layers))
    a_w = attn_width(student.config)
    ckpt = sum((bool(getattr(l, 'gradient_checkpointing', False)) for l in student.model.layers)) / max(n_layers, 1)
    th0 = teacher.lm_head.weight if teacher is not None else teacher_head
    pf = None
    if os.environ.get('SN56_PREFETCH', '1') == '1' and pr_ is None:
        pf = _Prefetch(examples, cache, cfg.prompt_kl > 0, dev, want_ht=cfg.ce_weight < 1.0 and th0 is not None)
        log('qat prefetch on: the next micro-batch is built on a helper thread')
    ov_layers = None
    if fused is not None and dev.type == 'cuda' and (os.environ.get('SN56_QAT_OVERLAP', '0') == '1') and (not tables) and (pr_ is None) and (not inplace) and (cfg.ema is None) and (not _SNAP_AT) and (not _LR_RESTART) and (ho is None) and (evaluate is None) and (not todo) and all((q.fq_compiled and (not q.dead) for q in fused.q)):
        layer_of = {}
        for nm, q in qlinears.items():
            parts = nm.split('.')
            if 'layers' in parts and parts[parts.index('layers') + 1].isdigit():
                layer_of[id(q)] = int(parts[parts.index('layers') + 1])
        if all((id(q) in layer_of for q in fused.q)):
            ov_layers = list(student.model.layers)
            ov_ev = [None] * len(ov_layers)
            ov_inner = [l._compiled_call_impl for l in ov_layers]

            def _waiting(li, inner, layer):

                def call(*a, **k):
                    e = ov_ev[li]
                    if e is not None:
                        torch.cuda.current_stream().wait_event(e)
                        ov_ev[li] = None
                    return (inner if inner is not None else layer._call_impl)(*a, **k)
                return call
            for li, l in enumerate(ov_layers):
                l._compiled_call_impl = _waiting(li, ov_inner[li], l)

            def _on_layer(q, ev):
                ov_ev[layer_of[id(q)]] = ev
            _OV['side'] = torch.cuda.Stream(device=dev)
            log("qat overlap on: latent updates on a side stream under the next step's forward")
    if pf is not None:
        tc_prefetch = False
    hk = hooks if hooks is not None else {}
    hk_save = hk.get('save') is not None
    if hk_save or hk.get('resume') is not None:
        if inplace or fused is not None or tables:
            raise NotImplementedError('train hooks (stage snapshots) cover the step-multiplier training only')

        def snapshot(frac_used):
            from quantkit import ab_ckpt
            st = ab_ckpt.train_state(step=step, seen=seen, computed=computed, elapsed=time.time() - t0, frac=frac_used, rng=rng, epoch=epoch, opt=opt, masters=masters, rest=rest, scales=scales, dev=dev, neg_gen=neg_gen, cache=cache, seconds=cfg.seconds, max_steps=cfg.max_steps)
            if lat_opt is not None:
                st['lat'] = ab_ckpt.latent_state(lat_q, lat_opt)
            return st
    if hk.get('resume') is not None:
        from quantkit import ab_ckpt
        rs = hk['resume']
        n_rep, t_rep = ab_ckpt.replay_cache(rs, cache, examples, teacher, cfg.prompt_kl > 0, dev, collate, positions, _hidden)
        step, seen, computed, epoch = ab_ckpt.restore_train(rs, rng=rng, opt=opt, masters=masters, rest=rest, scales=scales, dev=dev, neg_gen=neg_gen, pair=pr_, rank=rank)
        if (rs.get('lat') is not None) != (lat_opt is not None):
            raise RuntimeError('ab resume: the snapshot and this run differ in SEP_R3_LATENT (latent codes)')
        if lat_opt is not None:
            ab_ckpt.restore_latent(rs['lat'], lat_q, lat_opt)
        if hk.get('on_resume') is not None:
            hk['on_resume']()
        hk['resume'] = hk['on_resume'] = None
        t0 = time.time() - float(rs['elapsed'])
        log(f"qat resumed at step {step} ({rs['elapsed']:.0f} s into this training); teacher cache rebuilt from {n_rep} batches in {t_rep:.0f} s")
    from quantkit import codestat
    cst = codestat.tracker(qlinears, inplace, log) if rank == 0 else None

    def pos_weights(idx, scored, pos, fb):
        w = scored / scored.sum(1, keepdim=True).clamp_min(1)
        if cfg.prompt_kl > 0:
            pr = pos & ~scored
            w = w + cfg.prompt_kl * pr / pr.sum(1, keepdim=True).clamp_min(1)
        if _SHORTQ_W != 1.0:
            plen = (pos & ~scored).sum(1, keepdim=True)
            w = w * torch.where(plen < _SHORTQ_TOK, _SHORTQ_W, 1.0)
        if hard is not None and _HARD_W > 0:
            ii_ = torch.tensor(idx)
            seen_ = hard_seen[ii_]
            if bool(seen_.any()):
                ref_ = hard[hard_seen].mean().clamp_min(1e-06)
                rw = (hard[ii_] / ref_).clamp_min(1e-06).pow(_HARD_W).clamp(1 / _HARD_CLIP, _HARD_CLIP)
                rw = torch.where(seen_, rw, torch.ones_like(rw))
                w = w * rw.to(device=w.device, dtype=w.dtype).unsqueeze(1)
        lab_pos = scored.reshape(-1).index_select(0, fb) if cfg.prompt_kl > 0 else None
        if NOSWITCH_FROM is not None and (not _EXTRA_CE) and any((i >= NOSWITCH_FROM for i in idx)):
            own_ = torch.tensor([i < NOSWITCH_FROM for i in idx], device=scored.device)
            lab_pos = (scored & own_[:, None]).reshape(-1).index_select(0, fb)
            if _EXTRA_W != 1.0:
                w = w * torch.where(own_, 1.0, _EXTRA_W).to(dtype=w.dtype)[:, None]
        w = w.reshape(-1).index_select(0, fb)
        return (w, lab_pos)

    def oom_units(lv):
        nonlocal epoch
        out, got = ([], [])
        for _ in range(1 if merged else cfg.accum):
            if not epoch:
                epoch = draw()
            item = epoch.pop()
            got.append(item)
            groups = [list(item[:item.split]), list(item[item.split:])] if merged else [list(item)]
            for g in groups:
                ids_g, lab_g, att_g = collate(examples, g, dev)
                fa_g, fb_g, _ = positions(examples, g, cfg.prompt_kl > 0, dev)
                sc_g = lab_g[:, 1:] != -100
                pos_g = att_g[:, 1:].bool() if cfg.prompt_kl > 0 else sc_g
                norm_g = pos_weights(g, sc_g, pos_g, fb_g)[0].sum()
                for part in split_rows(g, oom_chunks(lv), _lens):
                    out.append((part, norm_g, 2 if merged else cfg.accum))
        return (out, got)
    oom_ok = _OOM_RETRY and (dev.type == 'cuda' or bool(_OOM_INJECT)) and (pr_ is None) and (not tables) and (ov_layers is None) and (not hk_save) and (not (_TSAMP or _PCOR or _HARD_W or _HL_AT))
    step_ok = GUARD[0] and pr_ is None and (not tables) and (ov_layers is None) and (not hk_save)
    fail_n = n_back = 0
    good = cfg.good = LastGood(qlinears, latents + scales + masters + rest, opt, dev, log) if step_ok else None
    if good is not None:
        good.save_host(0)
    cfg.ema_selected = False
    gain = None
    if cfg.distill_bits == 3 and inplace and cfg.log_every == 50 and not os.environ.get('SN56_LR'):
        from quantkit.unified import LatentGain
        gain = LatentGain(log)
    own_window = [] if gain and NOSWITCH_FROM and not _EXTRA_CE else None
    while True:
        frac = 1.0 if w_stop else max((time.time() - t0 - cfg.paused_s) / cfg.seconds, step / cfg.max_steps)
        cfg.frac = frac
        snap_now = False
        if pr_ is not None:
            own = frac
            if hk_save and rank == 0 and hk.get('want'):
                own, hk['want'] = (math.copysign(frac, -1.0), False)
            frac = pr_.value(('frac', step), rank, own)
            if frac is None:
                break
            if math.copysign(1.0, frac) < 0:
                snap_now, frac = (hk_save, -frac)
        elif hk_save and hk.get('want'):
            snap_now, hk['want'] = (True, False)
        if frac >= 1.0:
            break
        if snap_now:
            hk['save'](snapshot(frac))
        if ho is not None and step % _HO_EVERY == 0 and (step != ho_last):
            ho_last = step
            holdout_eval(f'step {step} {frac:.1%}')
        if watch is not None and cfg.watch_every > 0 and (time.time() - w_last >= cfg.watch_every):
            student.eval()
            from quantkit import timeline
            prev_tag = timeline.set_phase('held-out kl')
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
                k = run[-cfg.log_every:]
                tr = float(torch.stack(k).mean(0)[1]) if k else float('nan')
                w_hist.append((round(frac, 3), step, v))
                w_best = min(w_best, v)
                rising = cfg.watch_stop > 0 and v > w_best * (1 + cfg.watch_stop)
                w_up = w_up + 1 if rising else 0
                log(f'qat {frac:5.1%} step {step}: held-out kl {v:.4f} (train kl {tr:.4f}, best held-out {w_best:.4f})')
                if w_up >= 2:
                    log('held-out kl rising at two checks in a row: stopping')
                    w_stop = True
                    continue
        if todo and frac >= todo[0]:
            todo.pop(0)
            if evaluate is not None:
                student.eval()
                r = evaluate()
                student.train()
                cfg.history.append((round(frac, 3), step, r))
                log(f'qat {frac:5.1%} step {step}: calibration r {r:.4f}')
        if 0 < _SNAP_AT < 1 and snap is None and (frac >= _SNAP_AT) and trained_q:
            with torch.no_grad():
                snap = [p.detach().clone() for q in trained_q for p in (q.weight, q.scale)]
            log(f'qat snapshot at {frac:.1%} (step {step}) for the one-run soup')
        lr_progress = replay_progress[step] if replay_progress is not None else frac
        short_ce_weight = ce_short_tail if ce_short_tail_step and step >= ce_short_tail_step else _CE_SHORT
        if ce_short is not None and ce_short_tail_step and (step == ce_short_tail_step):
            log(f'qat: short-answer CE weight {short_ce_weight:g} after {step} steps')
        if lr_progress < cfg.warmup:
            mult = min(1.0, lr_progress / cfg.warmup)
        elif 0 < _LR_RESTART < 1 and cfg.schedule == 'cosine':
            if lr_progress < _LR_RESTART:
                mult = cfg.floor + (1 - cfg.floor) * 0.5 * (1 + math.cos(math.pi * (lr_progress - cfg.warmup) / max(_LR_RESTART - cfg.warmup, 1e-06)))
            else:
                mult = cfg.floor + (_LR_RESTART_PEAK - cfg.floor) * 0.5 * (1 + math.cos(math.pi * (lr_progress - _LR_RESTART) / (1 - _LR_RESTART)))
        elif cfg.schedule == 'const':
            mult = 1.0
        elif cfg.schedule == 'wsd':
            d0 = 1.0 - cfg.wsd_decay
            mult = 1.0 if lr_progress < d0 else cfg.floor + (1 - cfg.floor) * 0.5 * (1 + math.cos(math.pi * (lr_progress - d0) / max(cfg.wsd_decay, 1e-06)))
        elif cfg.schedule == 'linear':
            mult = cfg.floor + (1 - cfg.floor) * (1 - (lr_progress - cfg.warmup) / (1 - cfg.warmup))
        else:
            mult = cfg.floor + (1 - cfg.floor) * 0.5 * (1 + math.cos(math.pi * (lr_progress - cfg.warmup) / (1 - cfg.warmup)))
        weight_mult = gain.apply(step + 1, mult) if gain else mult
        for group, (g, b) in enumerate(zip(opt.param_groups, base)):
            g['lr'] = b * max(weight_mult if group == 0 else mult, 0.001)
        if inplace:
            clock.start(step + 1, opt.param_groups[0]['lr'], opt.param_groups[1]['lr'], accum, cfg.clip)
        if _QN['p0'] > 0:
            _QN['p'] = _QN['p0'] * max(0.0, 1.0 - frac / max(_QN['off'], 1e-06))
        for q in list(qlinears.values()) + list(tables):
            if ov_layers is None or q.cached is None:
                q.begin_step()
        neg = unseen[torch.randint(0, unseen.numel(), (n_neg,), device=dev, generator=neg_gen)] if unseen.numel() else unseen
        sub = torch.cat([used, neg])
        head_mod = student.lm_head
        Ws = head_mod.rows(sub) if hasattr(head_mod, 'rows') else head_mod.weight.index_select(0, sub)
        Ws_leaf = Ws.detach().requires_grad_(not skip_unused_rest_grads)
        th = teacher.lm_head.weight if teacher is not None else teacher_head
        Wt = th.index_select(0, sub) if cfg.ce_weight < 1.0 and th is not None else None
        ce_sum = kl_sum = 0.0
        own_step = 0.
        sw_n = n_pos = 0.0
        _PROF['active'] = _PROF['on'] and dev.type == 'cuda' and (step % 20 == 0)
        if _PROF['active']:
            torch.cuda.synchronize()
            _PROF['t'] = time.time()
        merged_now = merged and oom_lv == 0
        units, step_pop = oom_units(oom_lv) if oom_lv else (None, [])
        if units is not None and inplace:
            clock.accum = len(units)
        oom_msg, seen0, computed0, upd0 = (None, seen, computed, clock.n_upd if inplace else 0)
        try:
            n_mb = len(units) if units is not None else accum
            for mb_i in range(n_mb):
                if units is None and (not epoch):
                    epoch = draw()
                mb_norm, mb_div = (None, accum)
                while True:
                    if units is not None:
                        idx, mb_norm, mb_div = units[mb_i]
                        ids, lab, att = collate(examples, idx, dev)
                        fa, fb, counts = positions(examples, idx, cfg.prompt_kl > 0, dev)
                        ht_pf = None
                    else:
                        idx = epoch.pop()
                        step_pop.append(idx)
                        if pf is not None:
                            ids, lab, att, fa, fb, counts, ht_pf = pf.take(idx)
                            if not epoch:
                                epoch = draw()
                            pf.submit(epoch[-1])
                        else:
                            ids, lab, att = collate(examples, idx, dev)
                            fa, fb, counts = positions(examples, idx, cfg.prompt_kl > 0, dev)
                            ht_pf = None
                    scored = lab[:, 1:] != -100
                    if _DROP_ROWS['m'] is not None and n_ep >= _DROP_FROM:
                        if _DROP_ROWS['row'] is not None:
                            _DROP_ROWS['m'][:len(idx)].copy_(_DROP_ROWS['row'][torch.as_tensor(idx)], non_blocking=True)
                        elif not _DROP_ROWS['on']:
                            _DROP_ROWS['m'].fill_(True)
                            _DROP_ROWS['on'] = True
                            log(f'qat SN56_DROP_FROM_EPOCH: dropout on at epoch {n_ep} (step {step})')
                    pos = att[:, 1:].bool() if cfg.prompt_kl > 0 else scored
                    tgt = pos_of[ids.view(-1).index_select(0, fa + 1)]
                    if tgt.numel() or pr_ is None:
                        break
                    if not epoch:
                        epoch = draw()
                if tgt.numel() == 0:
                    continue
                ht, teacher_lens = (None, [])
                if Wt is not None:
                    with torch.no_grad():
                        ht = ht_pf if ht_pf is not None else cache.get(idx, dev)
                        if ht is None:
                            miss = [i for i in idx if i not in cache.d] if cache.partial else idx
                            teacher_lens.extend((len(examples[i][0]) for i in miss))
                            if len(miss) < len(idx):
                                if merged_now:
                                    got_m = packed_sdpa.teacher_missing(teacher, examples, idx, miss, cfg.prompt_kl > 0, dev)
                                else:
                                    ids_m, _, att_m = collate(examples, miss, dev)
                                    fa_m, _, counts_m = positions(examples, miss, cfg.prompt_kl > 0, dev)
                                    h_m = _hidden(teacher, ids_m, att_m, fa_m)
                                    got_m = dict(zip(miss, h_m.split(counts_m)))
                                ht = torch.cat([got_m[i] if i in got_m else cache.d[i].to(dev, non_blocking=True) for i in idx])
                                if merged_now:
                                    if miss:
                                        parts = [got_m[i] for i in miss]
                                        cache.put(miss, [p.size(0) for p in parts], torch.cat(parts))
                                else:
                                    cache.put(miss, counts_m, h_m)
                            else:
                                ht = packed_sdpa.teacher_full(teacher, ids, att, fa, counts, idx, examples) if merged_now else _hidden(teacher, ids, att, fa)
                                cache.put(idx, counts, ht)
                    if tc_prefetch and epoch:
                        cache.prefetch(epoch[-1], dev)
                    if ts_seen is not None and Wt is not None:
                        ii_ = torch.tensor(idx)
                        again_ = ts_seen[ii_]
                        ts_seen[ii_] = True
                        if bool(again_.any()):
                            nu_ = used.numel()
                            ids, lab, n_pick, n_ch = tsamp_replace(ids, lab, fa, fb, scored, ht, Wt[:nu_], used, again_.to(dev), head_scale, head_cap, ts_gen, _TSAMP)
                            if n_pick:
                                if ts_n[0] == 0:
                                    log(f'qat teacher-sampled tokens: first changed batch at step {step}')
                                with torch.no_grad():
                                    ht = _hidden(teacher, ids, att, fa)
                                teacher_lens.extend((len(examples[i][0]) for i in idx))
                            ts_n[0] += int(again_.sum())
                            ts_n[1] += n_pick
                            ts_n[2] += n_ch
                            ts_n[3] += sum((ts_lab[i] for i, a in zip(idx, again_.tolist()) if a))
                pc_rows = None
                if pc_seen is not None and Wt is not None:
                    ii_ = torch.tensor(idx)
                    again_ = bool(pc_seen[ii_].all())
                    pc_seen[ii_] = True
                    if again_ and float(torch.rand((), generator=pc_gen, device=dev)) < _PCOR_B:
                        with torch.no_grad():
                            pm_ = att.bool() & (lab == -100)
                            pm_[:, 0] = False
                            if pc_free is not None:
                                pm_ &= pc_free[ii_].to(dev)[:, None]
                            npm_ = int(pm_.sum())
                            if npm_ > 1:
                                src_ = ids[pm_]
                                hit_ = pm_ & (torch.rand(ids.shape, generator=pc_gen, device=dev) < _PCOR)
                                nh_ = int(hit_.sum())
                                if nh_:
                                    ids = ids.clone()
                                    ids[hit_] = src_[torch.randint(0, npm_, (nh_,), generator=pc_gen, device=dev)]
                                    if not _PCOR_CE:
                                        pc_rows = hit_.any(1)
                                    ht = _hidden(teacher, ids, att, fa)
                                    teacher_lens.extend((len(examples[i][0]) for i in idx))
                                    if pc_n[0] == 0:
                                        log(f'qat SN56_PCOR: first corrupted batch at step {step}')
                                    pc_n[0] += 1
                                    pc_n[1] += nh_
                                    pc_n[2] += npm_
                _pmark('batch+teacher' if teacher_lens else 'batch+teacher(cache)')
                if _DROP_ROWS.get('tok') is not None:
                    tc_, buf_ = (_DROP_ROWS['tokc'], _DROP_ROWS['tok'])
                    if any((i not in tc_ for i in idx)) and ht is not None:
                        with torch.no_grad():
                            from quantkit.heads import apply as _happly
                            nl_ = []
                            for k_ in range(0, ht.shape[0], 2048):
                                z_ = _happly(F.linear(ht[k_:k_ + 2048], Wt).float(), head_scale, head_cap)
                                nl_.append(z_.logsumexp(-1) - z_.gather(1, tgt[k_:k_ + 2048].unsqueeze(1)).squeeze(1))
                            hi_ = (torch.cat(nl_) >= _DROP_TOK).cpu()
                        for i_, h_ in zip(idx, hi_.split(list(counts))):
                            if i_ not in tc_:
                                tc_[i_] = h_
                                _DROP_ROWS['tokn'][0] += int(h_.sum())
                                _DROP_ROWS['tokn'][1] += h_.numel()
                                if len(tc_) in (64, 4096):
                                    log(f"qat SN56_DROP_TOK_NLL: {_DROP_ROWS['tokn'][0] / max(_DROP_ROWS['tokn'][1], 1):.1%} of {_DROP_ROWS['tokn'][1]} positions in {len(tc_)} examples get dropout")
                    buf_[:ids.numel()].zero_()
                    if all((i in tc_ for i in idx)):
                        buf_.index_copy_(0, fa, torch.cat([tc_[i] for i in idx]).to(dev, non_blocking=True))
                _NEFT_ON[0] = _NEFT > 0
                lens = [len(examples[i][0]) for i in idx]
                try:
                    hs = packed_sdpa.packed_hidden(student, ids, fa, lens) if packed else _hidden(student, ids, att, fa)
                finally:
                    _NEFT_ON[0] = False
                _pmark('student fwd')
                w, lab_pos = pos_weights(idx, scored, pos, fb)
                w = packed_sdpa.normalize_packed_weights(w, fb, scored.shape[1], idx.split) if merged_now else w / (w.sum() if mb_norm is None else mb_norm).clamp_min(1e-12)
                # OwnCE measures the original rows' mass before the short-answer boost.
                # Generated rows are KL-only. This correction never changes gradients.
                if own_window is not None and step < 200:
                    with torch.no_grad():
                        orig = torch.tensor([i < NOSWITCH_FROM for i in idx], device=w.device)
                        rid = torch.div(fb, scored.shape[1], rounding_mode='floor')
                        own_step = own_step + torch.stack(((w * orig[rid]).sum(), w.sum())) / mb_div
                lab_mask = lab_pos
                if ce_short is not None and lab_pos is not None and (not (_CE_LATE < 1.0 and frac >= _CE_LATE)):
                    sr_ = ce_short[torch.tensor(idx)].to(w.device)[torch.div(fb, scored.shape[1], rounding_mode='floor')]
                    fd_ = _ce_fade(frac)
                    cw0_ = cfg.ce_weight * fd_
                    s_ = (1.0 - short_ce_weight * fd_) / (1.0 - cw0_)
                    w = w * torch.where(sr_, s_, 1.0).to(w.dtype)
                    lab_pos = lab_pos.float() * torch.where(sr_, short_ce_weight * fd_ / (cw0_ * s_), 1.0).float()
                if pc_rows is not None and lab_pos is not None:
                    lab_pos = lab_pos.float() * (~pc_rows)[torch.div(fb, scored.shape[1], rounding_mode='floor')].float()
                pos_kl = [] if hard is not None else None
                ce, kl, sw = chunked_losses(Ws_leaf, Wt, hs, ht, tgt, w, logit_scale=head_scale, softcap=head_cap, lab=lab_pos, pos_out=pos_kl, distill_bits=cfg.distill_bits)
                if pos_kl:
                    kp = torch.cat(pos_kl).float()
                    rows_ = torch.div(fb, scored.shape[1], rounding_mode='floor')
                    m_ = lab_mask if lab_mask is not None else torch.ones_like(rows_, dtype=torch.bool)
                    s_ = torch.zeros(len(idx), device=kp.device).index_add_(0, rows_[m_], kp[m_])
                    c_ = torch.zeros(len(idx), device=kp.device).index_add_(0, rows_[m_], torch.ones_like(kp[m_]))
                    v_, has_ = ((s_ / c_.clamp_min(1)).cpu(), (c_ > 0).cpu())
                    ii_ = torch.tensor(idx)[has_]
                    old_ = hard[ii_]
                    hard[ii_] = torch.where(hard_seen[ii_], 0.5 * old_ + 0.5 * v_[has_], v_[has_])
                    hard_seen[ii_] = True
                if _NAN_DEBUG and (not (torch.isfinite(ce) and torch.isfinite(kl))):
                    lens_ = [len(examples[i][0]) for i in idx]
                    log(f"NAN DEBUG step {step}: ce {float(ce)} kl {float(kl)}; batch {tuple(ids.shape)} rows {len(idx)} lens {min(lens_)}..{max(lens_)}; positions {tgt.numel()}; hs finite {bool(torch.isfinite(hs).all())}; ht {('none' if ht is None else bool(torch.isfinite(ht).all()))}; w sum {float(w.sum()):.4g}; Ws finite {bool(torch.isfinite(Ws_leaf).all())}")
                    raise RuntimeError('SN56_NAN_DEBUG: non-finite loss')
                sw_n, n_pos = (sw_n + sw, n_pos + tgt.numel())
                _pmark('loss fwd')
                cw = _CE_LATE_W if _CE_LATE < 1.0 and frac >= _CE_LATE else cfg.ce_weight * _ce_fade(frac)
                if _OOM_INJECT.get(step, 0) > 0 and mb_i == n_mb - 1:
                    _OOM_INJECT[step] -= 1
                    raise torch.OutOfMemoryError('CUDA out of memory (SN56_QAT_OOM_INJECT)')
                ((cw * ce + (1 - cw) * kl) / mb_div).backward()
                _pmark('backward')
                ce_sum, kl_sum = (ce_sum + ce.detach() / mb_div, kl_sum + kl.detach() / mb_div)
                seen += sum(lens)
                computed += sum(lens) if packed else max(lens) * len(lens)
                f_lin, f_att = trained_tokens(n_dec, a_w, n_layers, lens)
                f_head = 2.0 * Ws.shape[0] * Ws.shape[1] * tgt.numel()
                head_passes = 2 if skip_unused_rest_grads else 3
                teacher_flops = sum(trained_tokens(n_dec, a_w, n_layers, teacher_lens)) if teacher_lens else 0.0
                meter.add(3 * (f_lin + f_att) + head_passes * f_head + (f_head if Wt is not None else 0.0) + teacher_flops, recompute=ckpt * (f_lin + f_att))
        except Exception as e_:
            is_oom = _is_oom(e_)
            if not (oom_ok if is_oom else step_ok):
                raise
            oom_msg = f"{type(e_).__name__}: {(str(e_).strip().splitlines()[0][:160] if str(e_).strip() else '')}"
        if oom_msg is not None:
            hs = ht = ht_pf = ce = kl = w = ids = lab = att = fa = fb = tgt = pos = scored = lab_pos = lab_mask = None
            Ws = Ws_leaf = Wt = sub = neg = None
            if is_oom or fail_n % 2 == 0:
                epoch.extend(reversed(step_pop))
            for p_ in student.parameters():
                p_.grad = None
            opt.zero_grad(set_to_none=True)
            for m_ in masters:
                m_.grad = None
            dirty = clock.n_upd - upd0 if inplace else 0
            if inplace:
                clock.deferred, clock.pending, clock.norms = ([], None, [])
                for q_ in qlinears.values():
                    if hasattr(q_, 'count'):
                        q_.count = 0
            seen, computed = (seen0, computed0)
            import gc as _gc
            _gc.collect()
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
            if not is_oom:
                fail_n += 1
                if fail_n >= 8:
                    raise RuntimeError(f'QAT step {step}: {fail_n} failures in a row, last {oom_msg}')
                continue
            if good is not None and good.drop():
                continue
            oom_n += 1
            if oom_chunks(oom_lv + 1) > _OOM_MAX_CHUNKS:
                if step == 0 or GUARD[0]:
                    raise torch.OutOfMemoryError(f'QAT step {step} out of memory at the smallest micro-batches ({oom_msg})')
                log(f'qat step {step}: out of memory again at the smallest micro-batches ({oom_msg}); stopping QAT here, the last completed step is kept')
                w_stop = True
                continue
            oom_lv += 1
            log(f'qat step {step}: out of memory ({oom_msg}); step discarded, redone and continued with {oom_desc(oom_lv)}' + (f'; {dirty} layer updates of the failed attempt stay (in-backward updates)' if dirty else '') + (f' (GPU {torch.cuda.memory_allocated(dev) / 2 ** 30:.1f} GB allocated after freeing)' if dev.type == 'cuda' else ''))
            continue
        fail_n = 0
        if inplace:
            clock.flush()
            if clock.defer:
                clock.run_deferred(cfg.clip)
        if Ws_leaf.grad is not None and Ws.requires_grad:
            Ws.backward(Ws_leaf.grad)
        if fused:
            norms = [q.cached.grad.norm(dtype=torch.float32) for q in trained_q if q.cached.grad is not None]
            coef = (cfg.clip / (torch.stack(norms).norm().double() + 1e-06)).clamp(max=1.0).float()
            if ov_layers is not None:
                fused.scale_grads(coef)
            else:
                fused.step(opt.param_groups[0]['lr'], coef)
            for q in qlinears.values():
                if not q.trains_latent:
                    q.end_step()
                elif getattr(q, 'lattice', None) == 'e8' and q.scale.grad is not None:
                    q.scale.grad.zero_()
            for t in tables:
                t.end_step()
        else:
            for q in list(qlinears.values()) + list(tables):
                q.end_step()
        if pr_ is not None and (not pr_.aborted):
            with torch.no_grad():
                ps_ = [p for g in opt.param_groups[:2] for p in g['params']] + rest
                if getattr(pr_, 'flat', False):
                    for p in ps_:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                    pr_.avg_flat_(('g', step), rank, [p.grad for p in ps_])
                else:
                    for i, p in enumerate(ps_):
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        if not pr_.avg_(('g', step, i), rank, p.grad):
                            break
        if lat_opt is not None:
            lat_opt.step(max(mult, 0.001), pr_ if pr_ is not None and getattr(pr_, 'flat', False) and (not pr_.aborted) else None, frac)
        with torch.no_grad():
            for m, p in zip(masters, rest):
                m.grad = None if p.grad is None else p.grad.float()
                p.grad = None
        if fused:
            torch.nn.utils.clip_grad_norm_([p for p in table_latents + scales + masters if p.grad is not None], cfg.clip)
        else:
            if _NAN_DEBUG:
                names_ = {id(q.scale): n for n, q in qlinears.items() if getattr(q, 'scale', None) is not None}
                bad_ = [names_.get(id(p_), f'param{i_}') for i_, p_ in enumerate(latents + scales + masters) if p_.grad is not None and (not bool(torch.isfinite(p_.grad).all()))]
                if bad_:
                    log(f'NAN DEBUG step {step}: {len(bad_)} non-finite gradients, first {bad_[:4]}; ce {float(ce_sum)} kl {float(kl_sum)}')
                    raise RuntimeError('SN56_NAN_DEBUG: non-finite gradient')
            torch.nn.utils.clip_grad_norm_(latents + scales + masters, cfg.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if frozen_rest:
            for m in masters:
                m.grad = None
        _pmark('update (end_step, clip, optimiser)')
        if _PROF['active']:
            _PROF['n'] += 1
            if _PROF['n'] % 10 == 0:
                tot = sum(_PROF['acc'].values())
                log(f"step profile ({_PROF['n']} sampled steps): " + ', '.join((f"{k} {1000.0 * v / _PROF['n']:.1f} ms ({100 * v / tot:.0f}%)" for k, v in _PROF['acc'].items())) + f"; total {1000.0 * tot / _PROF['n']:.1f} ms/step")
        with torch.no_grad():
            for m, p in zip(masters if not frozen_rest else (), rest):
                p.data.copy_(m.data)
            for s in scales:
                s.data.clamp_(min=1e-07)
        if ov_layers is not None:
            fused.latent_updates(opt.param_groups[0]['lr'], coef, _OV['side'], _on_layer)
        if cfg.ema is not None:
            cfg.ema.update(step + 1, frac)
        if after_step is not None and after_step(frac):
            w_stop = True
        step += 1
        if own_window is not None and step <= 200 and isinstance(own_step, torch.Tensor):
            own_window.append(own_step)
        if cst is not None and step % codestat.EVERY == 0:
            overlap_sync()
            cst.record(step, frac, opt.param_groups[0]['lr'])
        if step == 1 and cache.gpu_want > 0 and (Wt is not None):
            n_all = sum((max(len(a) - 1, 0) if cfg.prompt_kl > 0 else sum((x != -100 for x in b[1:])) for a, b in examples))
            need = n_all * student.config.hidden_size * 2.0
            got = cache.gpu_ready(dev, need)
            log(f"qat teacher cache: {('on the GPU' if got else 'host')} (all states {need / 2 ** 30:.1f} GB; asked up to {cache.gpu_want:g} GB; " + (f'peak so far {torch.cuda.max_memory_reserved(dev) / 2 ** 30:.1f} GB reserved, {torch.cuda.max_memory_allocated(dev) / 2 ** 30:.1f} GB allocated, {got / 2 ** 30:.1f} GB room left)' if dev.type == 'cuda' else 'CPU)'))
        if dev.type == 'cuda' and step in (1, 50):
            log(f'qat peak after step {step}: {torch.cuda.max_memory_allocated(dev) / 2 ** 30:.1f} GB allocated, {torch.cuda.max_memory_reserved(dev) / 2 ** 30:.1f} GB reserved of {torch.cuda.get_device_properties(dev).total_memory / 2 ** 30:.1f} GB')
        prof.step(step)
        run.append(torch.stack([torch.as_tensor(ce_sum, dtype=torch.float32, device=dev), torch.as_tensor(kl_sum, dtype=torch.float32, device=dev), torch.as_tensor(sw_n, dtype=torch.float32, device=dev) / max(n_pos, 1)]))
        if step % cfg.log_every == 0:
            k = torch.stack(run[-cfg.log_every:]).mean(0)
            if good is not None:
                sg = clock.scale_g if inplace else 1.0
                k = torch.cat((k, torch.as_tensor(sg, dtype=torch.float32, device=dev).view(1)))
            k = k.tolist()
            if gain and step <= 200:
                signal = k[0]
                if own_window is not None:
                    signal = float('nan')  # LatentGain keeps AutoLR for missing windows.
                    if len(own_window) == cfg.log_every:
                        num, den = torch.stack(own_window).double().sum(0).tolist()
                        if 0 < num <= den:
                            signal = k[0] * den / num
                            log(f'OwnCE step={step} raw={k[0]:.10f} share={num/den:.10f} corrected={signal:.10f}')
                    own_window.clear()
                gain.observe(step, signal)
            run = run[-cfg.log_every:]
            if good is not None:
                if all((math.isfinite(x) for x in k)) and k[-1] > 0:
                    good.save(step)
                    n_back = 0
                else:
                    n_back += 1
                    if not good.restore():
                        raise BrokenWeights(f'QAT step {step}: loss or gradient not finite (ce {k[0]}, kl {k[1]}), no good copy')
                    if n_back > 3:
                        raise Diverged(f'QAT step {step}: loss or gradient not finite {n_back} times in a row; weights back to step {good.step}')
                    run = []
                    continue
            el = time.time() - t0
            swt = f' label-loss positions {k[2]:.2%}' if os.environ.get('SN56_CE_TEACHER_NLL', '0') not in ('', '0') else ''
            log(f"qat step {step} {frac:5.1%} ce {k[0]:.4f} kl {k[1]:.4f}{swt} {seen / el:.0f} tok/s {meter.text()} lr {opt.param_groups[0]['lr']:.3g} tokens {seen}")
    if pf is not None:
        pf.close()
    if good is not None:
        if not good.finite():
            good.restore()
        good.copy = good.host = None
    if ov_layers is not None:
        overlap_sync()
        _OV['side'] = None
        for l, inner in zip(ov_layers, ov_inner):
            l._compiled_call_impl = inner
        for q in fused.q:
            q.cached = None
    if pc_seen is not None:
        log(f'qat SN56_PCOR: {pc_n[0]} micro-batches corrupted, {pc_n[1]} prompt tokens changed ({pc_n[1] / max(pc_n[2], 1):.1%} of their prompt tokens)')
    if ts_seen is not None:
        log(f"qat teacher-sampled tokens: {ts_n[0]} row visits changed, {ts_n[1]} positions sampled, {ts_n[2]} tokens changed ({ts_n[2] / max(ts_n[3], 1):.1%} of those rows' answer tokens)")
    student.eval()
    use = os.environ.get('SN56_EMA_USE', '')
    if use and cfg.ema is not None and (cfg.ema.avg is not None):
        cfg.ema.swap(cfg.ema.halves.index(float(use)))
        cfg.ema_selected = True
        log(f'qat: final weights = latent EMA half-life {float(use):g} steps ({cfg.ema.n} updates from {cfg.ema.start:.0%})')
    if snap is not None:
        with torch.no_grad():
            torch._foreach_lerp_([p.data for q in trained_q for p in (q.weight, q.scale)], snap, _SNAP_W)
            for q in trained_q:
                q.scale.data.clamp_(min=1e-07)
        log(f'qat: final weights = {1 - _SNAP_W:g} x end + {_SNAP_W:g} x the snapshot from {_SNAP_AT:.0%}')
        del snap
    if cst is not None:
        cst.record(step, 1.0, opt.param_groups[0]['lr'], tag='final')
        cst = None
    if ho is not None:
        holdout_eval(f'final step {step}')
        student.eval()
    log(f"qat done: {step} steps, {seen / 1000000.0:.2f} M tokens{(' on this replica' if pr_ is not None else '')}, {time.time() - t0:.0f} s, padding {1 - seen / max(computed, 1):.1%}")
    if hard is not None and bool(hard_seen.any()):
        hv = hard[hard_seen]
        q = torch.quantile(hv, torch.tensor([0.5, 0.9, 0.99]))
        top = hv.sort(descending=True).values
        log(f'qat hard rows: {int(hard_seen.sum())} rows seen, row loss median {q[0]:.4f} p90 {q[1]:.4f} p99 {q[2]:.4f}; top 10% of rows hold {float(top[:max(1, len(top) // 10)].sum() / top.sum()):.0%} of the loss')
    meter.done(log)
    return step

@torch.no_grad()
def label_nll_share(model, examples, nll: float, n_examples: int=96, chunk: int=2048, seed: int=0) -> float:
    import random
    import torch.nn.functional as F
    from quantkit.heads import logits as head_logits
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
            loss = F.cross_entropy(head_logits(model, h[a:a + chunk]).float(), tgt[a:a + chunk], reduction='none')
            hit += int((loss > nll).sum())
        tot += int(tgt.numel())
    return hit / max(tot, 1)
