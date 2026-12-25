import gc
import contextlib
import math
import os
import time
import torch
from .prof import StepProfiler
from quantkit.bf16 import bf16_round_ste
from quantkit.quant import GroupQuant, bf16_round, sdpa_ctx

def _round_ste(x):
    return x + (torch.round(x) - x).detach()
SYM = [False]

class ARLinear(torch.nn.Module):

    def __init__(self, lin: torch.nn.Linear, gq: GroupQuant, clip=(0.5, 1.5)):
        super().__init__()
        o, i = lin.weight.shape
        g = gq.group_size
        self.out_features, self.in_features, self.group, self.bits = (o, i, g, gq.bits)
        self.lo, self.hi = (-(1 << gq.bits - 1), (1 << gq.bits - 1) - 1)
        dev = lin.weight.device
        self.__dict__['_orig_lin'] = lin
        self.register_buffer('w', lin.weight.detach().float().view(o, i // g, g).clone())
        s0 = gq.scale.to(dev).float().view(o, -1, 1)
        z0 = (gq.zero.to(dev).float() if gq.zero is not None else torch.zeros_like(gq.scale, dtype=torch.float32, device=dev)).view(o, -1, 1)
        self.register_buffer('s0', s0.clamp_min(1e-08))
        self.register_buffer('lo0', (self.lo - z0).clamp(max=-0.001))
        self.register_buffer('hi0', (self.hi - z0).clamp(min=0.001))
        self.v = torch.nn.Parameter(torch.zeros(o, i // g, g, device=dev))
        self.alpha = torch.nn.Parameter(torch.ones(o, i // g, 1, device=dev))
        self.beta = torch.nn.Parameter(torch.ones(o, i // g, 1, device=dev))
        self.clip = clip
        self.bias = lin.bias
        self.sym = SYM[0]

    def _params(self):
        if self.sym:
            s = (self.s0 * self.alpha).clamp_min(1e-08)
            s = s + (bf16_round(s.detach()) - s).detach()
            return (s, torch.zeros_like(s))
        lo_u, hi_u = (self.lo0 * self.alpha, self.hi0 * self.beta)
        s = (self.s0 * ((hi_u - lo_u) / (self.hi - self.lo))).clamp_min(1e-08)
        s = s + (bf16_round(s.detach()) - s).detach()
        z = _round_ste(self.lo - lo_u * (self.s0 / s)).clamp(self.lo, self.hi)
        return (s, z)

    def qweight(self):
        s, z = self._params()
        q = _round_ste(self.w / s + self.v + z).clamp(self.lo, self.hi)
        return ((q - z) * s).view(self.out_features, self.in_features)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.qweight().to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    @torch.no_grad()
    def project(self):
        self.v.clamp_(-0.5, 0.5)
        self.alpha.clamp_(*self.clip)
        self.beta.clamp_(*self.clip)

    @torch.no_grad()
    def export(self) -> GroupQuant:
        s, z = self._params()
        q = torch.round(self.w / s + self.v + z).clamp(self.lo, self.hi)
        o, i = (self.out_features, self.in_features)
        return GroupQuant(q.view(o, i).to(torch.int8).cpu(), s.view(o, -1).to(torch.bfloat16).cpu(), z.view(o, -1).to(torch.int8).cpu(), self.bits, self.group)

def pack_samples(examples, seq: int, n: int, seed: int):
    import random
    rng = random.Random(seed)
    order = rng.sample(range(len(examples)), len(examples))
    rows, buf = ([], [])
    for k in order:
        buf.extend(examples[k][0])
        while len(buf) >= seq and len(rows) < n:
            rows.append(buf[:seq])
            buf = buf[seq:]
        if len(rows) >= n:
            break
    if not rows and buf:
        rows.append(buf)
    return torch.tensor(rows, dtype=torch.long)

class _Stop(Exception):
    pass

@torch.no_grad()
def _layer0_inputs(model, ids, chunk=8):
    layers = model.model.layers
    hs, kw = ([], {})

    def catch(module, args, kwargs):
        hs.append(args[0].detach() if args else kwargs['hidden_states'].detach())
        if not kw:
            kw.update({k: v for k, v in kwargs.items() if k != 'hidden_states'})
        raise _Stop
    h = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    try:
        for a in range(0, ids.shape[0], chunk):
            try:
                model.model(input_ids=ids[a:a + chunk].to(model.device), use_cache=False)
            except _Stop:
                pass
    finally:
        h.remove()
    return (torch.cat(hs), kw)

def _out(x):
    return x[0] if isinstance(x, (tuple, list)) else x

def _kw_for(kw, n, chunk):
    out = {}
    for k, v in kw.items():
        if torch.is_tensor(v) and v.dim() == 4 and (v.shape[0] == chunk) and (n != chunk):
            v = v[:1].expand(n, *v.shape[1:]) if n > 1 else v[:1]
        out[k] = v
    return out
_FUSED: dict = {}

def _fused_step(params, vb, ab, vids):
    bounds = tuple((vb if id(p) in vids else ab for p in params))
    fn = _FUSED.get(bounds)
    if fn is None:

        def step(ps, gs, bs, better, neg_cur):
            for p, g, b, (lo, hi) in zip(ps, gs, bs, bounds):
                b.copy_(torch.where(better, p, b))
                p.copy_((p + neg_cur * torch.sign(g)).clamp(lo, hi))
        fn = _FUSED[bounds] = torch.compile(step)
    return fn

def _functional_update(layer, names, params, inputs, target, norm, kw, best_t, best_state, rate, bounds):

    def reconstruction(ps):
        output = _out(torch.func.functional_call(layer, dict(zip(names, ps)), (inputs,), kw))
        return ((output.float() - target.float()).pow(2).mean((-1, -2)) / norm).mean()
    grads, loss = torch.func.grad_and_value(reconstruction)(params)
    with torch.no_grad():
        better = loss < best_t
        best_t.copy_(torch.where(better, loss, best_t))
        for param, grad, best, (lo, hi) in zip(params, grads, best_state, bounds):
            best.copy_(torch.where(better, param, best))
            param.copy_((param + rate * torch.sign(grad)).clamp(lo, hi))
_FULL_STEP = None

def _ar_fa3_ctx(student, log):
    if os.environ.get('SN56_AR_EXPERIMENT_FA3') == '1' and torch.cuda.is_available():
        from .ar_fa3 import use_fa3
        return use_fa3(student, log)
    return contextlib.nullcontext()

def _unwrap_ar(student) -> int:
    n = 0
    for _, host in list(student.named_modules()):
        for leaf, child in list(host.named_children()):
            if isinstance(child, ARLinear) and '_orig_lin' in child.__dict__:
                setattr(host, leaf, child.__dict__['_orig_lin'])
                n += 1
    return n
GUARD = [False]
_SAFE_AR = {'SN56_AR_EXPERIMENT_GRAPH': '0', 'SN56_AR_EXPERIMENT_FULLSTEP': '0', 'SN56_AR_EXPERIMENT_PROP_COMPILE': '0', 'SN56_AR_COMPILE': '0', 'SN56_AR_FUSED_STEP': '0'}

def plain_env(log=print, fa3: bool=True) -> None:
    off = _SAFE_AR if fa3 else dict(_SAFE_AR, SN56_AR_EXPERIMENT_FA3='0')
    changed = [k for k, v in off.items() if os.environ.get(k) != v]
    os.environ.update(off)

def autoround_blocks(*args, **kwargs) -> dict:
    try:
        return _autoround_blocks_entry(*args, **kwargs)
    except Exception:
        _unwrap_ar(args[0] if args else kwargs['student'])
        raise

def _autoround_blocks_entry(*args, **kwargs) -> dict:
    if os.environ.get('SN56_AR_SPEED', '0') == '1':
        for k in ('SN56_AR_EXPERIMENT_FULLSTEP', 'SN56_AR_EXPERIMENT_FA3', 'SN56_AR_EXPERIMENT_GRAPH', 'SN56_AR_EXPERIMENT_PROP_COMPILE', 'SN56_AR_INPLACE', 'SN56_AR_EXPERIMENT_REUSE_POOL'):
            os.environ.setdefault(k, '1')
    with sdpa_ctx('SN56_AR_SDPA'), _ar_fa3_ctx(args[0] if args else kwargs['student'], kwargs.get('log', print)):
        if os.environ.get('SN56_AR_EXPERIMENT_GRAPH') != '1' or not torch.cuda.is_available():
            return _autoround_blocks(*args, **kwargs)
        caller = torch.cuda.current_stream()
        training_stream = torch.cuda.Stream()
        training_stream.wait_stream(caller)
        with torch.cuda.stream(training_stream):
            result = _autoround_blocks(*args, **kwargs)
        caller.wait_stream(training_stream)
        return result

def _autoround_blocks(student, inits: dict, examples, seconds: float, log=print, seed=0, iters=200, lr=None, batch=8, seq=2048, n_samples=512, clip=(0.5, 1.5), exports=None, snaps=(), snap_exports=None, no_cut=False, times=None, snap_err=None, pair=None) -> dict:
    t_start = time.time()
    layers = student.model.layers
    dev = next(layers.parameters()).device
    dist_ = None
    if pair is not None:
        import torch.distributed as dist_
        rank = pair[1]
        batch, n_samples = (max(1, batch // 2), max(1, n_samples // 2))

        def _avg(t):
            dist_.all_reduce(t)
            return t.mul_(0.5)

        def avg_f(x):
            return float(_avg(torch.tensor([float(x)], dtype=torch.float64, device=dev)))
    else:
        avg_f = float
    ids = pack_samples(examples, seq, n_samples, seed)
    chunk = min(8, ids.shape[0])
    with torch.no_grad():
        x, kw = _layer0_inputs(student, ids, chunk)
    n = x.shape[0]
    log(f'autoround: {n} rows x {ids.shape[1]} tokens, {iters} iters, batch {batch}, clip {clip}, {seconds:.0f} s for {len(layers)} layers')
    if not GUARD[0]:
        del ids
    big = n >= 2048 or x.numel() * x.element_size() >= 8 * 2 ** 30
    inplace = os.environ.get('SN56_AR_INPLACE', '1' if big else '0') == '1'
    student_in, teacher_in = (x, x.clone()) if inplace else (x, x)
    torn, cur = ([False], [0])

    def run_(layer, H):
        if not inplace:
            return torch.cat([_out(layer(H[a:a + chunk], **_kw_for(kw, H[a:a + chunk].shape[0], chunk))) for a in range(0, H.shape[0], chunk)])
        for a in range(0, H.shape[0], chunk):
            try:
                H[a:a + chunk] = _out(layer(H[a:a + chunk], **_kw_for(kw, H[a:a + chunk].shape[0], chunk)))
            except Exception as e:
                if not GUARD[0]:
                    raise
            else:
                continue
            fn, layer._compiled_call_impl = (layer._compiled_call_impl, None)
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                H[a:a + chunk] = torch.cat([_out(layer(h, **_kw_for(kw, 1, chunk))) for h in H[a:a + chunk].split(1)])
            except Exception:
                torn[0] = torn[0] or a > 0
                raise
            finally:
                layer._compiled_call_impl = fn
        return H

    @torch.no_grad()
    def _rebuild(li):
        nonlocal student_in, teacher_in, kw
        torn[0] = False
        student_in = teacher_in = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        h, kw = _layer0_inputs(student, ids, chunk)
        for j in range(li):
            fn, layers[j]._compiled_call_impl = (layers[j]._compiled_call_impl, None)
            try:
                for a in range(0, h.shape[0], chunk):
                    h[a:a + chunk] = _out(layers[j](h[a:a + chunk], **_kw_for(kw, h[a:a + chunk].shape[0], chunk)))
            finally:
                layers[j]._compiled_call_impl = fn
        student_in, teacher_in = (h, h.clone()) if inplace else (h, h)
    g = torch.Generator().manual_seed(seed)
    probe = torch.arange(min(n, max(batch, 8)))
    out = {}
    split_timing = os.environ.get('SN56_AR_EXPERIMENT_SPLIT_TIMING') == '1'

    def phase_mark():
        if not split_timing:
            return 0.0
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        return time.perf_counter()
    _st = {}

    def _do_layer(li):
        nonlocal student_in, teacher_in
        phase_start = phase_mark()
        t0 = time.time()
        layer = layers[li]
        prefix = f'model.layers.{li}.'
        for p in layer.parameters():
            p.requires_grad_(False)
        if os.environ.get('SN56_AR_EXPERIMENT_PROP_COMPILE') == '1' and dev.type == 'cuda':
            layer.compile(dynamic=True)
        if _st.get('li') == li:
            targets, norm2 = (_st['targets'], _st['norm2'])
        else:
            _st['phase'] = 'teacher targets'
            with torch.no_grad():
                targets = run_(layer, teacher_in)
                norm2 = torch.cat([targets[a:a + chunk].float().pow(2).mean((-1, -2)) for a in range(0, targets.shape[0], chunk)]).clamp_min(1e-12)
            _st.update(li=li, targets=targets, norm2=norm2)
        _st['phase'] = 'setup'
        phase_targets = phase_mark()
        qs = {}
        for name, m in list(layer.named_modules()):
            if isinstance(m, torch.nn.Linear) and prefix + name + '.weight' in inits:
                parent, leaf = name.rsplit('.', 1) if '.' in name else ('', name)
                host = layer.get_submodule(parent) if parent else layer
                q = ARLinear(m, inits[prefix + name + '.weight'], clip)
                setattr(host, leaf, q)
                qs[prefix + name + '.weight'] = (q, host, leaf, m)
        _st['orig'] = [(host, leaf, m) for _, host, leaf, m in qs.values()]
        params = [p for q, *_ in qs.values() for p in ((q.v, q.alpha) if q.sym else (q.v, q.alpha, q.beta))]
        use_full_step = os.environ.get('SN56_AR_EXPERIMENT_FULLSTEP') == '1' and dev.type == 'cuda' and no_cut and (dist_ is None) and (not SYM[0]) and (snap_exports is None) and (os.environ.get('SN56_AR_FAST', '1') == '1')
        if not use_full_step and os.environ.get('SN56_AR_COMPILE', '0') == '1' and (dev.type == 'cuda' or os.environ.get('SN56_AR_COMPILE_CPU') == '1'):
            layer.compile(dynamic=os.environ.get('SN56_AR_EXPERIMENT_STATIC', '0') != '1')

        def loss_on(rows):
            H = student_in[rows]
            o = _out(layer(H, **_kw_for(kw, H.shape[0], chunk)))
            return ((o.float() - targets[rows].float()).pow(2).mean((-1, -2)) / norm2[rows]).mean()
        with torch.no_grad():
            e_init = avg_f(loss_on(probe))
        left = seconds - (time.time() - t_start)
        share = max(0.0, left / (len(layers) - li))
        n_it, lr0 = (iters, lr if lr else 1.0 / iters)
        best, best_state, it = (float('inf'), None, 0)
        t_it = None
        fast = os.environ.get('SN56_AR_FAST', '1') == '1'
        if fast:
            best_t = torch.full((), float('inf'), device=dev)
            best_state = [p.detach().clone() for p in params]
            vs = [q.v for q, *_ in qs.values()]
            ab = [t for q, *_ in qs.values() for t in (q.alpha, q.beta)]
        fused = None
        if fast and os.environ.get('SN56_AR_FUSED_STEP', '1') == '1' and (os.environ.get('SN56_AR_COMPILE', '0') == '1') and (dev.type == 'cuda' or os.environ.get('SN56_AR_COMPILE_CPU') == '1'):
            fused = _fused_step(params, (-0.5, 0.5), tuple(clip), {id(t) for t in vs})
        if use_full_step:
            id_to_name = {id(p): name for name, p in layer.named_parameters()}
            pnames = tuple((id_to_name[id(p)] for p in params))
            v_ids = {id(p) for p in vs}
            bounds = tuple(((-0.5, 0.5) if id(p) in v_ids else tuple(clip) for p in params))
            all_rows = torch.stack([torch.randint(0, n, (min(batch, n),), generator=g) for _ in range(n_it)]).to(dev)
            rates = torch.tensor([-lr0 * (1.0 - step / n_it) for step in range(n_it)], dtype=torch.float32, device=dev)
            global _FULL_STEP
            if _FULL_STEP is None:
                _FULL_STEP = torch.compile(_functional_update, fullgraph=True, dynamic=False)

            def full_update(rows, rate):
                H = student_in[rows]
                _FULL_STEP(layer, pnames, params, H, targets[rows], norm2[rows], _kw_for(kw, H.shape[0], chunk), best_t, best_state, rate, bounds)
        sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == 'cuda' else lambda: None
        prof = StepProfiler(f'autoround layer {li + 1}', (100, 110), log) if li + 1 == int(os.environ.get('SN56_PROFILE_LAYER', '3')) else None
        replay = full_replay = None
        use_graph = os.environ.get('SN56_AR_EXPERIMENT_GRAPH', '0') == '1' and dev.type == 'cuda' and (fused is not None) and (dist_ is None) and (snap_exports is None)
        phase_warm = phase_mark()
        _st['phase'] = 'optimisation'
        while it < n_it:
            if prof is not None:
                prof.step(it)
            if it == 4 and (not no_cut):
                if fast:
                    sync()
                t_it = (time.time() - t_loop) / 3
                spent = time.time() - (t_loop if li == 0 else t0)
                fit = int(max(0.0, share - spent) / max(t_it, 1e-06)) + 3
                if dist_ is not None:
                    ft = torch.tensor([fit], dtype=torch.int64, device=dev)
                    dist_.broadcast(ft, src=0)
                    fit = int(ft)
                if fit < n_it:
                    n_it = max(it + 1, fit + 1)
                    if not lr:
                        lr0 = 1.0 / n_it
            if it == 1:
                if fast:
                    sync()
                t_loop = time.time()
            if use_full_step:
                if use_graph and it == 4 and (n_it - it >= 32):
                    capture_rows = all_rows[it].clone()
                    capture_rate = rates[it].clone()
                    full_replay = torch.cuda.CUDAGraph()
                    sync()
                    with torch.cuda.graph(full_replay, stream=torch.cuda.current_stream(dev)):
                        full_update(capture_rows, capture_rate)
                if full_replay is not None:
                    capture_rows.copy_(all_rows[it])
                    capture_rate.copy_(rates[it])
                    full_replay.replay()
                else:
                    full_update(all_rows[it], rates[it])
                it += 1
                continue
            if use_graph and it == 4 and (n_it - it >= 32):
                graph_rows = torch.stack([torch.randint(0, n, (min(batch, n),), generator=g) for _ in range(it, n_it)]).to(dev)
                graph_rates = torch.tensor([-lr0 * (1.0 - step / n_it) for step in range(it, n_it)], dtype=torch.float32, device=dev)
                current_rows = graph_rows[0].clone()
                current_rate = graph_rates[0].clone()
                replay = torch.cuda.CUDAGraph()
                sync()
                with torch.cuda.graph(replay, stream=torch.cuda.current_stream(dev)):
                    loss = loss_on(current_rows)
                    lt = loss.detach()
                    better = lt < best_t
                    best_t.copy_(torch.where(better, lt, best_t))
                    loss.backward()
                    if any((p.grad is None for p in params)):
                        raise RuntimeError('Graph AutoRound requires all parameters to have gradients')
                    with torch.no_grad():
                        fused(params, [p.grad for p in params], best_state, better, current_rate)
                        for p in params:
                            p.grad = None
            if replay is not None:
                current_rows.copy_(graph_rows[it - 4])
                current_rate.copy_(graph_rates[it - 4])
                replay.replay()
                it += 1
                continue
            rows = torch.randint(0, n, (min(batch, n),), generator=g)
            loss = loss_on(rows.to(student_in.device))
            if dist_ is not None:
                loss.backward()
                gl = [p.grad for p in params]
                flat = torch.cat([x.reshape(-1).to(torch.bfloat16) for x in gl] + [loss.detach().reshape(1).to(torch.bfloat16)])
                dist_.all_reduce(flat)
                a = 0
                for x in gl:
                    x.copy_(flat[a:a + x.numel()].view_as(x))
                    a += x.numel()
                loss = (flat[a].float() * 0.5).requires_grad_(False)
                del flat
            if fast:
                with torch.no_grad():
                    lt = loss.detach()
                    better = lt < best_t
                    best_t = torch.where(better, lt, best_t)
                    if fused is None:
                        for b, p in zip(best_state, params):
                            b.copy_(torch.where(better, p, b))
            else:
                lv = float(loss.detach())
                if lv < best:
                    best = lv
                    best_state = [p.detach().clone() for p in params]
            if dist_ is None:
                loss.backward()
            cur = lr0 * (1.0 - it / n_it)
            with torch.no_grad():
                if fused is not None and all((p.grad is not None for p in params)):
                    fused(params, [p.grad for p in params], best_state, better, torch.full((), -cur, device=dev))
                    for p in params:
                        p.grad = None
                elif fast:
                    if fused is not None:
                        for b, p in zip(best_state, params):
                            b.copy_(torch.where(better, p, b))
                    ps = [p for p in params if p.grad is not None]
                    torch._foreach_add_(ps, torch._foreach_sign([p.grad for p in ps]), alpha=-cur)
                    for p in ps:
                        p.grad = None
                    torch._foreach_clamp_min_(vs, -0.5)
                    torch._foreach_clamp_max_(vs, 0.5)
                    torch._foreach_clamp_min_(ab, clip[0])
                    torch._foreach_clamp_max_(ab, clip[1])
                else:
                    for p in params:
                        if p.grad is not None:
                            p.add_(p.grad.sign(), alpha=-cur)
                            p.grad = None
                    for q, *_ in qs.values():
                        q.project()
            it += 1
            if snap_exports is not None and it in snaps:
                with torch.no_grad():
                    for path, (q, *_) in qs.items():
                        g_ = q.export()
                        snap_exports.setdefault(it, {})[path] = (g_.q.detach().cpu().clone(), g_.scale.detach().cpu().clone(), None if g_.zero is None else g_.zero.detach().cpu().clone())
                    if snap_err is not None:
                        snap_err.setdefault(it, {})[li] = float(loss_on(probe))
        if replay is not None:
            sync()
            log(f'autoround graph replayed {n_it - 4} iterations at layer {li + 1}')
            del replay, graph_rows, graph_rates, current_rows, current_rate, loss, lt, better
        if full_replay is not None:
            sync()
            log(f'autoround functional graph replayed {n_it - 4} iterations at layer {li + 1}')
            del full_replay, capture_rows, capture_rate
        phase_opt = phase_mark()
        _st['phase'] = 'result check'
        with torch.no_grad():
            if fast and (not bool(torch.isfinite(best_t))):
                best_state = None
            e_last = avg_f(loss_on(probe))
            if best_state is not None:
                last = [p.detach().clone() for p in params]
                for p, b in zip(params, best_state):
                    p.copy_(b)
                e_best = avg_f(loss_on(probe))
                if e_last < e_best:
                    for p, b in zip(params, last):
                        p.copy_(b)
                    e_best = e_last
                del last
            else:
                e_best = e_last
            if e_best > e_init or (GUARD[0] and (not math.isfinite(e_best))):
                for q, *_ in qs.values():
                    (q.v.zero_(), q.alpha.fill_(1.0), q.beta.fill_(1.0))
                e_best = e_init
            flips = []
            _st['phase'] = 'export'
            for path, (q, host, leaf, m) in qs.items():
                gq = q.export()
                s0 = inits[path]
                flips.append(float((gq.q.detach().cpu() != s0.q.detach().cpu()).float().mean()))
                if exports is not None:
                    exports[path] = gq
                lin = torch.nn.Linear(q.in_features, q.out_features, bias=q.bias is not None, device=dev, dtype=torch.bfloat16)
                lin.weight.data = gq.dequant().to(torch.bfloat16).to(dev).contiguous()
                if q.bias is not None:
                    lin.bias.data = q.bias.data
                lin.weight.requires_grad_(False)
                setattr(host, leaf, lin)
            phase_export = phase_mark()
            _st['exported'] = li
            _st['phase'] = 'output activations'
            student_in = run_(layer, student_in)
            teacher_in = targets
            _st['done'] = li
        phase_prop = phase_mark()
        if split_timing:
            log(f'AR_SPLIT layer {li + 1} targets {phase_targets - phase_start:.3f} prepare {phase_warm - phase_targets:.3f} iters {phase_opt - phase_warm:.3f} export {phase_export - phase_opt:.3f} propagate {phase_prop - phase_export:.3f}')
        out[li] = (e_init, e_best, it)
        if times is not None:
            times[li] = time.time() - t0
        log(f"autoround block {li + 1}/{len(layers)}: {it} iters{(f' ({t_it * 1000.0:.0f} ms each)' if t_it else '')}, probe error {e_init:.4f} -> {e_best:.4f}, codes changed {sum(flips) / max(len(flips), 1):.1%} ({time.time() - t0:.1f} s)")
        for path in qs:
            inits.pop(path, None)
        del qs, params, best_state, targets, norm2
        _st.clear()
        reuse = dev.type == 'cuda' and os.environ.get('SN56_AR_EXPERIMENT_REUSE_POOL') == '1'
        if not reuse or (li + 1) % 8 == 0 or li + 1 == len(layers):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _keep_start(li):
        nonlocal student_in, teacher_in
        layer = layers[li]
        prefix = f'model.layers.{li}.'
        targets, lost = (_st.get('targets') if _st.get('li') == li else None, False)
        if targets is None:
            try:
                with torch.no_grad():
                    targets = run_(layer, teacher_in)
            except Exception as e:
                lost = True
        with torch.no_grad():
            n_kept = 0
            for name, m in list(layer.named_modules()):
                path = prefix + name + '.weight'
                if isinstance(m, torch.nn.Linear) and path in inits:
                    gq = inits[path]
                    parent, leaf = name.rsplit('.', 1) if '.' in name else ('', name)
                    host = layer.get_submodule(parent) if parent else layer
                    if exports is not None:
                        exports[path] = gq
                    lin = torch.nn.Linear(m.in_features, m.out_features, bias=m.bias is not None, device=dev, dtype=torch.bfloat16)
                    lin.weight.data = gq.dequant().to(torch.bfloat16).to(dev).contiguous()
                    if m.bias is not None:
                        lin.bias.data = m.bias.data
                    lin.weight.requires_grad_(False)
                    setattr(host, leaf, lin)
                    n_kept += 1
            if not lost:
                try:
                    student_in = run_(layer, student_in)
                    teacher_in = targets
                except Exception as e:
                    lost = True
            targets = None
            if lost and li + 1 < len(layers):
                _st.clear()
                _rebuild(li + 1)
        for path in [k for k in inits if k.startswith(prefix)]:
            inits.pop(path, None)
        _st.clear()
        out[li] = (float('nan'), float('nan'), 0)

    def _restore(li):
        for host, leaf, m in _st.pop('orig', []):
            setattr(host, leaf, m)
        layers[li]._compiled_call_impl = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    n_failed, last_failed = (0, -9)
    for li in range(len(layers)):
        fast_env = {k: os.environ.get(k) for k in _SAFE_AR}
        cur[0] = li + 1
        for again in (False, True):
            try:
                _do_layer(li)
                break
            except Exception as e:
                if not GUARD[0]:
                    raise
                finished = li in (_st.get('done'), _st.get('exported'))
                moved = _st.get('done') == li
            if finished:
                out.setdefault(li, (float('nan'), float('nan'), 0))
                if not moved and li + 1 < len(layers):
                    _st.clear()
                    _rebuild(li + 1)
                for path in [k for k in inits if k.startswith(f'model.layers.{li}.')]:
                    inits.pop(path)
                _st.clear()
                break
            _restore(li)
            if torn[0]:
                _st.clear()
                _rebuild(li)
            if again:
                _keep_start(li)
            else:
                n_failed = n_failed + 1 if last_failed == li - 1 else 1
                last_failed = li
                plain_env(log)
        if n_failed == 1 and last_failed == li:
            for k, v in fast_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return out

def knobs():
    e = os.environ.get
    iters = int(e('SN56_AR_ITERS', '200'))
    return dict(iters=iters, lr=float(e('SN56_AR_LR')) if e('SN56_AR_LR') else None, batch=int(e('SN56_AR_BATCH', '8')), seq=int(e('SN56_AR_SEQ', '2048')), n_samples=int(e('SN56_AR_SAMPLES', '512')), clip=(float(e('SN56_AR_CLIP_MIN', '0.5')), float(e('SN56_AR_CLIP_MAX', '1.5'))))
