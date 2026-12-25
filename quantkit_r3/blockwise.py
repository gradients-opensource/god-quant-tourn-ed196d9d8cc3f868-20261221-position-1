import gc
import os
import time
import torch
import torch.nn.functional as F
from quantkit_r3.bf16 import bf16_round_ste
from quantkit_r3.qat import FusedLatentAdam, QLinear
BUCKET = 32

class _Stop(Exception):
    pass

@torch.no_grad()
def cache_inputs(model, samples, log=print):
    layers = model.model.layers
    store = []

    def catch(module, args, kwargs):
        store.append((args[0].detach(), {k: v for k, v in kwargs.items() if k != 'hidden_states'}))
        raise _Stop
    h = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    for ids in samples:
        try:
            model.model(input_ids=ids.to(model.device), use_cache=False)
        except _Stop:
            pass
    h.remove()
    return store

def _out(x):
    return x[0] if isinstance(x, (tuple, list)) else x

def _graphs_wanted(dev) -> bool:
    return dev.type == 'cuda' and os.environ.get('SN56_BLOCK_GRAPH', '0') == '1'

class _BlockGraphs:
    WARM = 3

    def __init__(self, dev, fused, opt):
        self.dev, self.fused, self.opt = (dev, fused, opt)
        self.seen, self.g = ({}, {})
        self.lr = torch.zeros((), device=dev)
        self.c1 = torch.zeros((), device=dev)
        self.c2 = torch.zeros((), device=dev)
        self.off, self.replays, self.captures, self.fail = (False, 0, 0, '')

    def saw(self, b, n):
        self.seen[b, n] = self.seen.get((b, n), 0) + 1

    def ready_for(self, b, n) -> bool:
        return not self.off and ((b, n) in self.g or self.seen.get((b, n), 0) >= self.WARM)

    def _scalars(self, lr_now, lrs_now, lrn_now):
        f = self.fused
        f.t += 1
        self.lr.fill_(lr_now)
        self.c1.fill_(1 - f.b1 ** f.t)
        self.c2.fill_(1 - f.b2 ** f.t)
        self.opt.param_groups[0]['lr'].fill_(lrs_now)
        self.opt.param_groups[1]['lr'].fill_(lrn_now)

    def run(self, b, rows_c, body, lr_now, lrs_now, lrn_now, qs, norm_params, masters):
        key = (b, len(rows_c))
        if key not in self.g:
            rows = torch.empty(len(rows_c), dtype=torch.long, device=self.dev)
            rows.copy_(rows_c)
            for q in qs.values():
                q.scale.grad, q.cached = (None, None)
            for p, w in zip(norm_params, masters):
                p.grad, w.grad = (None, None)
            t_before = self.fused.t
            try:
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                self._scalars(lr_now, lrs_now, lrn_now)
                with torch.cuda.graph(gr):
                    loss = body(b, rows, None, None, None, dev_scalars=(self.lr, self.c1, self.c2))
                self.g[key] = (gr, rows, loss)
                self.captures += 1
            except Exception as e:
                self.off, self.fail = (True, f'{type(e).__name__}: {e}'[:200])
                self.fused.t = t_before
                torch.cuda.synchronize()
                for q in qs.values():
                    q.scale.grad, q.cached = (None, None)
                for p, w in zip(norm_params, masters):
                    p.grad, w.grad = (None, None)
                self.opt.zero_grad(set_to_none=True)
                return None
            self.fused.t = t_before
        self._scalars(lr_now, lrs_now, lrn_now)
        gr, rows, loss = self.g[key]
        rows.copy_(rows_c.pin_memory(), non_blocking=True)
        gr.replay()
        self.replays += 1
        return loss.clone()

    def close(self, log):
        if log is not None:
            log(f'block-wise CUDA graphs: {self.captures} captured, {self.replays} replays' + (f'; OFF after {self.fail}' if self.fail else ''))
        self.g.clear()

def quantise_blocks(student, inits, samples, seconds_per_block: float, make=None, lr=0.0001, lr_scale=1e-05, batch=4, log=print, seed=0, after_layer=None, exports=None, latents=None, pair=None, freeform=None):
    layers = student.model.layers
    pr_, rank = pair if pair is not None else (None, 0)
    inplace = make is None and os.environ.get('SN56_BLOCK_INPLACE', '0') == '1' or pr_ is not None or freeform is not None
    make = make or QLinear
    clock_box = [None]
    if inplace:
        from quantkit_r3.inplace import Clock, InplaceLinear

        def make(lin, gq):
            dev_cuda = lin.weight.device.type == 'cuda'
            if freeform is not None:
                from quantkit_r3 import e8 as E8
                q = InplaceLinear(lin, gq, freeform['lo'], freeform['hi'], clock_box[0], col=getattr(gq, 'col', None), unit_bits=freeform['unit_bits'], use_compile=dev_cuda, latent=True)
                if E8.wanted(tuple(lin.weight.shape)):
                    q.lattice = 'e8'
                    q.requant()
                return q
            lo, hi = (-(1 << gq.bits - 1), (1 << gq.bits - 1) - 1)
            return InplaceLinear(lin, gq, lo, hi, clock_box[0], use_compile=dev_cuda)
    dev = next(layers.parameters()).device
    from quantkit_r3.mfu import Meter, attn_width, matmul_weights, trained_tokens
    meter = Meter('block-wise', dev)
    from quantkit_r3.prof import StepProfiler
    prof = StepProfiler('block-wise', (100, 106), log)
    a_w = attn_width(student.config)
    xs = cache_inputs(student, samples, log)
    order = sorted(range(len(xs)), key=lambda k: xs[k][0].shape[1])
    want = int(os.environ.get('SN56_BLOCK_TOKENS', '0'))
    max_steps = int(os.environ.get('SN56_BLOCK_STEPS', '0'))
    lr = float(os.environ.get('SN56_BLOCK_LR', lr))
    cl = os.environ.get('SN56_COMPILE_LAYERS', '1')
    comp = cl == 'force' or (cl == '1' and dev.type == 'cuda')
    cuts, k = ([], 0)
    while k < len(order):
        e = k + 1
        while e < len(order) and (e - k < BUCKET if not want else (e + 1 - k) * xs[order[e]][0].shape[1] <= 2 * want and e - k < 1024):
            e += 1
        cuts.append((k, e))
        k = e
    student_in, teacher_in, kws, masks = ([], [], [], [])
    for k, e in cuts:
        part = [xs[c][0] for c in order[k:e]]
        L = max((h.shape[1] for h in part))
        H = torch.zeros(len(part), L, part[0].shape[2], dtype=part[0].dtype, device=part[0].device)
        M = torch.zeros(len(part), L, dtype=torch.bool, device=part[0].device)
        for r, h in enumerate(part):
            H[r, :h.shape[1]] = h[0]
            M[r, :h.shape[1]] = True
        student_in.append(H)
        teacher_in.append(H)
        kws.append(xs[order[e - 1]][1])
        masks.append(M)
    lens = [M.sum(1).tolist() for M in masks]
    pad = 1 - sum(map(sum, lens)) / max(sum((M.numel() for M in masks)), 1)
    log(f"block-wise buckets: {len(masks)}, padding {pad:.1%}{(f', {want} tokens per step' if want else '')}")
    del xs
    run = lambda layer, H, kw: torch.cat([_out(layer(H[a:a + 8], **kw)) for a in range(0, H.shape[0], 8)])
    losses = {}
    g = torch.Generator().manual_seed(seed)
    for li in range(len(layers)):
        layer = layers[li]
        prefix = f'model.layers.{li}.'
        names = {n: prefix + n for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        n_layer = matmul_weights(layer, student.config)
        f_all = sum(trained_tokens(n_layer, a_w, 1, sum(lens, [])))
        with torch.no_grad():
            targets = [run(layer, h, kw) for h, kw in zip(teacher_in, kws)]
            norm2 = [(t.float().pow(2).mean(-1) * m).sum(1) / m.sum(1) for t, m in zip(targets, masks)]
        qs = {}
        if inplace:
            clock_box[0] = Clock(betas=(0.9, 0.95), accum=1, dev=dev)
            if pr_ is not None:
                clock_box[0].pair_with(pr_, rank, {}, seed=1234 + li)
        for n, full in names.items():
            path = full + '.weight'
            if path in inits:
                parent, leaf = n.rsplit('.', 1) if '.' in n else ('', n)
                mod = layer.get_submodule(parent) if parent else layer
                q = make(getattr(mod, leaf), inits[path])
                if isinstance(q, QLinear):
                    q.fq_compiled = dev.type == 'cuda'
                setattr(mod, leaf, q)
                qs[path] = q
        local_k = int(os.environ.get('SN56_BLOCK_LOCALSGD', '0')) if pr_ is not None else 0
        if pr_ is not None and (not local_k):
            for nx, (n, q) in enumerate(qs.items()):
                q.pair, q.rank, q.key, q.nx = (pr_, rank, n, 0)
        if comp:
            layer.compile(dynamic=True)
        for p in layer.parameters():
            p.requires_grad_(False)
        for q in qs.values():
            q.weight.requires_grad_(True)
            if not inplace:
                q.scale.requires_grad_(True)
        norm_params = [p for n, p in layer.named_parameters() if 'norm' in n]
        for p in norm_params:
            p.requires_grad_(True)
        masters = [p.detach().float().clone().requires_grad_(True) for p in norm_params]
        fused = None if inplace else FusedLatentAdam(list(qs.values()), (0.9, 0.95), dev.type == 'cuda')
        scales = [torch.zeros(1, device=dev, requires_grad=True)] if inplace else [q.scale for q in qs.values()]
        if _graphs_wanted(dev):
            opt = torch.optim.AdamW([{'params': scales, 'lr': torch.tensor(lr_scale, device=dev)}, {'params': masters, 'lr': torch.tensor(lr * 0.2, device=dev)}], betas=(0.9, 0.95), weight_decay=0.0, capturable=True)
        else:
            opt = torch.optim.AdamW([{'params': scales, 'lr': lr_scale}, {'params': masters, 'lr': lr * 0.2}], betas=(0.9, 0.95), weight_decay=0.0)
        if dev.type == 'cuda' and fused is not None:
            fused.warm()
        if inplace:
            clock_box[0].accum = 10 ** 9
        if comp:
            for b in sorted({0, len(student_in) - 1}):
                H, M = (student_in[b], masks[b])
                n_rows = max(batch, 1024 // H.shape[1]) if not want else want // H.shape[1]
                rows = torch.arange(max(1, min(H.shape[0], n_rows)), device=H.device)
                for q in qs.values():
                    q.begin_step()
                m = M[rows]
                e = (_out(layer(H[rows], **kws[b])).float() - targets[b][rows].float()).pow(2).mean(-1) * m
                (e.sum(1) / m.sum(1) / norm2[b][rows].clamp_min(1e-06)).mean().backward()
                for q in qs.values():
                    q.cached, q.scale.grad = (None, None)
                for p in norm_params:
                    p.grad = None
        if inplace:
            clock_box[0].accum = 1
            for q in qs.values():
                q.count = 0
                q.weight.grad = None
        t0, step, hist = (time.time(), 0, [])
        if pr_ is not None and getattr(pr_, 'lag', False):
            pr_.reset_lag()
        graph = _BlockGraphs(dev, fused, opt) if _graphs_wanted(dev) and (not inplace) else None
        tstep = [0]

        def body(b, rows, lr_now, lrs_now, lrn_now, dev_scalars=None):
            H, M = (student_in[b], masks[b])
            if inplace:
                tstep[0] += 1
                clock_box[0].start(tstep[0], lr_now, lrs_now, 1, 1.0)
            for q in qs.values():
                q.begin_step()
            m = M[rows]
            out = _out(layer(H[rows], **kws[b]))
            e = (out.float() - targets[b][rows].float()).pow(2).mean(-1) * m
            loss = (e.sum(1) / m.sum(1) / norm2[b][rows].clamp_min(1e-06)).mean()
            loss.backward()
            if inplace:
                clock_box[0].flush()
            else:
                n2 = torch.stack([q.cached.grad.norm(dtype=torch.float32) for q in qs.values()]).norm()
                fused.step(lr_now, (1.0 / (n2 + 1e-06)).clamp(max=1.0), dev_scalars=dev_scalars)
                for q in qs.values():
                    q.scale.grad.clamp_(-1000.0, 1000.0)
            with torch.no_grad():
                for p, w in zip(norm_params, masters):
                    if dev_scalars is None:
                        w.grad, p.grad = (None if p.grad is None else p.grad.float(), None)
                    elif p.grad is not None:
                        if w.grad is None:
                            w.grad = p.grad.float()
                        else:
                            w.grad.copy_(p.grad)
                        p.grad.zero_()
            if pr_ is not None and (not pr_.aborted) and (not local_k):
                for i, w in enumerate(masters):
                    if w.grad is None:
                        w.grad = torch.zeros_like(w)
                    pr_.avg_(('bn', li, tstep[0], i), rank, w.grad)
            if dev_scalars is None:
                for grp, v in zip(opt.param_groups, (lrs_now, lrn_now)):
                    if torch.is_tensor(grp['lr']):
                        grp['lr'].fill_(v)
                    else:
                        grp['lr'] = v
            opt.step()
            opt.zero_grad(set_to_none=dev_scalars is None)
            with torch.no_grad():
                for p, w in zip(norm_params, masters):
                    p.data.copy_(w.data)
                if not inplace:
                    for q in qs.values():
                        q.scale.clamp_(min=1e-07)
            return loss.detach()
        auto = os.environ.get('SN56_BLOCK_AUTO', '0') == '1'
        span = seconds_per_block * (float(os.environ.get('SN56_BLOCK_AUTO_CAP', '2.0')) if auto else 1.0)
        probe_every = int(os.environ.get('SN56_BLOCK_PROBE_STEPS', '100'))
        min_gain = float(os.environ.get('SN56_BLOCK_MIN_GAIN', '0.01'))
        min_steps = int(os.environ.get('SN56_BLOCK_MIN_STEPS', '200'))
        anneal = float(os.environ.get('SN56_BLOCK_ANNEAL', '0.15'))
        probe_prev, stalled = (None, False)
        pb = 0 if student_in else None
        while True:
            el = time.time() - t0
            own = max(el / span, step / max_steps if max_steps else 0.0)
            if auto and (not stalled) and (step >= min_steps) and (step % probe_every == 0) and (pb is not None):
                with torch.no_grad():
                    rows_p = torch.arange(min(8, student_in[pb].shape[0]), device=student_in[pb].device)
                    o = _out(layer(student_in[pb][rows_p], **kws[pb])).float()
                    mp_ = masks[pb][rows_p]
                    ep = float(((o - targets[pb][rows_p].float()).pow(2).mean(-1) * mp_).sum() / mp_.sum() / norm2[pb][rows_p].mean().clamp_min(1e-06))
                if probe_prev is not None and probe_prev - ep < min_gain * probe_prev:
                    stalled = True
                    span = el * (1.0 + anneal) if el * (1.0 + anneal) < span else span
                    log(f'block {li + 1}: stalled at step {step} ({el:.0f} s, probe error {ep:.5f}): annealing, ends at {span:.0f} s')
                probe_prev = ep
                own = max(el / span, step / max_steps if max_steps else 0.0)
            if pr_ is not None:
                v = pr_.value(('blk', li, step), rank, own)
                if v is None:
                    if rank != 0:
                        break
                    log(f'block {li + 1}: second GPU gone, block-wise goes on ALONE')
                    pr_ = None
                    for q in qs.values():
                        q.pair = None
                    clock_box[0].gen = None
                else:
                    own = v
            if own >= 1.0:
                break
            b = int(torch.randint(0, len(student_in), (1,), generator=g))
            H = student_in[b]
            n_rows = max(batch, 1024 // H.shape[1]) if not want else want // H.shape[1]
            rows_c = torch.randperm(H.shape[0], generator=g)[:max(1, min(H.shape[0], n_rows))]
            meter.add(3 * sum(trained_tokens(n_layer, a_w, 1, [lens[b][r] for r in rows_c.tolist()])))
            lr_f = max(0.02, 1 - own)
            res = graph.run(b, rows_c, body, lr * lr_f, lr_scale * lr_f, lr * 0.2 * lr_f, qs, norm_params, masters) if graph is not None and graph.ready_for(b, len(rows_c)) else None
            if res is not None:
                hist.append(res)
            else:
                rows = (rows_c.pin_memory() if H.is_cuda else rows_c).to(H.device, non_blocking=True)
                hist.append(body(b, rows, lr * lr_f, lr_scale * lr_f, lr * 0.2 * lr_f))
                if graph is not None:
                    graph.saw(b, len(rows_c))
            step += 1
            if local_k and pr_ is not None and (step % local_k == 0):
                if inplace:
                    clock_box[0].flush()
                from quantkit_r3.ddp import average_block_state
                if not average_block_state(pr_, rank, qs, masters, norm_params, opt, ('lsgd', li, step)):
                    pr_ = None
            if li == 1:
                prof.step(step)
        if graph is not None:
            graph.close(log if li == 0 else None)
        if local_k and pr_ is not None and step % local_k:
            if inplace:
                clock_box[0].flush()
            from quantkit_r3.ddp import average_block_state
            if not average_block_state(pr_, rank, qs, masters, norm_params, opt, ('lsgd', li, step, 'end')):
                pr_ = None
        if exports is not None:
            for path, q in qs.items():
                if freeform is not None:
                    from quantkit_r3.rdq import RDExport
                    gq = RDExport(q.levels().cpu(), q.scale.detach().to(torch.bfloat16).cpu(), None if q.col.numel() == 1 else q.col.detach().cpu())
                else:
                    gq = q.export()
                exports[path] = gq
                if latents is not None:
                    latents[path] = q.weight.detach().to(torch.bfloat16).cpu()
                mod_path = path[:-len('.weight')][len(prefix):]
                parent, leaf = mod_path.rsplit('.', 1) if '.' in mod_path else ('', mod_path)
                host = layer.get_submodule(parent) if parent else layer
                lin = torch.nn.Linear(q.in_features, q.out_features, bias=q.bias is not None, device=q.weight.device, dtype=torch.bfloat16)
                lin.weight.data = gq.dequant().to(torch.bfloat16).to(q.weight.device).contiguous()
                if q.bias is not None:
                    lin.bias.data = q.bias.data
                setattr(host, leaf, lin)
                if inplace:
                    q.free()
        with torch.no_grad():
            student_in = [run(layer, h, kw) for h, kw in zip(student_in, kws)]
            errs = [((o.float() - t.float()).pow(2).mean(-1) * mk).sum(1) / mk.sum(1) / n2.clamp_min(1e-06) for o, t, mk, n2 in zip(student_in, targets, masks, norm2)]
            full = float(torch.cat(errs).mean())
            teacher_in = targets
        meter.add(2 * f_all)
        losses[li] = (float(torch.stack(hist[-20:]).mean()) if hist else float('nan'), step, full)
        log(f'block {li + 1}/{len(layers)}: {step} steps, relative error {losses[li][0]:.4f}, on all samples {full:.4f} ({time.time() - t0:.0f} s) {meter.text()}')
        if after_layer is not None:
            after_layer(li, qs)
        opt.state.clear()
        opt.param_groups.clear()
        for path in list(qs):
            inits.pop(path, None)
        del opt, fused, scales, masters, qs, norm_params, targets
        q = lin = out = e = loss = H = M = gq = mod = host = None
        for pr in layer.parameters():
            pr.requires_grad_(False)
            pr.grad = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    meter.done(log)
    return losses

class ScaleLinear(torch.nn.Module):
    trains_latent = False

    def __init__(self, lin: torch.nn.Linear, gq, device=None):
        super().__init__()
        dev = device if device is not None else lin.weight.device
        o, i = gq.q.shape
        self.out_features, self.in_features = (o, i)
        self.col = None if getattr(gq, 'col', None) is None else gq.col.to(dev).float()
        self.register_buffer('q', gq.q.to(dev).to(torch.int8))
        z = gq.zero if gq.zero is not None else torch.zeros_like(gq.scale)
        self.register_buffer('zero', z.to(dev).float())
        self.scale = torch.nn.Parameter(gq.scale.to(dev).float().view(o, -1).contiguous())
        self.bias = lin.bias
        self.group = gq.group_size
        self.weight = None
        self.cached = None

    def _w(self):
        o, i = self.q.shape
        sb = bf16_round_ste(self.scale)
        w = ((self.q.float().view(o, -1, self.group) - self.zero.unsqueeze(-1)) * sb.unsqueeze(-1)).view(o, i)
        return (w if self.col is None else w * self.col).to(torch.bfloat16)

    @torch.no_grad()
    def begin_step(self):
        self.cached = self._w().requires_grad_(True)

    @torch.no_grad()
    def end_step(self):
        g, self.cached = (self.cached.grad, None)
        if g is None:
            return
        o, i = self.q.shape
        lv = self.q.float().view(o, -1, self.group) - self.zero.unsqueeze(-1)
        if self.col is not None:
            g = g.float() * self.col
        self.scale.grad = (g.float().view(o, -1, self.group) * lv).sum(-1)

    def quantised_weight(self):
        return self.cached if self.cached is not None else self._w()

    def forward(self, x):
        return torch.nn.functional.linear(x, self.quantised_weight(), None if self.bias is None else self.bias.to(x.dtype))

    def levels(self):
        return self.q

    @torch.no_grad()
    def export(self):
        from quantkit_r3.quant import GroupQuant
        return GroupQuant(self.q.cpu(), self.scale.to(torch.bfloat16).cpu(), self.zero.to(torch.int8).cpu(), 8, self.group)

def wrap_scales(model, exports: dict, device=None) -> dict[str, 'ScaleLinear']:
    mods = dict(model.named_modules())
    out = {}
    for name, gq in exports.items():
        path = name[:-len('.weight')]
        parent, leaf = path.rsplit('.', 1)
        lin = mods[path]
        q = ScaleLinear(lin, gq, device)
        setattr(mods[parent], leaf, q)
        out[name] = q
    return out
