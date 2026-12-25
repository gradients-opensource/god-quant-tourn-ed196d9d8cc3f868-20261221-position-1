"""Block-wise quantisation-aware training for large models: one decoder layer at a time, small memory.

For layer i: a student copy (quantised, trainable latents and scales) is trained to reproduce the bf16 layer's output on
cached hidden states. The student's input is the quantised prefix's output, the target is the bf16 layer's output on
the bf16 prefix's hidden states, so later layers learn to compensate earlier ones' error. Memory: two layers, their
hidden caches and one optimiser state."""

import gc
import os
import time

import torch
import torch.nn.functional as F

from quantkit_c72.qat import FusedLatentAdam, QLinear

BUCKET = 32  # samples per padded bucket


class _Stop(Exception):
    pass


@torch.no_grad()
def cache_inputs(model, samples, log=print):
    """Hidden states entering layer 0 and the kwargs every layer gets (position embeddings, masks), per sample."""
    layers = model.model.layers
    store = []

    def catch(module, args, kwargs):
        store.append((args[0].detach(), {k: v for k, v in kwargs.items() if k != "hidden_states"}))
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
    """SN56_BLOCK_GRAPH=1 (off by default until timed on a GPU): one CUDA graph per bucket shape and block."""
    return dev.type == "cuda" and os.environ.get("SN56_BLOCK_GRAPH", "0") == "1"


class _BlockGraphs:
    """CUDA graphs of a block's training step, one per (bucket, rows) shape: the block-wise stage is host-bound (many
    small steps, ~12-21% MFU on an H100), and a replay launches the whole step at once.

    A shape is captured after WARM eager steps on it (lazy state: autotuned kernels, AdamW's device state, gradient
    buffers). Replays read the rows and every changing scalar (learning rates, Adam bias corrections) from static
    device buffers filled before each replay; the step counter of the fused latent Adam advances on the host. Any
    failure while capturing turns graphs off for the rest of the block (eager steps, logged once)."""

    WARM = 3

    def __init__(self, dev, fused, opt):
        self.dev, self.fused, self.opt = dev, fused, opt
        self.seen, self.g = {}, {}
        self.lr = torch.zeros((), device=dev)
        self.c1 = torch.zeros((), device=dev)
        self.c2 = torch.zeros((), device=dev)
        self.off, self.replays, self.captures, self.fail = False, 0, 0, ""

    def saw(self, b, n):
        self.seen[(b, n)] = self.seen.get((b, n), 0) + 1

    def ready_for(self, b, n) -> bool:
        return not self.off and ((b, n) in self.g or self.seen.get((b, n), 0) >= self.WARM)

    def _scalars(self, lr_now, lrs_now, lrn_now):
        f = self.fused
        f.t += 1
        self.lr.fill_(lr_now)
        self.c1.fill_(1 - f.b1**f.t)
        self.c2.fill_(1 - f.b2**f.t)
        self.opt.param_groups[0]["lr"].fill_(lrs_now)
        self.opt.param_groups[1]["lr"].fill_(lrn_now)

    def run(self, b, rows_c, body, lr_now, lrs_now, lrn_now, qs, norm_params, masters):
        """Replay (capturing first if needed) bucket b's step; None when graphs went off (the caller steps eagerly)."""
        key = (b, len(rows_c))
        if key not in self.g:
            rows = torch.empty(len(rows_c), dtype=torch.long, device=self.dev)
            rows.copy_(rows_c)
            # Every graph owns its gradient buffers (own memory pool too: replays come in any bucket order, and graphs
            # sharing a pool are only safe when replayed in capture order).
            for q in qs.values():
                q.scale.grad, q.cached = None, None
            for p, w in zip(norm_params, masters):
                p.grad, w.grad = None, None
            t_before = self.fused.t
            try:
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                self._scalars(lr_now, lrs_now, lrn_now)
                with torch.cuda.graph(gr):
                    loss = body(b, rows, None, None, None, dev_scalars=(self.lr, self.c1, self.c2))
                self.g[key] = (gr, rows, loss)
                self.captures += 1
            except Exception as e:  # noqa: BLE001 - eager steps are always valid
                self.off, self.fail = True, f"{type(e).__name__}: {e}"[:200]
                self.fused.t = t_before
                torch.cuda.synchronize()
                for q in qs.values():
                    q.scale.grad, q.cached = None, None
                for p, w in zip(norm_params, masters):
                    p.grad, w.grad = None, None
                self.opt.zero_grad(set_to_none=True)
                return None
            # capture records the work without running it: this step's update happens in the replay below
            self.fused.t = t_before
        self._scalars(lr_now, lrs_now, lrn_now)
        gr, rows, loss = self.g[key]
        rows.copy_(rows_c.pin_memory(), non_blocking=True)
        gr.replay()
        self.replays += 1
        return loss.clone()

    def close(self, log):
        if log is not None:
            log(f"block-wise CUDA graphs: {self.captures} captured, {self.replays} replays" + (f"; OFF after {self.fail}" if self.fail else ""))
        self.g.clear()


def quantise_blocks(student, inits, samples, seconds_per_block: float, make=None, lr=1e-4, lr_scale=1e-5, batch=4, log=print, seed=0,
                    after_layer=None, exports=None, latents=None, pair=None, freeform=None):
    """Train every decoder layer in turn. inits: {param name: GroupQuant} for the layer's Linears; make(linear, gq) ->
    QLinear (default). Returns {layer index: final loss}. The student model ends with every trained layer in place
    (QLinear.quantised_weight()), other parameters untouched."""
    layers = student.model.layers
    # SN56_BLOCK_INPLACE=1 (fixed track, default layers only): the block's Linears are in-place layers (quantkit_c72.inplace:
    # int16 latent, bf16 first and uint8 log second moments, the Triton update inside backward, weights stored directly)
    # instead of QLinear + FusedLatentAdam (float32 latent and moments, a separate fake-quantisation pass). H100, 8B,
    # ~1k-token steps: the fused Adam streamed ~6 GB per step (1.88 of 8.2 ms) and fake quantisation took 0.44 ms more.
    # pair=(quantkit_c72.ddp.DistPair, rank): two processes train every block together (in-place layers only): each draws its
    # rows from its own samples, every layer's gradient and the norms' gradients are averaged, replica 0's clock decides
    # each block's end and learning-rate schedule, so both end every block bit-identical.
    pr_, rank = pair if pair is not None else (None, 0)
    # freeform: in-place freeform layers (dict: lo, hi, unit_bits; per tensor the init's column steps, the latent start and
    # E8 when quantkit_c72.e8.wanted): the freeform track's block-wise stage on the same lean layers. Exports are RDExports.
    inplace = (make is None and os.environ.get("SN56_BLOCK_INPLACE", "0") == "1") or pr_ is not None or freeform is not None
    make = make or QLinear
    clock_box = [None]
    if inplace:
        from quantkit_c72.inplace import Clock, InplaceLinear

        def make(lin, gq):  # noqa: F811
            dev_cuda = lin.weight.device.type == "cuda"
            if freeform is not None:
                from quantkit_c72 import e8 as E8

                q = InplaceLinear(lin, gq, freeform["lo"], freeform["hi"], clock_box[0], col=getattr(gq, "col", None),
                                  unit_bits=freeform["unit_bits"], use_compile=dev_cuda, latent=True)
                if E8.wanted(tuple(lin.weight.shape)):
                    q.lattice = "e8"
                    q.requant()
                return q
            lo, hi = -(1 << (gq.bits - 1)), (1 << (gq.bits - 1)) - 1
            return InplaceLinear(lin, gq, lo, hi, clock_box[0], use_compile=dev_cuda)
    dev = next(layers.parameters()).device
    from quantkit_c72.mfu import Meter, attn_width, matmul_weights, trained_tokens

    meter = Meter("block-wise", dev)
    from quantkit_c72.prof import StepProfiler

    prof = StepProfiler("block-wise", (100, 106), log)
    a_w = attn_width(student.config)
    xs = cache_inputs(student, samples, log)          # bf16 prefix = quantised prefix before layer 0
    # Padded buckets of similar length (right padding, causal attention: padding never reaches a real position).
    order = sorted(range(len(xs)), key=lambda k: xs[k][0].shape[1])
    # SN56_BLOCK_TOKENS: real tokens per step (0: the original rule, max(batch, 1024 // length) rows, ~1k tokens). A step
    # of one layer on ~1k tokens costs ~1.4 ms of matmul against ~3-4 ms of per-step weight traffic (fake quantisation,
    # Adam) and launches, so it ran at ~10% MFU on a 7B; ~8k tokens per step amortise that (dev/cost_model.py).
    want = int(os.environ.get("SN56_BLOCK_TOKENS", "0"))
    max_steps = int(os.environ.get("SN56_BLOCK_STEPS", "0"))  # experiments: a step budget per block instead of time
    # SN56_BLOCK_LR: latent learning rate (norms get 0.2x). CPU study (dev/block_tokens_study.py, Qwen2.5-0.5B, finance
    # data, blocks 1-2, error on all samples; seeds agree within 0.0003): ~1k-token steps lr 1e-4 (the default) 0.0352,
    # 2e-4 0.0308, 3e-4 0.0298, 4e-4 0.0294, 6e-4 0.0301; 4096-token steps at equal estimated GPU time: lr 3e-4 0.0320,
    # 5e-4 0.0315, 7e-4 0.0321. The default stays until a GPU run confirms on the final r.
    lr = float(os.environ.get("SN56_BLOCK_LR", lr))
    # Compile each layer while it trains: on CUDA when SN56_COMPILE_LAYERS (default on); "force" also on CPU (tests).
    cl = os.environ.get("SN56_COMPILE_LAYERS", "1")
    comp = cl == "force" or (cl == "1" and dev.type == "cuda")
    # Buckets: 32 samples each, or with a token target about twice the target in padded tokens, so a step still draws a
    # random subset of its bucket.
    cuts, k = [], 0
    while k < len(order):
        e = k + 1
        while e < len(order) and (e - k < BUCKET if not want else (e + 1 - k) * xs[order[e]][0].shape[1] <= 2 * want and e - k < 1024):
            e += 1
        cuts.append((k, e))
        k = e
    student_in, teacher_in, kws, masks = [], [], [], []
    for k, e in cuts:
        part = [xs[c][0] for c in order[k:e]]
        L = max(h.shape[1] for h in part)
        H = torch.zeros(len(part), L, part[0].shape[2], dtype=part[0].dtype, device=part[0].device)
        M = torch.zeros(len(part), L, dtype=torch.bool, device=part[0].device)
        for r, h in enumerate(part):
            H[r, : h.shape[1]] = h[0]
            M[r, : h.shape[1]] = True
        student_in.append(H)
        teacher_in.append(H)
        kws.append(xs[order[e - 1]][1])  # the longest sample's position embeddings
        masks.append(M)
    lens = [M.sum(1).tolist() for M in masks]  # real tokens per row of each bucket (one sync per bucket, here only)
    pad = 1 - sum(map(sum, lens)) / max(sum(M.numel() for M in masks), 1)
    log(f"block-wise buckets: {len(masks)}, padding {pad:.1%}{f', {want} tokens per step' if want else ''}")
    del xs
    run = lambda layer, H, kw: torch.cat([_out(layer(H[a : a + 8], **kw)) for a in range(0, H.shape[0], 8)])
    losses = {}
    g = torch.Generator().manual_seed(seed)
    for li in range(len(layers)):
        layer = layers[li]
        prefix = f"model.layers.{li}."
        names = {n: prefix + n for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        n_layer = matmul_weights(layer, student.config)
        f_all = sum(trained_tokens(n_layer, a_w, 1, sum(lens, [])))  # one forward of the layer over every sample
        with torch.no_grad():
            targets = [run(layer, h, kw) for h, kw in zip(teacher_in, kws)]
            norm2 = [(t.float().pow(2).mean(-1) * m).sum(1) / m.sum(1) for t, m in zip(targets, masks)]  # per sample
        qs = {}
        if inplace:
            clock_box[0] = Clock(betas=(0.9, 0.95), accum=1, dev=dev)
            if pr_ is not None:
                clock_box[0].pair_with(pr_, rank, {}, seed=1234 + li)  # the dither's shared generator; layers below
        for n, full in names.items():
            path = full + ".weight"
            if path in inits:
                parent, leaf = n.rsplit(".", 1) if "." in n else ("", n)
                mod = layer.get_submodule(parent) if parent else layer
                q = make(getattr(mod, leaf), inits[path])
                if isinstance(q, QLinear):  # fused fake-quantisation (bit-identical to eager): ~8 float32 passes less per step
                    q.fq_compiled = dev.type == "cuda"
                setattr(mod, leaf, q)
                qs[path] = q
        # SN56_BLOCK_LOCALSGD=K > 0 (pair mode): no per-step exchange (each rank keeps a single GPU's step rate); the
        # whole block state is averaged every K steps and at the block's end (ddp.average_block_state).
        local_k = int(os.environ.get("SN56_BLOCK_LOCALSGD", "0")) if pr_ is not None else 0
        if pr_ is not None and not local_k:
            for nx, (n, q) in enumerate(qs.items()):
                q.pair, q.rank, q.key, q.nx = pr_, rank, n, 0
        if comp:  # fused norms/rotary/SiLU; one set of graphs serves every layer (same shapes)
            layer.compile(dynamic=True)
        for p in layer.parameters():
            p.requires_grad_(False)
        for q in qs.values():
            q.weight.requires_grad_(True)
            if not inplace:
                q.scale.requires_grad_(True)
        norm_params = [p for n, p in layer.named_parameters() if "norm" in n]
        for p in norm_params:
            p.requires_grad_(True)
        masters = [p.detach().float().clone().requires_grad_(True) for p in norm_params]  # bf16 cannot hold the small updates
        fused = None if inplace else FusedLatentAdam(list(qs.values()), (0.9, 0.95), dev.type == "cuda")
        scales = [torch.zeros(1, device=dev, requires_grad=True)] if inplace else [q.scale for q in qs.values()]  # in place: steps train in the kernel
        if _graphs_wanted(dev):  # CUDA graphs: optimiser state, step counts and learning rates on the device
            opt = torch.optim.AdamW([{"params": scales, "lr": torch.tensor(lr_scale, device=dev)}, {"params": masters, "lr": torch.tensor(lr * 0.2, device=dev)}],
                                    betas=(0.9, 0.95), weight_decay=0.0, capturable=True)
        else:
            opt = torch.optim.AdamW([{"params": scales, "lr": lr_scale}, {"params": masters, "lr": lr * 0.2}], betas=(0.9, 0.95), weight_decay=0.0)
        if dev.type == "cuda" and fused is not None:
            fused.warm()  # the statically compiled update, built outside the timed loop
        if inplace:
            clock_box[0].accum = 10**9  # the untimed compile warm-up below must not update the weights
        if comp:  # compile (or re-check guards) outside the block's time budget: forward + backward, no update
            for b in sorted({0, len(student_in) - 1}):
                H, M = student_in[b], masks[b]
                n_rows = max(batch, 1024 // H.shape[1]) if not want else want // H.shape[1]
                rows = torch.arange(max(1, min(H.shape[0], n_rows)), device=H.device)
                for q in qs.values():
                    q.begin_step()
                m = M[rows]
                e = (_out(layer(H[rows], **kws[b])).float() - targets[b][rows].float()).pow(2).mean(-1) * m
                (e.sum(1) / m.sum(1) / norm2[b][rows].clamp_min(1e-6)).mean().backward()
                for q in qs.values():
                    q.cached, q.scale.grad = None, None
                for p in norm_params:
                    p.grad = None
        if inplace:
            clock_box[0].accum = 1
            for q in qs.values():
                q.count = 0
                q.weight.grad = None
        t0, step, hist = time.time(), 0, []
        if pr_ is not None and getattr(pr_, "lag", False):
            pr_.reset_lag()  # the previous block's last progress value must not end this block
        graph = _BlockGraphs(dev, fused, opt) if _graphs_wanted(dev) and not inplace else None
        tstep = [0]

        def body(b, rows, lr_now, lrs_now, lrn_now, dev_scalars=None):
            """One step on bucket b's rows: forward, loss, backward, latent update, step/norm update (eager or captured)."""
            H, M = student_in[b], masks[b]
            if inplace:  # rates for the in-kernel updates (lagged clip at 1: the QLinear path clips this step's norm at 1)
                tstep[0] += 1
                clock_box[0].start(tstep[0], lr_now, lrs_now, 1, 1.0)
            for q in qs.values():
                q.begin_step()
            m = M[rows]
            out = _out(layer(H[rows], **kws[b]))
            e = (out.float() - targets[b][rows].float()).pow(2).mean(-1) * m
            loss = (e.sum(1) / m.sum(1) / norm2[b][rows].clamp_min(1e-6)).mean()
            loss.backward()
            if inplace:
                clock_box[0].flush()  # the last layer's deferred update (overlap mode), a no-op otherwise
            else:
                n2 = torch.stack([q.cached.grad.norm(dtype=torch.float32) for q in qs.values()]).norm()
                fused.step(lr_now, (1.0 / (n2 + 1e-6)).clamp(max=1.0), dev_scalars=dev_scalars)
                for q in qs.values():
                    q.scale.grad.clamp_(-1e3, 1e3)
            with torch.no_grad():
                for p, w in zip(norm_params, masters):
                    if dev_scalars is None:
                        w.grad, p.grad = (None if p.grad is None else p.grad.float()), None
                    elif p.grad is not None:  # captured: static gradient buffers (this graph's own), zeroed instead of dropped
                        if w.grad is None:
                            w.grad = p.grad.float()
                        else:
                            w.grad.copy_(p.grad)
                        p.grad.zero_()
            if pr_ is not None and not pr_.aborted and not local_k:
                for i, w in enumerate(masters):
                    if w.grad is None:
                        w.grad = torch.zeros_like(w)
                    pr_.avg_(("bn", li, tstep[0], i), rank, w.grad)
            if dev_scalars is None:  # eager step: tensor lrs (capturable optimiser, graphs on) are filled, not replaced
                for grp, v in zip(opt.param_groups, (lrs_now, lrn_now)):
                    if torch.is_tensor(grp["lr"]):
                        grp["lr"].fill_(v)
                    else:
                        grp["lr"] = v
            opt.step()
            opt.zero_grad(set_to_none=dev_scalars is None)
            with torch.no_grad():
                for p, w in zip(norm_params, masters):
                    p.data.copy_(w.data)
                if not inplace:
                    for q in qs.values():
                        q.scale.clamp_(min=1e-7)
            return loss.detach()

        # SN56_BLOCK_AUTO=1 (plan C2a-3): the block may run up to SN56_BLOCK_AUTO_CAP x seconds_per_block; every
        # SN56_BLOCK_PROBE_STEPS steps its relative error on a fixed probe set is measured, and once it fell by less than
        # SN56_BLOCK_MIN_GAIN since the previous probe (after SN56_BLOCK_MIN_STEPS steps) the block anneals: it ends after
        # another SN56_BLOCK_ANNEAL x the time spent so far, its schedule compressed to end there. The time a block does
        # not use goes to the stages after it (e2e takes whatever is left).
        auto = os.environ.get("SN56_BLOCK_AUTO", "0") == "1"  # pair mode: rank 0's progress value decides for both
        span = seconds_per_block * (float(os.environ.get("SN56_BLOCK_AUTO_CAP", "2.0")) if auto else 1.0)
        probe_every = int(os.environ.get("SN56_BLOCK_PROBE_STEPS", "100"))
        min_gain = float(os.environ.get("SN56_BLOCK_MIN_GAIN", "0.01"))
        min_steps = int(os.environ.get("SN56_BLOCK_MIN_STEPS", "200"))
        anneal = float(os.environ.get("SN56_BLOCK_ANNEAL", "0.15"))
        probe_prev, stalled = None, False
        pb = 0 if student_in else None  # probe: the first bucket's first rows (fixed for the whole block)
        while True:
            el = time.time() - t0
            own = max(el / span, step / max_steps if max_steps else 0.0)
            if auto and not stalled and step >= min_steps and step % probe_every == 0 and pb is not None:
                with torch.no_grad():
                    rows_p = torch.arange(min(8, student_in[pb].shape[0]), device=student_in[pb].device)
                    o = _out(layer(student_in[pb][rows_p], **kws[pb])).float()
                    mp_ = masks[pb][rows_p]
                    ep = float(((o - targets[pb][rows_p].float()).pow(2).mean(-1) * mp_).sum() / mp_.sum()
                               / norm2[pb][rows_p].mean().clamp_min(1e-6))
                if probe_prev is not None and (probe_prev - ep) < min_gain * probe_prev:
                    stalled = True
                    span = el * (1.0 + anneal) if el * (1.0 + anneal) < span else span
                    log(f"block {li + 1}: stalled at step {step} ({el:.0f} s, probe error {ep:.5f}): annealing, ends at {span:.0f} s")
                probe_prev = ep
                own = max(el / span, step / max_steps if max_steps else 0.0)
            if pr_ is not None:
                v = pr_.value(("blk", li, step), rank, own)
                if v is None:  # the other replica is gone: rank 0 goes on alone, rank 1 stops
                    if rank != 0:
                        break
                    log(f"block {li + 1}: second GPU gone, block-wise goes on ALONE")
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
            rows_c = torch.randperm(H.shape[0], generator=g)[: max(1, min(H.shape[0], n_rows))]
            meter.add(3 * sum(trained_tokens(n_layer, a_w, 1, [lens[b][r] for r in rows_c.tolist()])))
            lr_f = max(0.02, 1 - own)
            res = graph.run(b, rows_c, body, lr * lr_f, lr_scale * lr_f, lr * 0.2 * lr_f, qs, norm_params, masters) \
                if graph is not None and graph.ready_for(b, len(rows_c)) else None
            if res is not None:
                hist.append(res)
            else:
                # Pinned + asynchronous: a plain copy of the row indices was a stream sync every step (host-bound stage).
                rows = (rows_c.pin_memory() if H.is_cuda else rows_c).to(H.device, non_blocking=True)
                hist.append(body(b, rows, lr * lr_f, lr_scale * lr_f, lr * 0.2 * lr_f))
                if graph is not None:
                    graph.saw(b, len(rows_c))
            step += 1
            if local_k and pr_ is not None and step % local_k == 0:
                if inplace:
                    clock_box[0].flush()
                from quantkit_c72.ddp import average_block_state

                if not average_block_state(pr_, rank, qs, masters, norm_params, opt, ("lsgd", li, step)):
                    pr_ = None
            if li == 1:  # the second block: warm, representative
                prof.step(step)
        if graph is not None:
            graph.close(log if li == 0 else None)
        if local_k and pr_ is not None and step % local_k:  # end the block identical on both ranks
            if inplace:
                clock_box[0].flush()
            from quantkit_c72.ddp import average_block_state

            if not average_block_state(pr_, rank, qs, masters, norm_params, opt, ("lsgd", li, step, "end")):
                pr_ = None
        if exports is not None:  # keep only integers and bf16 dequantised weights, free the latents
            for path, q in qs.items():
                if freeform is not None:  # levels, row steps and column steps, as the freeform hand-off expects
                    from quantkit_c72.rdq import RDExport

                    gq = RDExport(q.levels().cpu(), q.scale.detach().to(torch.bfloat16).cpu(), None if q.col.numel() == 1 else q.col.detach().cpu())
                else:
                    gq = q.export()
                exports[path] = gq
                if latents is not None:  # the unrounded weights, for a later stage that keeps training them
                    latents[path] = q.weight.detach().to(torch.bfloat16).cpu()
                mod_path = path[: -len(".weight")][len(prefix):]
                parent, leaf = mod_path.rsplit(".", 1) if "." in mod_path else ("", mod_path)
                host = layer.get_submodule(parent) if parent else layer
                lin = torch.nn.Linear(q.in_features, q.out_features, bias=q.bias is not None, device=q.weight.device, dtype=torch.bfloat16)
                lin.weight.data = gq.dequant().to(torch.bfloat16).to(q.weight.device).contiguous()
                if q.bias is not None:
                    lin.bias.data = q.bias.data
                setattr(host, leaf, lin)
                if inplace:
                    q.free()  # its gradient hook keeps an in-place layer reachable: drop its tensors explicitly
        with torch.no_grad():
            student_in = [run(layer, h, kw) for h, kw in zip(student_in, kws)]
            # This block's relative error over every sample (the propagated outputs are the trained block's): one number
            # per block that does not depend on the step size or on which batches came last.
            errs = [((o.float() - t.float()).pow(2).mean(-1) * mk).sum(1) / mk.sum(1) / n2.clamp_min(1e-6)
                    for o, t, mk, n2 in zip(student_in, targets, masks, norm2)]
            full = float(torch.cat(errs).mean())
            teacher_in = targets
        meter.add(2 * f_all)  # the teacher targets and the propagation of the student's inputs to the next block
        losses[li] = (float(torch.stack(hist[-20:]).mean()) if hist else float('nan'), step, full)
        log(f"block {li + 1}/{len(layers)}: {step} steps, relative error {losses[li][0]:.4f}, on all samples {full:.4f} "
            f"({time.time() - t0:.0f} s) {meter.text()}")
        if after_layer is not None:
            after_layer(li, qs)
        # The optimiser sits in reference cycles and would keep this block's float32 latents alive (0.9 GB per 8B block).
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
    """A quantised Linear with frozen integer levels and zero points and a trainable scale: weight = (q - z) * s."""

    trains_latent = False

    def __init__(self, lin: torch.nn.Linear, gq, device=None):
        super().__init__()
        dev = device if device is not None else lin.weight.device  # a freed in-place layer's weight is on the CPU
        o, i = gq.q.shape
        self.out_features, self.in_features = o, i
        self.col = None if getattr(gq, "col", None) is None else gq.col.to(dev).float()
        self.register_buffer("q", gq.q.to(dev).to(torch.int8))
        z = gq.zero if gq.zero is not None else torch.zeros_like(gq.scale)
        self.register_buffer("zero", z.to(dev).float())
        self.scale = torch.nn.Parameter(gq.scale.to(dev).float().view(o, -1).contiguous())
        self.bias = lin.bias
        self.group = gq.group_size
        self.weight = None
        self.cached = None

    def _w(self):
        o, i = self.q.shape
        sb = self.scale.to(torch.bfloat16).float()
        w = ((self.q.float().view(o, -1, self.group) - self.zero.unsqueeze(-1)) * sb.unsqueeze(-1)).view(o, i)
        return (w if self.col is None else w * self.col).to(torch.bfloat16)

    @torch.no_grad()
    def begin_step(self):
        self.cached = self._w().requires_grad_(True)

    @torch.no_grad()
    def end_step(self):
        g, self.cached = self.cached.grad, None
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
        from quantkit_c72.quant import GroupQuant

        return GroupQuant(self.q.cpu(), self.scale.to(torch.bfloat16).cpu(), self.zero.to(torch.int8).cpu(), 8, self.group)


def wrap_scales(model, exports: dict, device=None) -> dict[str, "ScaleLinear"]:
    """Swap the quantised Linears (plain nn.Linear holding dequantised bf16 weights) for ScaleLinears built from exports
    (on `device` when given: polish wraps in-place layers whose tensors were already freed)."""
    mods = dict(model.named_modules())
    out = {}
    for name, gq in exports.items():
        path = name[: -len(".weight")]
        parent, leaf = path.rsplit(".", 1)
        lin = mods[path]
        q = ScaleLinear(lin, gq, device)
        setattr(mods[parent], leaf, q)
        out[name] = q
    return out
