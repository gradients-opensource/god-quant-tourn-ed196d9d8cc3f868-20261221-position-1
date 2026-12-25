"""Fixed track for large models: block-wise training on one GPU, then a short end-to-end training of scales and norms.
Publishes the block-wise result first, then the fine-tuned one."""

import os

import torch

from quantkit_c72 import fixed as fx
from quantkit_c72.blockwise import quantise_blocks, wrap_scales
from quantkit_c72.data import supervised_examples
from quantkit_c72.manifest import write_manifest
from quantkit_c72.modelio import is_quantised_weight
from quantkit_c72.qat import QATConfig, mse_init, train
from quantkit_c72.qat_run import _load


def run_block_fixed(task, base, spec, log, reserve_s: float = 240.0, ft_share: float = 0.25) -> bool:
    import random

    from transformers import AutoTokenizer

    seed = int(os.environ.get("SN56_SEED", "0"))
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
    if len(examples) < 100:
        log("too few training examples for block-wise training")
        return False
    model = _load(task)
    for p in model.parameters():
        p.requires_grad_(False)
    ps = dict(model.named_parameters())
    names = [n for n, p in ps.items() if n.startswith("model.layers.") and is_quantised_weight(n, list(p.shape))]
    zeros = (-1, 0) if not spec.symmetric else (0,)
    inits = {n: mse_init(ps[n].data, spec.weight_bits, spec.group_size, zeros) for n in names}
    ps.clear()  # would keep every replaced weight alive
    rng = random.Random(seed)
    rng.shuffle(examples)
    n = min(len(examples), int(os.environ.get("SN56_BLOCK_SAMPLES", "256")))
    samples = [torch.tensor([x[0][:1024]]) for x in examples[:n]]
    layers = len(model.model.layers)
    total = task.seconds_left() - reserve_s
    if total < layers * 8:
        log(f"block-wise training needs at least {layers * 8} s, {total:.0f} left")
        return False
    ft_s = total * ft_share
    per = (total - ft_s) / (layers + 2)
    log(f"block-wise: {layers} blocks, {per:.0f} s each, then {ft_s:.0f} s end to end; {len(examples)} examples")
    exports: dict = {}
    quantise_blocks(model, inits, samples, per, batch=4, log=log, seed=seed, exports=exports)

    def publish(over, tag):
        state = fx.build_state_dict(base, spec, lambda nm, w: exports[nm] if nm in exports else None, over)
        files = fx.write_checkpoint(base, spec, state, task.output_dir)
        write_manifest(task.output_dir, task.task_id, "fixed", files)
        log(f"fixed block-wise candidate published ({tag})")

    if set(exports) >= {n for n in names}:
        publish({}, "blocks")
    ft = task.seconds_left() - reserve_s * 0.5
    if ft > 60:
        ql = wrap_scales(model, exports)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.train()
        cfg = QATConfig(seconds=ft, batch_tokens=1536, accum=2, lr=1e-4, lr_scale_mult=0.1, lr_rest=1e-5, ce_weight=1.0, negatives=2048, seed=seed, train_vocab=False)
        train(model, None, ql, examples, cfg, log=log)
        model.eval()
        gqs = {n: q.export() for n, q in ql.items()}
        for n in gqs:
            gqs[n].bits = spec.weight_bits
        over = {n: p.detach().cpu() for n, p in model.named_parameters() if "norm" in n}
        exports.update(gqs)
        publish(over, "end to end")
    return True


def run_block_freeform(task, base, log, publish, reserve_s: float = 300.0, fallback_mb: float = float("inf")) -> bool:
    """Freeform track for large models: block-wise rate-distortion passes at two rates chosen to land under the knee on the
    calibration rows, then an end-to-end training of steps, norms and vocabulary tables. publish(linears, tables, extra)
    writes a file and returns its bytes."""
    import random
    import time

    from transformers import AutoTokenizer

    from quantkit_c72.calib import load_calibration
    from quantkit_c72.qat_run import Reference, _stats, effective_size
    from quantkit_c72.rdq import RDLinear, allocate, entropy_bits, rd_init, wrap_embedding
    from quantkit_c72.vocab import keep_mask

    if task.calibration_path is None or not task.calibration_path.exists():
        return False
    seed = int(os.environ.get("SN56_SEED", "0"))
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
    if len(examples) < 100:
        return False
    rows = load_calibration(task.calibration_path)
    t_start, total = time.time(), task.seconds_left() - reserve_s
    from quantkit_c72.task import rule_of

    knee, cap, curv, rk = rule_of(task.target, log)  # p53: the published rule; rk scales the r-unit margins (1.0 at b=0.04)
    goal = knee - float(os.environ.get("SN56_KNEE_MARGIN", "0.005")) * rk
    rng = random.Random(seed)
    order = list(examples)
    rng.shuffle(order)
    samples = [torch.tensor([x[0][:1024]]) for x in order[: int(os.environ.get("SN56_BLOCK_SAMPLES", "256"))]]
    bits = float(os.environ.get("SN56_BITS", "2.3"))
    X = D = ref = None
    hist: list[tuple[float, float]] = []
    share = 0.30
    model = exports = None
    # Slack tasks (the Qwen3 continuous task: the eval template's empty think block, which the bf16 teacher never learnt,
    # inflates the reference; label CE learns it and r falls to ~0.45): the margin only pays when spent on bytes, so two
    # rounds: a safe one that measures the margin, then one at the bits that margin allows. SN56_SLACK_BLOCK=0: as before.
    if os.environ.get("SN56_SLACK_BLOCK", "1") == "1":
        from quantkit_c72.qat import label_nll_share

        model = _load(task)
        for p in model.parameters():
            p.requires_grad_(False)
        ref = Reference(model, rows)
        share_s = label_nll_share(model, examples, float(os.environ.get("SN56_CE_TEACHER_NLL", "8") or 8) or 8.0)
        if share_s >= float(os.environ.get("SN56_SLACK_SHARE", "0.005")):
            log(f"block-wise freeform: slack task ({share_s:.2%} of the label positions > 8 nats wrong for the teacher): two rounds")
            return _slack_rounds(task, log, publish, model, ref, examples, tok, samples, seed, total, goal, knee, cap, curv, fallback_mb, reserve_s)
    for attempt in range(2):
        if attempt > 0 or model is None:
            del model
            torch.cuda.empty_cache()
            model = _load(task)
            for p in model.parameters():
                p.requires_grad_(False)
        if ref is None:
            ref = Reference(model, rows)
        ps = dict(model.named_parameters())
        names = [n for n, p in ps.items() if n.startswith("model.layers.") and is_quantised_weight(n, list(p.shape))]
        if X is None:
            X, D = _stats(model, examples, names, n_batches=40)
            for p in model.parameters():
                p.requires_grad_(False)
        steps, cols, _ = allocate({n: ps[n].data for n in names}, X, D, bits)
        inits = {}
        for n in names:
            gq = rd_init(ps[n].data, 1.0)
            gq.scale = steps[n].unsqueeze(1).to(torch.bfloat16)
            gq.col = cols[n]
            inits[n] = gq
        ps.clear()

        def make(lin, gq):
            q = RDLinear(lin, gq)  # scalar only: wrap_scales below turns the exports into scalar levels (no E8 here)
            q.col = gq.col
            with torch.no_grad():
                q.weight.copy_(lin.weight.data.float())
                q.scale.copy_(gq.scale.float())
            return q

        per = total * share / (len(model.model.layers) + 1)
        exports = {}
        log(f"block-wise freeform pass {attempt + 1}: {bits:.2f} bits target, {per:.0f} s per block")
        quantise_blocks(model, inits, samples, per, make=make, batch=4, log=log, seed=seed + attempt, exports=exports)
        r = ref.r(model)
        hist.append((bits, r))
        mb = sum(entropy_bits(g.q) for g in exports.values()) / 8e6
        log(f"pass {attempt + 1}: calibration r {r:.4f} at about {mb:.0f} MB (goal {goal:.4f})")
        if attempt == 0:
            slope = -0.10
            bits = max(1.2, min(4.0, bits + (r - 0.015 * rk - goal) / -slope))
            if abs(bits - hist[0][0]) < 0.05:
                break
    seen = torch.zeros(model.config.vocab_size, dtype=torch.bool)
    for x, _ in examples:
        seen[torch.tensor(x)] = True
    try:
        keep = keep_mask(tok, seen)
    except Exception as e:
        log(f"script mask unavailable ({type(e).__name__})")
        keep = None
    tmap = wrap_embedding(model, seen.cuda(), 0.35, keep=keep)
    ql = wrap_scales(model, exports)
    ft = task.seconds_left() - reserve_s * 0.7
    if ft > 90:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.train()
        cfg = QATConfig(seconds=ft, batch_tokens=1536, accum=2, lr=5e-5, lr_scale_mult=0.1, lr_rest=1e-5, ce_weight=1.0, negatives=2048, seed=seed)
        train(model, None, ql, examples, cfg, log=log, tables=list(tmap.values()))
        model.eval()
    r = ref.r(model)
    mb = sum(entropy_bits(q.q) for q in ql.values()) / 8e6 + sum(t.rate_bits() for t in tmap.values()) / 8e6
    s_eff = effective_size(mb, r + 0.002 * rk, knee, cap, curv)
    log(f"final calibration r {r:.4f}, about {mb:.0f} MB, effective {s_eff:.0f}, in place {fallback_mb:.0f}")
    if s_eff >= fallback_mb:
        log("not better than the output already in place; keeping that")
        return False
    over = {n: p.detach().cpu() for n, p in model.named_parameters() if "norm" in n}
    publish(ql, tmap, over)
    return True


def _slack_rounds(task, log, publish, model, ref, examples, tok, samples, seed, total, goal, knee, cap, curv, fallback_mb, reserve_s) -> bool:
    """Two block-wise rounds for a slack task. Round 1 (SN56_SLACK_BITS1, default 2.0 bits) is published as the safe
    result and measures the margin M = r after the block-wise pass (distillation only) - r after the label-CE training.
    Round 2 runs at the bits where the block-wise r is expected at goal + SN56_SLACK_SAFETY x M, with the excess over 1
    taken as exp(k) per bit dropped (SN56_SLACK_K, default 2.4: te54d 11-30, 2.30 bits r 1.0188, 1.99 bits r 1.0398), and
    is published only when its effective size (r + 0.015 for the calibration-to-test gap near the knee) is lower."""
    import gc
    import math
    import time

    from quantkit_c72.qat_run import _stats, effective_size
    from quantkit_c72.rdq import RDLinear, allocate, entropy_bits, rd_init, wrap_embedding
    from quantkit_c72.vocab import keep_mask

    seen = torch.zeros(model.config.vocab_size, dtype=torch.bool)
    for x, _ in examples:
        seen[torch.tensor(x)] = True
    try:
        keep = keep_mask(tok, seen)
    except Exception as e:
        log(f"script mask unavailable ({type(e).__name__})")
        keep = None
    state = {"model": model, "X": None, "D": None}

    def one(bits: float, pass_s: float, ft_s: float, k: int):
        if state["model"] is None:
            m = _load(task)
            for p in m.parameters():
                p.requires_grad_(False)
            state["model"] = m
        m = state["model"]
        ps = dict(m.named_parameters())
        names = [n for n, p in ps.items() if n.startswith("model.layers.") and is_quantised_weight(n, list(p.shape))]
        if state["X"] is None:
            state["X"], state["D"] = _stats(m, examples, names, n_batches=40)
            for p in m.parameters():
                p.requires_grad_(False)
        steps, cols, _ = allocate({n: ps[n].data for n in names}, state["X"], state["D"], bits)
        inits = {}
        for n in names:
            gq = rd_init(ps[n].data, 1.0)
            gq.scale = steps[n].unsqueeze(1).to(torch.bfloat16)
            gq.col = cols[n]
            inits[n] = gq
        ps.clear()

        def make(lin, gq):
            q = RDLinear(lin, gq)
            q.col = gq.col
            with torch.no_grad():
                q.weight.copy_(lin.weight.data.float())
                q.scale.copy_(gq.scale.float())
            return q

        per = pass_s / (len(m.model.layers) + 1)
        exports = {}
        log(f"slack round {k + 1}: block-wise pass at {bits:.2f} bits, {per:.0f} s per block, then {ft_s:.0f} s of label-CE training")
        quantise_blocks(m, inits, samples, per, make=make, batch=4, log=log, seed=seed + k, exports=exports)
        r_kd = ref.r(m)
        log(f"slack round {k + 1}: block-wise calibration r {r_kd:.4f} at {bits:.2f} bits, about {sum(entropy_bits(g.q) for g in exports.values()) / 8e6:.0f} MB of layers")
        del inits
        gc.collect()
        torch.cuda.empty_cache()
        tmap = wrap_embedding(m, seen.cuda(), 0.35, keep=keep)
        ql = wrap_scales(m, exports)
        if ft_s > 90:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            m.config.use_cache = False
            m.train()
            cfg = QATConfig(seconds=ft_s, batch_tokens=1536, accum=2, lr=5e-5, lr_scale_mult=0.1, lr_rest=1e-5, ce_weight=1.0, negatives=2048, seed=seed + k)
            train(m, None, ql, examples, cfg, log=log, tables=list(tmap.values()))
            m.eval()
        r = ref.r(m)
        mb = sum(entropy_bits(q.q) for q in ql.values()) / 8e6 + sum(t.rate_bits() for t in tmap.values()) / 8e6
        return r_kd, r, mb, ql, tmap

    def drop(ql, tmap):
        # Empty every tensor of the finished round's model by hand: dropping the references left 12.9 GB on the GPU
        # (te54d 11-30) and round 2's training then ran out of memory.
        m = state["model"]
        if m is not None:
            for mod in m.modules():
                for k in list(mod._buffers):
                    if mod._buffers[k] is not None:
                        mod._buffers[k] = torch.empty(0)
                for prm in mod._parameters.values():
                    if prm is not None:
                        prm.grad = None
                        prm.data = torch.empty(0)
        del m
        ql.clear()
        tmap.clear()
        state["model"] = None
        gc.collect()
        torch.cuda.empty_cache()

    t_end = time.time() + total
    b1 = float(os.environ.get("SN56_SLACK_BITS1", "2.0"))
    r_kd1, r1, mb1, ql, tmap = one(b1, 0.16 * total, 0.10 * total, 0)
    s1 = effective_size(mb1, r1 + 0.002 * rk, knee, cap, curv)
    log(f"slack round 1: block-wise r {r_kd1:.4f} -> trained r {r1:.4f}, about {mb1:.0f} MB, effective {s1:.0f}, in place {fallback_mb:.0f}")
    done = False
    if s1 < fallback_mb:
        publish(ql, tmap, {n: p.detach().cpu() for n, p in state["model"].named_parameters() if "norm" in n})
        done = True
    drop(ql, tmap)
    del ql, tmap
    gc.collect()
    torch.cuda.empty_cache()
    margin = r_kd1 - r1
    left = t_end - time.time()
    if os.environ.get("SN56_SLACK_ROUND2", "0") != "1":
        # Round 1 alone is what the validator evaluator has scored (te54d 11-30: 2,564.1 MB at r 0.4200 against the king's
        # 3,841.4 MB). Round 2 has not finished a scored run yet, so it stays off until one has.
        log(f"slack round 2 is off (SN56_SLACK_ROUND2): margin {margin:.3f} left unspent, {left:.0f} s unused")
        return done
    if margin < 0.05 or left < 900:
        log(f"slack round 2 skipped (margin {margin:.3f}, {left:.0f} s left)")
        return done
    safety, kk = float(os.environ.get("SN56_SLACK_SAFETY", "0.65")), float(os.environ.get("SN56_SLACK_K", "2.4"))
    d1, d2 = max(r_kd1 - 1.0, 1e-3), goal - 1.0 + safety * margin
    b2 = max(float(os.environ.get("SN56_SLACK_MIN_BITS", "0.9")), min(b1 - 0.1, b1 - math.log(max(d2 / d1, 1.0)) / kk))
    log(f"slack margin {margin:.3f} (x {safety:g}): block-wise r may reach {1 + d2:.3f}; round 2 at {b2:.2f} bits ({left:.0f} s left, GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB held)")
    pass2 = min(0.28 * total, 0.45 * left)
    try:
        r_kd2, r2, mb2, ql, tmap = one(b2, pass2, left - pass2 - 60, 1)
    except Exception as e:  # round 1 is published: a failure here must not cost it
        import traceback

        log(f"slack round 2 failed ({type(e).__name__}: {e}); keeping round 1")
        traceback.print_exc()
        return done
    s2 = effective_size(mb2, r2 + 0.015 * rk, knee, cap, curv)
    log(f"slack round 2: block-wise r {r_kd2:.4f} -> trained r {r2:.4f}, about {mb2:.0f} MB, effective {s2:.0f} (round 1: {s1:.0f})")
    if s2 < min(s1, fallback_mb) or not done:
        if s2 < fallback_mb:
            publish(ql, tmap, {n: p.detach().cpu() for n, p in state["model"].named_parameters() if "norm" in n})
            done = True
    else:
        log("slack round 2 is not better than round 1; keeping round 1")
    return done
