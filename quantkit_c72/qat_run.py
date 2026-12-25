"""Fixed-track training: one call that trains from the MSE initialisation until the time budget ends, publishing as it goes."""

import os
import traceback
import time

import torch

from quantkit_c72 import fixed as fx
from quantkit_c72.data import supervised_examples
from quantkit_c72.manifest import write_manifest
from quantkit_c72.modelio import is_quantised_weight
from quantkit_c72.heads import logits as head_logits
from quantkit_c72.qat import QATConfig, TeacherCache, mse_init, train, wrap


def _load(task, device: int = 0):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(str(task.model_dir), dtype=torch.bfloat16, device_map={"": device}, trust_remote_code=False).eval()


# Fixed-track defaults (cand5): the W2 chain validated on the real 11-23 R2 fixed task 1328d65f (Qwen2.5-1.5B, W2A16-asym-g64,
# 0.5 h, H100, validator-scored): RTN start + latent QAT r 1.2067 -> GPTQ start + frozen codes 1.1598 -> + sequential GPTQ
# and 30% block-wise 1.1272 (king 1.1519). Every knob stays an environment override ("0" restores the former behaviour).
# The chain follows the GPTQ start: asymmetric, <= SN56_GPTQ_MAX_BITS (2) bits (the 0.5B screens gained at W2 only); at
# W3+/symmetric the codes would freeze at plain rounding, so those formats keep the former latent QAT unless set by env.
FIXED_CHAIN = {"SN56_FIXED_FREEZE_CODES": "1", "SN56_FIXED_TRAIN_BIAS": "1", "SN56_FIXED_LR_REST": "5e-5",
               "SN56_FIXED_BLOCK_SHARE": "0.3", "SN56_BLOCK_LR": "2e-4", "SN56_CE_TEACHER_NLL": "8"}
FIXED_GPTQ = {"SN56_GPTQ_START": "1", "SN56_GPTQ_SAMPLES": "512", "SN56_GPTQ_SEQ": "1"}


def fixed_knob(name: str, chain: bool, off: str = "0") -> str:
    """The run_qat_fixed value of a knob: the environment when set, else the cand5 default (FIXED_GPTQ always, FIXED_CHAIN
    when the W2 chain runs), else off."""
    v = os.environ.get(name)
    if v not in (None, ""):
        return v
    if name in FIXED_GPTQ:
        return FIXED_GPTQ[name]
    return FIXED_CHAIN[name] if chain and name in FIXED_CHAIN else off


LR_PER_RMS = 0.004  # Adam moves every weight by about lr: the right lr scales with the weights (fit on 3 model families)


def auto_lr(model, names, log=print) -> float:
    """SN56_LR if set, else LR_PER_RMS x the median rms of the quantised weights, clamped to [2e-5, 1e-3]."""
    if os.environ.get("SN56_LR"):
        return float(os.environ["SN56_LR"])
    ps = dict(model.named_parameters())
    rms = sorted(float(ps[n].detach().float().pow(2).mean().sqrt()) for n in names)
    lr = min(1e-3, max(2e-5, LR_PER_RMS * rms[len(rms) // 2]))
    log(f"learning rate {lr:.2e} from median weight rms {rms[len(rms) // 2]:.5f}")
    return lr


# cand11: AutoRound (quantkit_c72.autoround) then latent end-to-end QAT is the default for asymmetric specs up to
# SN56_AR_MAX_BITS (2) bits. Real 11-23 R2 fixed task 1328d65f, H100, validator-scored: r 1.0865 vs 1.1409 for the cand5
# chain (king 1.1519, best entrant 1.0817). Set SN56_FIXED_AUTOROUND=0 for the cand5 chain; every knob stays an env override.
FIXED_AR = {"SN56_FIXED_AUTOROUND": "1", "SN56_AR_ITERS": "1000", "SN56_GPTQ_START": "0", "SN56_FIXED_BLOCK_SHARE": "0",
            "SN56_FIXED_FREEZE_CODES": "0", "SN56_FIXED_LR_REST": "0", "SN56_CE_TEACHER_NLL": "8", "SN56_FIXED_LAT_MARGIN": "0"}


def run_qat_fixed(task, base, spec, log, reserve_s: float = 75.0) -> bool:
    """Train and publish; returns False when it could not run (the caller keeps its own candidate)."""
    added = []
    if (os.environ.get("SN56_FIXED_AUTOROUND", "") == "" and not spec.symmetric
            and spec.weight_bits <= int(os.environ.get("SN56_AR_MAX_BITS", "2"))):
        for k, v in FIXED_AR.items():
            if os.environ.get(k, "") == "":
                os.environ[k] = v
                added.append(k)
        log(f"fixed defaults: autoround + latent QAT ({', '.join(f'{k}={os.environ[k]}' for k in FIXED_AR)})")
    try:
        return _run_qat_fixed(task, base, spec, log, reserve_s)
    finally:
        for k in added:
            os.environ.pop(k, None)


def _run_qat_fixed(task, base, spec, log, reserve_s: float = 75.0) -> bool:
    """Train and publish; returns False when it could not run (the caller keeps its own candidate)."""
    from transformers import AutoTokenizer

    seed = int(os.environ.get("SN56_SEED", "0"))
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
    if len(examples) < 100:
        log("too few training examples for QAT")
        return False
    teacher, student = _load(task), _load(task)
    for p in teacher.parameters():
        p.requires_grad_(False)
    names = [n for n, p in student.named_parameters() if n.startswith("model.layers.") and is_quantised_weight(n, list(p.shape))]
    zeros = (-1, 0) if not spec.symmetric else (0,)
    lr = auto_lr(student, names, log)
    dev0 = next(student.parameters()).device
    inits = {n: mse_init(dict(student.named_parameters())[n].data.to(dev0), spec.weight_bits, spec.group_size, zeros) for n in names}
    # SN56_GPTQ_START=1: error-feedback start (e2e_run.gptq_inits, as the 8B track) from the bf16 teacher, then the same QAT.
    # Up to SN56_GPTQ_MAX_BITS (2): the 0.5B screens gained at W2 only.
    if (fixed_knob("SN56_GPTQ_START", False) == "1" and not spec.symmetric
            and spec.weight_bits <= int(os.environ.get("SN56_GPTQ_MAX_BITS", "2"))):
        from quantkit_c72.ddp import block_samples
        from quantkit_c72.e2e_run import gptq_inits

        dev = next(teacher.parameters()).device
        samples, _ = block_samples(examples, seed)
        gs = [x.to(dev) for x in samples[: int(fixed_knob("SN56_GPTQ_SAMPLES", False, "128"))]]
        if fixed_knob("SN56_GPTQ_SEQ", False) == "1":
            # Sequential GPTQ (cand3-fixed2): run on the student, writing each layer's dequantised weights so the next
            # layer's Hessians come from quantised inputs (the teacher-input start ignores the error of the layers below,
            # which at 2 bits is large: untrained start cal r 2.0 on t1328). The student's bf16 weights are restored
            # afterwards (block-wise uses them as its targets; the latent start uses their direction).
            sp = dict(student.named_parameters())
            keep = {n: sp[n].detach().to("cpu", copy=True) for n in names}
            g = gptq_inits(student, names, gs, spec, log, write=True)
            with torch.no_grad():
                for n in names:
                    sp[n].copy_(keep[n].to(sp[n].device))
            del keep, sp
            log("GPTQ start: sequential (quantised inputs)")
        else:
            g = gptq_inits(teacher, names, gs, spec, log)
        inits.update({n: v for n, v in g.items() if n in inits})
        gptq_started = True
    else:
        gptq_started = False
    # Fixed-track knobs (cand3-fixed; cand5: on by default with the W2 chain, see FIXED_CHAIN; "0" = the former behaviour):
    #   SN56_FIXED_LAT_MARGIN  latent start inside its code's cell, in steps (default 0.45; 0 = level centres)
    #   SN56_FIXED_FREEZE_CODES=1  codes stay as started (blockwise.ScaleLinear, gradient sum g (q - z) per group): only the
    #       group scales and the unquantised tensors train; the scale lr is SN56_FIXED_SCALE_LR_REL (0.005) x the median
    #       group scale (an Adam step moves a scale by about that fraction of itself). QLinear's LSQ scale gradient is
    #       zero for a latent on its level, so a centred latent start cannot train its scales that way.
    #   SN56_FIXED_SCALE_MULT  scale lr / latent lr in latent mode (QATConfig.lr_scale_mult, default 0.1)
    #   SN56_FIXED_TRAIN_BIAS=1  the unquantised biases (Qwen2 q/k/v) train too
    #   SN56_FIXED_LR_REST  lr of norms / embedding / biases (QATConfig.lr_rest, default 2e-5)
    import quantkit_c72.qat as qat_mod

    # SN56_FIXED_BLOCK_SHARE=s > 0 (cand3-fixed2, EfficientQAT's Block-AP before its E2E-QP): that share of the time left
    # goes to block-wise reconstruction from the start above: each decoder layer in turn, its codes free to move (QLinear
    # latents, STE), its group scales and norms trained on MSE to the bf16 layer's outputs, with inputs from the
    # already-quantised layers below (teacher targets from the bf16 prefix). Its codes then start the end-to-end stage
    # (frozen or latent). Samples: ddp.block_samples (<= 2048 x 1024 tokens, 400k tokens); SN56_BLOCK_LR (1e-4),
    # SN56_BLOCK_TOKENS, SN56_BLOCK_INPLACE as for the 8B path.
    chain = gptq_started  # cand5: the validated W2 chain's defaults follow the GPTQ start (SN56_GPTQ_START=0: all former)
    block_share = float(fixed_knob("SN56_FIXED_BLOCK_SHARE", chain))
    blocked = False
    # SN56_FIXED_AUTOROUND=1 (off by default): AutoRound-style block-wise rounding (quantkit_c72.autoround) from the start above,
    # in SN56_AR_SHARE (0.6) of the time left: per layer, bounded rounding offsets and per-group clipping factors trained
    # with SignSGD on the layer's output MSE (SN56_AR_ITERS 200, SN56_AR_LR 1/iters, SN56_AR_BATCH 8, SN56_AR_SEQ 2048,
    # SN56_AR_SAMPLES 512, SN56_AR_CLIP_MIN/MAX 0.5/1.5 of the start range). Its codes and scales start the stages below.
    autorounded = False
    if os.environ.get("SN56_FIXED_AUTOROUND", "0") == "1" and not spec.symmetric:
        from quantkit_c72 import autoround as ar

        for p in student.parameters():
            p.requires_grad_(False)
        sec = float(os.environ.get("SN56_AR_SHARE", "0.6")) * (task.seconds_left() - reserve_s)
        exports = {}
        try:
            ar.autoround_blocks(student, dict(inits), examples, sec, log=log, seed=seed + 2, exports=exports, **ar.knobs())
        except Exception as e:  # keep the layers it finished and go on with the stages below (a crash must not cost the run)
            log(f"autoround failed after {len(exports)} tensors ({type(e).__name__}: {e}); continuing from there")
            traceback.print_exc()
        missing = [n for n in names if n not in exports]
        if missing:
            log(f"autoround left {len(missing)} tensors untrained; keeping their start")
        inits = {n: exports.get(n, inits.get(n)) for n in names}
        del exports
        autorounded = blocked = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"autoround done, {task.seconds_left():.0f} s left")
    if block_share > 0:
        from quantkit_c72.blockwise import quantise_blocks
        from quantkit_c72.ddp import block_samples

        bs, btok = block_samples(examples, seed)
        n_layers = len(student.model.layers)
        per = block_share * (task.seconds_left() - reserve_s) / (n_layers + 1)
        log(f"block-wise: {len(bs)} samples, {btok} tokens, {per:.1f} s per block")
        for p in student.parameters():
            p.requires_grad_(False)
        exports: dict = {}
        quantise_blocks(student, inits, [x.to(dev0) for x in bs], per, batch=4, log=log, seed=seed + 1, exports=exports,
                        lr=float(fixed_knob("SN56_BLOCK_LR", chain, "1e-4")))
        missing = [n for n in names if n not in exports]
        if missing:
            log(f"block-wise left {len(missing)} tensors untrained; keeping their start")
        inits = {n: exports.get(n, inits.get(n)) for n in names}
        del exports, bs
        blocked = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"block-wise done, {task.seconds_left():.0f} s left")

    frozen = fixed_knob("SN56_FIXED_FREEZE_CODES", chain) == "1"
    margin0 = qat_mod.LAT_MARGIN
    if frozen:
        from quantkit_c72.blockwise import wrap_scales

        ql = wrap_scales(student, inits)
        med = float(torch.stack([q.scale.detach().float().median() for q in ql.values()]).median())
        lr = float(os.environ.get("SN56_FIXED_SCALE_LR_REL", "0.005")) * med
        log(f"frozen codes: scale lr {lr:.2e} (median group scale {med:.5f})")
    else:
        if os.environ.get("SN56_FIXED_LAT_MARGIN"):
            qat_mod.LAT_MARGIN = float(os.environ["SN56_FIXED_LAT_MARGIN"])
        try:
            ql = wrap(student, inits)
        finally:
            qat_mod.LAT_MARGIN = margin0
    inits.clear()
    quant_ids = {id(p) for q in ql.values() for p in (q.weight, q.scale)}
    log(f"qat: {len(examples)} examples, {len(ql)} layers, {task.seconds_left():.0f} s left"
        f"{', GPTQ start' if gptq_started else ''}, latent margin {float(os.environ.get('SN56_FIXED_LAT_MARGIN', margin0)):.2f}"
        f"{', codes frozen' if frozen else ''}")

    # A later candidate replaces the published one only when its calibration r is lower (the validator's own rows; the
    # final one could be worse than the 40% one after a late loss spike).
    ref = None
    if task.calibration_path and task.calibration_path.exists() and os.environ.get("SN56_SELECT", "1") == "1":
        from quantkit_c72.calib import load_calibration

        ref = Reference(teacher, load_calibration(task.calibration_path))
    best = [float("inf")]

    def publish(tag):
        r = None
        if ref is not None:
            student.eval()
            try:
                r = ref.r(student)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
            student.train()
            if r is not None and r >= best[0]:
                log(f"fixed QAT candidate ({tag}) calibration r {r:.4f}, not better than the published {best[0]:.4f}; keeping that")
                return
        exported = {n: q.export() for n, q in ql.items()}
        for g in exported.values():
            g.bits = spec.weight_bits  # ScaleLinear.export() reports 8
        over = {n: p.detach().cpu() for n, p in student.named_parameters() if id(p) not in quant_ids and n not in exported}
        state = fx.build_state_dict(base, spec, lambda n, w: exported[n], over)
        files = fx.write_checkpoint(base, spec, state, task.output_dir)
        write_manifest(task.output_dir, task.task_id, "fixed", files)
        if r is not None:
            best[0] = r
        log(f"fixed QAT candidate published ({tag})" + (f", calibration r {r:.4f}" if r is not None else ""))

    if gptq_started and ref is not None and not blocked:
        publish("GPTQ start")  # untrained: far better than the RTN v0, and the r every later candidate must beat
    if blocked and ref is not None:
        publish("block-wise" if block_share > 0 or not autorounded else "autoround")
    budget = task.seconds_left() - reserve_s
    if budget < 60:
        return False
    first = [False]

    def mid(frac):
        if frac > 0.4 and not first[0]:
            first[0] = True
            publish("40%")

    from quantkit_c72.e2e_run import host_gb_available

    bt = int(os.environ.get("SN56_QAT_BATCH", "4096"))  # 8192: one micro-batch per step, half the host work per token
    cfg = QATConfig(seconds=budget, seed=seed, lr=lr, compile_layers=True, batch_tokens=bt, accum=max(1, 8192 // bt),
                    cache_teacher_gb=max(QATConfig.cache_teacher_gb, min(48.0, host_gb_available() - 30)),
                    prompt_kl=float(os.environ.get("SN56_PKL", "0")), ce_weight=float(os.environ.get("SN56_CE", "0")),
                    lr_scale_mult=1.0 if frozen else float(os.environ.get("SN56_FIXED_SCALE_MULT", str(QATConfig.lr_scale_mult))),
                    lr_rest=float(fixed_knob("SN56_FIXED_LR_REST", chain, str(QATConfig.lr_rest))),
                    train_bias=fixed_knob("SN56_FIXED_TRAIN_BIAS", chain) == "1")
    # SN56_CE_TEACHER_NLL (qat.chunked_losses reads the environment): the chain's 8 for this call only, so the 8B and
    # freeform paths keep their own defaults; the former value is restored afterwards.
    nll_old = os.environ.get("SN56_CE_TEACHER_NLL")
    os.environ["SN56_CE_TEACHER_NLL"] = fixed_knob("SN56_CE_TEACHER_NLL", chain)
    log(f"fixed defaults: chain {'on' if chain else 'off'}, block share {block_share}, codes {'frozen' if frozen else 'latent'}, "
        f"lr_rest {cfg.lr_rest:.0e}, bias {'trained' if cfg.train_bias else 'fixed'}, CE teacher NLL {os.environ['SN56_CE_TEACHER_NLL']}")
    try:
        train(student, teacher, ql, examples, cfg, log=log, after_step=mid)
    finally:
        if nll_old is None:
            os.environ.pop("SN56_CE_TEACHER_NLL", None)
        else:
            os.environ["SN56_CE_TEACHER_NLL"] = nll_old
    publish("final")
    return True


def score_rows(model, rows, batch=None, max_tokens=None, chunk=2048):
    """Mean per-row loss over calibration rows: the scorer's convention (position 0 never scored), bf16, HF engine.
    Batches hold at most max_tokens padded tokens and the vocabulary projection runs chunk positions at a time, so long chat
    rows on a 150k vocabulary stay within a few GB."""
    import torch.nn.functional as F

    # SN56_EVAL_BATCH / SN56_EVAL_TOKENS: larger evaluation batches (defaults 16 rows, 16384 tokens as before)
    batch = batch or int(os.environ.get("SN56_EVAL_BATCH", "16"))
    max_tokens = max_tokens or int(os.environ.get("SN56_EVAL_TOKENS", "16384"))
    out = []
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    k = 0
    while k < len(order):
        idx = [order[k]]
        while k + len(idx) < len(order) and len(idx) < batch and (len(idx) + 1) * len(rows[order[k + len(idx)]]["input_ids"]) <= max_tokens:
            idx.append(order[k + len(idx)])
        k += len(idx)
        n = max(len(rows[i]["input_ids"]) for i in idx)
        ids = torch.zeros(len(idx), n, dtype=torch.long)
        lab = torch.full((len(idx), n), -100, dtype=torch.long)
        att = torch.zeros(len(idx), n, dtype=torch.long)
        for r, i in enumerate(idx):
            m = len(rows[i]["input_ids"])
            ids[r, :m] = torch.tensor(rows[i]["input_ids"])
            lab[r, :m] = torch.tensor(rows[i]["labels"])
            att[r, :m] = 1
        ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
        pos = lab[:, 1:] != -100
        with torch.no_grad():
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1][pos]
            tgt = ids[:, 1:][pos]
            lp = torch.cat([F.log_softmax(head_logits(model, h[a : a + chunk]), -1).gather(1, tgt[a : a + chunk].unsqueeze(1)).squeeze(1)
                            for a in range(0, h.shape[0], chunk)]) if h.shape[0] else h.new_zeros(0).float()
        row = torch.arange(len(idx), device=ids.device).unsqueeze(1).expand_as(pos)[pos]
        s = torch.zeros(len(idx), device=ids.device).index_add_(0, row, -lp) / pos.sum(1).clamp_min(1)
        out += [(i, float(s[r])) for r, i in enumerate(idx)]
    return out


class Reference:
    """r over rows: the candidate's mean loss over the bf16 input model's, same engine."""

    def __init__(self, teacher, rows):
        from quantkit_c72.heads import check

        self.rows = rows
        dev = next(teacher.parameters()).device
        check(teacher, torch.tensor([rows[0]["input_ids"][:256]], device=dev))  # our scores must equal the model's own
        self.ref = self.mean(teacher)

    def mean(self, model) -> float:
        from quantkit_c72 import timeline

        prev = timeline.set_phase("calibration eval")
        try:
            v = [x for _, x in score_rows(model, self.rows)]
        finally:
            timeline.set_phase(prev)
        return sum(v) / len(v)

    def r(self, model) -> float:
        return self.mean(model) / self.ref


def _stats(teacher, examples, names, seed=1, n_batches=60):
    import random

    from quantkit_c72.qat import batches, collate
    from quantkit_c72.rdq import activation_stats

    import torch.nn.functional as F

    sub = examples[:6000]
    bs = [collate(sub, b, torch.device("cuda")) for b in batches(sub, 2048, random.Random(seed))[:n_batches]]

    def lf(m, ids, lab, att):
        pos = lab[:, 1:] != -100
        h = m.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1][pos][:1500]
        return F.cross_entropy(head_logits(m, h), ids[:, 1:][pos][:1500], reduction="sum")

    return activation_stats(teacher, bs, names, lf)


def effective_size(total_bytes: float, r: float, knee: float = 1.04, cap: float = 1.08, curvature: float = 2500.0) -> float:
    """The validator's S; infinite above the cap."""
    import math

    return float("inf") if r > cap else total_bytes * math.exp(curvature * max(0.0, r - knee) ** 2)


def run_qat_freeform(task, base, log, publish, reserve_s: float = 150.0, fallback_mb: float = float("inf")) -> bool:
    """Row x column steps from measured activations, trained in cycles. After each cycle the calibration r decides a global
    step multiplier for the next one (too good: coarser, too bad: finer), and the candidate with the smallest effective size
    (r estimated pessimistically) is published, and only when it beats the fallback already in place (fallback_mb, r about 1). publish(ql, tables, extra) writes the file and returns its bytes."""
    from transformers import AutoTokenizer

    from quantkit_c72.calib import load_calibration
    from quantkit_c72 import e8
    from quantkit_c72.rdq import RDLinear, allocate, entropy_bits, level_bits, rd_init, wrap_embedding
    from quantkit_c72.vocab import keep_mask

    if task.calibration_path is None or not task.calibration_path.exists():
        return False
    seed = int(os.environ.get("SN56_SEED", "0"))
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
    if len(examples) < 100:
        return False
    teacher, student = _load(task), _load(task)
    for p in teacher.parameters():
        p.requires_grad_(False)
    # Only the calibration rows: the input model was fine-tuned on the train split and has memorised much of it, so train
    # rows it never sees here still give a far too high r (1.42 against 1.09 on the test rows of one task).
    ref = Reference(teacher, load_calibration(task.calibration_path))
    from quantkit_c72.task import rule_of

    knee, cap, curv, rk = rule_of(task.target, log)  # p53: the published rule; rk scales the r-unit margins (1.0 at b=0.04)
    margin = float(os.environ.get("SN56_KNEE_MARGIN", "0.005")) * rk
    goal = knee - margin
    names = [n for n, p in student.named_parameters() if n.startswith("model.layers.") and is_quantised_weight(n, list(p.shape))]
    ps = dict(student.named_parameters())
    # Freeform keeps a fixed rate: the weight-size rule helped the fixed task on every model but made freeform much worse
    # on SmolLM2 (r 1.0703 vs 1.0336 at 4.5x the rate) and only slightly better on OLMo.
    lr_base = float(os.environ.get("SN56_LR", "1e-4"))
    X, D = _stats(teacher, examples, names)
    for p in teacher.parameters():
        p.requires_grad_(False)
    bits0 = float(os.environ.get("SN56_BITS", "1.75"))
    ws = {n: ps[n].data for n in names}
    steps, cols, _ = allocate(ws, X, D, bits0)
    orig = {n: ws[n].clone() for n in names}
    inits = {n: rd_init(ws[n], 1.0) for n in names}
    ql = wrap(student, inits, lambda l, g: RDLinear(l, g))
    for q in ql.values():
        if e8.wanted(tuple(q.weight.shape)):
            q.lattice = "e8"
    with torch.no_grad():
        for n, q in ql.items():
            q.col = cols[n]
            q.weight.copy_(orig[n].float())
            q.scale.copy_(steps[n].unsqueeze(1))
    # Plan F13 / C5b: SN56_FF_E8_GPTQ=1 starts the E8 layers from error-feedback rounding (gptq.e8_teacher_start on the
    # bf16 teacher's Hessians) instead of the raw weights. The t9ba1 winner rounds with error feedback and reaches
    # calibration r 1.018 at 530 MB, where this path sits at 1.057 at 548 MB.
    if os.environ.get("SN56_FF_E8_GPTQ", "0") == "1" and any(getattr(q, "lattice", None) == "e8" for q in ql.values()):
        from quantkit_c72.ddp import block_samples
        from quantkit_c72.gptq import e8_teacher_start

        t_s = time.time()
        smp, _ = block_samples(examples, seed)
        e8q = {n: q for n, q in ql.items() if getattr(q, "lattice", None) == "e8"}
        starts = e8_teacher_start(teacher, [x.to(next(teacher.parameters()).device) for x in smp[: int(os.environ.get("SN56_GPTQ_SAMPLES", "128"))]],
                                  lambda n: e8q[n]._steps() if n in e8q else None, log=lambda m: None, robust=10.0)
        with torch.no_grad():
            for n, w in starts.items():
                e8q[n].weight.copy_(w.to(e8q[n].weight.device))
        log(f"E8 error-feedback start: {len(starts)} tensors in {time.time() - t_s:.0f} s")
    orig.clear()
    ps.clear()
    ws.clear()
    del X, D
    seen = torch.zeros(student.config.vocab_size, dtype=torch.bool)
    for x, _ in examples:
        seen[torch.tensor(x)] = True
    try:
        keep = keep_mask(tok, seen)
    except Exception as e:
        log(f"script mask unavailable ({type(e).__name__}); keeping all unused rows")
        keep = None
    tmap = wrap_embedding(student, seen.cuda(), 0.35, keep=keep)
    tables = list(tmap.values())
    qset = {id(p) for q in ql.values() for p in (q.weight, q.scale)} | {id(p) for t in tables for p in (t.latent, t.step)}
    log(f"freeform: start calibration r {ref.r(student):.4f}, goal {goal:.4f}, {task.seconds_left():.0f} s left")
    shares = [float(x) for x in os.environ.get("SN56_CYCLES", "0.6,0.22,0.18").split(",")]
    from quantkit_c72.e2e_run import host_gb_available

    best, cache = (fallback_mb, 1.0, None), TeacherCache(max(QATConfig.cache_teacher_gb, min(48.0, host_gb_available() - 30)))
    total = task.seconds_left() - reserve_s
    hist, applied = [], 0.0  # (bits moved so far, calibration r) per cycle, for the secant controller
    for i, sh in enumerate(shares):
        sec = min(total * sh, task.seconds_left() - reserve_s)
        if sec < 45:
            break
        lr = lr_base if i == 0 else 0.4 * lr_base
        bt = int(os.environ.get("SN56_QAT_BATCH", "4096"))  # see run_qat_fixed
        train(student, teacher, ql, examples, QATConfig(seconds=sec, seed=seed + i, lr=lr, warmup=0.02 if i == 0 else 0.05, compile_layers=True,
                                                                   batch_tokens=bt, accum=max(1, 8192 // bt),
                                                                   prompt_kl=float(os.environ.get("SN56_PKL", "0.3")),  # helped on 3 families
                                                                   # 10% label loss: better on the size-vs-r curve on 3 model families,
                                                                   # incl. the finance boss model at the real budget (r 1.0238 vs 1.0285)
                                                                   ce_weight=float(os.environ.get("SN56_CE", "0.1"))), log=log, tables=tables, cache=cache)
        r = ref.r(student)
        mb = (sum(level_bits(q) for q in ql.values()) + sum(t.rate_bits() for t in tables)) / 8e6
        s_eff = effective_size(mb, r + 0.002 * rk, knee, cap, curv)
        log(f"cycle {i + 1}: calibration r {r:.4f}, about {mb:.1f} MB, effective {s_eff:.1f}")
        if s_eff < best[0]:
            extra = {n: p.detach() for n, p in student.named_parameters()
                     if id(p) not in qset and not n.startswith("model.embed_tokens") and not n.startswith("lm_head")}
            size = publish(ql, tmap, extra)
            best = (s_eff, r, size)
        hist.append((applied, r))
        if i + 1 < len(shares):
            # about 0.12 of r per bit of average rate; a step multiplier of m changes the rate by -log2(m).
            # Plan F9: SN56_CTRL_SECANT=1 uses the slope measured between the last two cycles instead (t9ba1 on H100:
            # 0.074 r per bit, so the fixed 0.12 under-corrected), clamped to [0.03, 0.3]; SN56_CTRL_UP caps the upward
            # move (default 0.4 bits, as before).
            slope = 0.12
            if os.environ.get("SN56_CTRL_SECANT", "0") == "1" and len(hist) >= 2 and abs(hist[-1][0] - hist[-2][0]) > 0.05:
                slope = min(0.3, max(0.03, (hist[-2][1] - hist[-1][1]) / (hist[-1][0] - hist[-2][0])))
            up = float(os.environ.get("SN56_CTRL_UP", "0.4"))
            dbits = max(-0.4, min(up, (r - 0.012 * rk - goal) / slope))
            applied += dbits
            m = 2.0 ** (-dbits)
            log(f"steps x {m:.3f} for the next cycle ({dbits:+.2f} bits; slope {slope:.3f} r per bit)")
            with torch.no_grad():
                for q in ql.values():
                    q.scale.mul_(m)
    return best[2] is not None
