import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
import torch
SEP_ARCHS = ('qwen2', 'qwen3', 'llama', 'mistral', 'phi3', 'olmo2', 'smollm3', 'gemma2', 'granite', 'gemma3_text')
COLD_INPUT_RESERVE_SECONDS = 120.0

def aim_bias(model_type: str) -> float:
    return float(os.environ.get('SEP_AIM_BIAS', '0.015' if model_type == 'granite' else '0'))

def work_dir(task) -> Path:
    override = os.environ.get('SN56_SEP_WORK')
    return Path(override) if override else Path(task.output_dir).parent / f'.sn56-sep-{task.task_id}'

def supported(task, base, big_params: float) -> tuple[bool, str]:
    if task.calibration_path is None or not Path(task.calibration_path).exists():
        return (False, 'no calibration rows')
    lim = float(os.environ.get('SN56_SEP_MAX_PARAMS', '1e10'))
    if base.n_params() > lim:
        return (False, f'{base.n_params() / 1000000000.0:.2f} B params > {lim / 1000000000.0:.2f} B (SN56_SEP_MAX_PARAMS)')
    try:
        mt = json.loads((Path(task.model_dir) / 'config.json').read_text()).get('model_type')
    except (OSError, ValueError):
        mt = None
    archs = tuple((a for a in os.environ.get('SN56_SEP_ARCHS', '*').split(',') if a))
    if '*' not in archs and mt not in archs:
        return (False, f"model type {mt} not in {','.join(archs)} (SN56_SEP_ARCHS)")
    return (True, '')

def _env(name, default):
    return os.environ.get(name, default)

def lever_defaults(big: bool) -> dict:
    off = lambda v: v.strip().lower() in ('', '0', 'off', 'none', 'false')
    g = _env('SEP_GEXP_SEARCH', '0.7,0.85,1.0')
    vv = _env('V_VOCAB', '' if big else 'mean')
    gate = _env('V_VOCAB_GATE', '0.0001')
    return dict(gexp=[] if off(g) else [float(x) for x in g.split(',') if x.strip()], l6=not off(_env('SEP_L6', '1')), l6_iters=max(1, int(_env('SEP_L6_ITERS', '2'))), l6_f=float(_env('SEP_L6_F', '1.3')), vocab=None if off(vv) else vv.strip(), vocab_gate=None if gate.strip().lower() in ('', 'none') else float(gate), lr_mult=float(_env('SEP_LR_MULT', '1' if big else '2')), l6_lo=float(_env('SEP_L6_LO', '0.6' if big else '0.45')), l6_mode=sep_variants_l6_mode(), l6_hi=float(_env('SEP_L6_HI', '1.6')))

def sep_variants_l6_mode():
    from quantkit_r3 import sep_variants
    return sep_variants.l6_mode()

def _fit_bytes_at(points: list, r_aim: float) -> float:
    q = [(math.log(max(p['r'] - 1.0, 0.0001)), math.log(p['bytes'])) for p in points if math.isfinite(p['r']) and math.isfinite(p['bytes'])]
    if len(q) < 3:
        return float('inf')
    mx, my = (sum((x for x, _ in q)) / len(q), sum((y for _, y in q)) / len(q))
    sxx = sum(((x - mx) ** 2 for x, _ in q)) or 1e-09
    sl = sum(((x - mx) * (y - my) for x, y in q)) / sxx
    return math.exp(my + sl * (math.log(max(r_aim - 1.0, 0.0001)) - mx))

def run_levers(lev, pl, pts, best, measure, last_v, T, remaining, r4_need, eval_times, secs, teacher, log):
    from quantkit_r3 import sep, sep_variants, sep_vocab
    if sep_vocab.enabled():
        pts, best = sep_vocab.run(pl, pts, best, measure, T, remaining, r4_need, eval_times, secs, {n: p.detach() for n, p in teacher.named_parameters()}, log=log, research=lambda a0, n, dl: sep.search_flow(measure, a0, T, dl, log=log, max_evals=n, pts=[], label='R2'))
    if not lev['gexp'] and (not lev['l6']):
        return (pts, best)
    if not math.isfinite(best['score']):
        log('sep levers skipped: no R2 point passes the cap')
        return (pts, best)
    ts = sorted(eval_times[1:] or eval_times)
    t_ev = ts[len(ts) // 2] if ts else 10.0
    max_evals = int(_env('SEP_EVALS', '10'))
    t_end = time.time() + float(_env('SEP_LEVER_SHARE', '0.25')) * max(0.0, remaining() - r4_need[0])
    min_pts = min(4, max_evals)

    def research(tag):
        p_ = []
        n_re = int(_env('SEP_RESEARCH_EVALS', '') or max_evals)
        sep.search_flow(measure, best['alpha'], T, t_end, log=log, max_evals=n_re, pts=p_, label='R2')
        ok = len(p_) >= min(min_pts, n_re) and any((math.isfinite(q['score']) for q in p_))
        if not ok:
            raise RuntimeError(f'{tag} search: {len(p_)} points (time or cap)')
        return (p_, min(p_, key=lambda q: q['score']))
    if lev['gexp']:
        t_g = time.time()
        need = (5 * len(lev['gexp']) + max_evals) * t_ev
        if time.time() + need > t_end:
            log(f"sep gamma search skipped: needs ~{need:.0f} s, {t_end - time.time():.0f} s in the levers' budget")
        else:
            a_keep = {n: v.clone() for n, v in pl.a.items()}

            def set_gamma(gam):
                for n, v in a_keep.items():
                    la = v.float().clamp_min(1e-30).log()
                    pl.a[n] = (gam * la + (1.0 - gam) * la.mean()).exp().to(v.dtype)
            try:
                r_aim = best.get('aim', T.knee)
                res_g = []
                for gam in lev['gexp']:
                    set_gamma(gam)
                    ps_ = [measure(best['alpha'] * f_) for f_ in (0.8, 0.9, 1.0, 1.1, 1.2)]
                    res_g.append((_fit_bytes_at(ps_, r_aim), gam))
                mb, g_best = min(res_g)
                log('sep gamma search (row-step exponent): ' + ', '.join((f'{g:.2f}: {m_ / 1000000.0:.1f} MB at r {r_aim:.4f}' for m_, g in sorted(res_g, key=lambda x: x[1]))) + f' -> {g_best:.2f} ({time.time() - t_g:.0f} s)')
                if not math.isfinite(mb) or g_best == 1.0:
                    pl.a.update({n: v.clone() for n, v in a_keep.items()})
                else:
                    set_gamma(g_best)
                    pts, best = research('gamma')
                    log(f"sep gamma {g_best:.2f} R2: {len(pts)} evals; best alpha {best['alpha']:.5g}: r {best['r']:.4f}, {best['bytes'] / 1000000.0:.1f} MB, expected S {math.exp(best['score']) / 1000000.0:.1f} MB")
            except Exception as e:
                pl.a.update({n: v.clone() for n, v in a_keep.items()})
                log(f'sep gamma search failed ({type(e).__name__}: {e}); the R2 steps kept')
            secs['gamma'] = time.time() - t_g
    from quantkit_r3 import sep_l6
    if lev['l6'] and (lev.get('l6_mode') or ('stock',))[0] != 'stock':
        log(f"sep L6 groups: {lev['l6_mode'][0]} (first {lev['l6_mode'][1]} layers apart, {lev['l6_mode'][2]} depth bands){(', factor clamp hi %g' % lev['l6_hi'] if lev.get('l6_hi', 1.6) != 1.6 else '')}")
    if lev['l6'] and sep_l6.enabled():
        n_lay = len(teacher.model.layers)
        gm = {}
        for n in pl.a:
            gm.setdefault(sep_variants.l6_group(n, n_lay, mode=lev.get('l6_mode')), []).append(n)
        pts, best = sep_l6.run(lev, pl, pts, best, measure, last_v, gm, research, t_end, t_ev, max_evals, T, secs, log=log)
    elif lev['l6']:
        t_l6 = time.time()
        n_lay = len(teacher.model.layers)
        gm = {}
        for n in pl.a:
            gm.setdefault(sep_variants.l6_group(n, n_lay, mode=lev.get('l6_mode')), []).append(n)
        need = (lev['l6_iters'] * (1 + len(gm)) + max_evals) * t_ev
        if time.time() + need > t_end:
            log(f"sep L6 skipped: needs ~{need:.0f} s, {t_end - time.time():.0f} s in the levers' budget")
        else:
            a_keep = {n: v.clone() for n, v in pl.a.items()}
            pts_keep, best_keep = (pts, best)
            try:
                fac_tot = {}
                for it in range(lev['l6_iters']):
                    m0 = measure(best['alpha'])
                    base_pt = dict(rows=list(last_v[0]), bytes=m0['bytes'], r=m0['r'])
                    gpts = []
                    for g_, ns in sorted(gm.items()):
                        prev = {n: pl.a[n] for n in ns}
                        for n in ns:
                            pl.a[n] = pl.a[n] * lev['l6_f']
                        mg = measure(best['alpha'])
                        gpts.append(dict(group=g_, members=ns, rows=list(last_v[0]), bytes=mg['bytes']))
                        pl.a.update(prev)
                    fac, tab = sep_variants.alloc_from_slopes(base_pt, gpts, lo=lev.get('l6_lo', 0.6), hi=lev.get('l6_hi', 1.6))
                    for n, f_ in fac.items():
                        pl.a[n] = pl.a[n] * f_
                        fac_tot[n] = fac_tot.get(n, 1.0) * f_
                    log(f"sep L6 slopes pass {it + 1} (x{lev['l6_f']:.2f} at {best['alpha']:.4e}): " + '; '.join((f"{x['group']} dr {x['dr']:+.4f} (SE {x['se']:.4f}) / {x['dB'] / 1000000.0:.2f} MB -> x{x['factor']:.3f}" for x in tab)) + f' ({time.time() - t_l6:.0f} s)')
                    if all((x['factor'] == 1.0 for x in tab)):
                        break
                if all((f_ == 1.0 for f_ in fac_tot.values())):
                    pl.a.update({n: v.clone() for n, v in a_keep.items()})
                    log('sep L6: no group moved; the steps and the search points kept')
                else:
                    pts, best = research('L6')
                    log(f"sep L6 R2: {len(pts)} evals; best alpha {best['alpha']:.5g}: r {best['r']:.4f}, {best['bytes'] / 1000000.0:.1f} MB, expected S {math.exp(best['score']) / 1000000.0:.1f} MB ({time.time() - t_l6:.0f} s)")
            except Exception as e:
                pl.a.update({n: v.clone() for n, v in a_keep.items()})
                pts, best = (pts_keep, best_keep)
                log(f'sep L6 failed ({type(e).__name__}: {e}); the earlier steps kept')
            secs['L6'] = time.time() - t_l6
    return (pts, best)

def _with_lowrate(levers):

    def run(lev, pl, pts, best, measure, last_v, T, remaining, r4_need, eval_times, secs, teacher, log):
        pts, best = levers(lev, pl, pts, best, measure, last_v, T, remaining, r4_need, eval_times, secs, teacher, log)
        from quantkit_r3 import sep_lowrate
        if sep_lowrate.enabled() and math.isfinite(best['score']):
            t_lr = time.time()
            tp = {n: p.detach() for n, p in teacher.named_parameters()}
            best = sep_lowrate.switch(tp, pl, best, measure, T, log=log, ratio=float(_env('SEP_BYTES_RATIO', '0.70')), deadline=time.time() + float(_env('SEP_LOWRATE_SHARE', '0.1')) * max(0.0, remaining() - r4_need[0]))
            secs['lowrate'] = time.time() - t_lr
        return (pts, best)
    return run
run_levers = _with_lowrate(run_levers)
AB_MODULE_STATE = ('PLAIN_FILL', 'PLAIN_MASK', 'POST_ROT', 'ROW_KEEP', 'SCALAR', 'TCQ_CODES', 'TCQ_EST')

def run_sep_freeform(task, base, log, publish_payload, fallback_bytes: float=float('inf'), *, handoff=None,
                     score_ceiling=math.inf) -> bool:
    from quantkit_r3 import sep
    sep.PLAIN_FILL.clear()
    sep.SCALAR.clear()
    try:
        return _run_sep_freeform(task, base, log, publish_payload, fallback_bytes, handoff=handoff,
                                 score_ceiling=score_ceiling)
    finally:
        wait, _BG_WAIT[0] = (_BG_WAIT[0], None)
        if wait is not None:
            try:
                wait()
            except Exception:
                pass
        sep.PLAIN_FILL.clear()
        sep.SCALAR.clear()
        second, _SECOND[0] = (_SECOND[0], None)
        if second is not None and second.proc.is_alive():
            try:
                second.give_up('the sep run ended')
            except Exception:
                pass

def ab_keep(keep_dir: str, payload: Path, meta: dict) -> None:
    try:
        d = Path(keep_dir)
        d.mkdir(parents=True, exist_ok=True)
        dst = d / f"art{meta['gen']}.qkf"
        try:
            os.link(payload, dst)
        except OSError:
            shutil.copyfile(payload, dst)
        with open(d / 'artefacts.jsonl', 'a') as f:
            f.write(json.dumps(dict(meta, file=dst.name, t=time.time()), default=float) + '\n')
    except Exception as e:
        print(f'[sep] ab_keep failed ({type(e).__name__}: {e})', flush=True)
_SECOND = [None]
_BG_WAIT = [None]

class R3SetupError(RuntimeError):
    pass

def _drift_abort_type():
    from quantkit_r3.drift import DriftAbort
    return DriftAbort

def drift_default(cfg: dict, huge: bool) -> bool:
    return not huge and cfg.get('model_type') == 'llama' and (not 49152 <= int(cfg.get('vocab_size') or 0) <= 49280)

def drift_trend(points: list) -> tuple:
    q = [(math.log(p['alpha']), math.log(p['r'] - 1.0), math.log(p['bytes'])) for p in points if math.isfinite(p['r']) and p['r'] > 1.0005 and (p['alpha'] > 0) and (p['bytes'] > 0)]
    if len(q) < 3:
        return (float('nan'), float('nan'))
    mx = sum((x for x, _, _ in q)) / len(q)
    sxx = sum(((x - mx) ** 2 for x, _, _ in q))
    if sxx <= 0:
        return (float('nan'), float('nan'))
    my, mb = (sum((y for _, y, _ in q)) / len(q), sum((b for _, _, b in q)) / len(q))
    return (sum(((x - mx) * (y - my) for x, y, _ in q)) / sxx, -sum(((x - mx) * (b - mb) for x, _, b in q)) / sxx)

def _run_sep_freeform(task, base, log, publish_payload, fallback_bytes: float=float('inf'), *, handoff=None,
                      score_ceiling=math.inf) -> bool:
    from quantkit_r3 import sep, sep_gen, sep_time
    from quantkit_r3.calib import load_calibration
    from quantkit_r3.data import freeform_training_inputs
    from quantkit_r3.e2e_run import host_gb_available
    from quantkit_r3.qat import QATConfig, TeacherCache, batches, collate, train
    from quantkit_r3.qat_run import score_rows
    from transformers import AutoModelForCausalLM
    os.environ.setdefault('SN56_E8', '1')
    cuda = torch.cuda.is_available()
    dev = torch.device('cuda', 0) if cuda else torch.device('cpu')
    big = base.n_params() > float(_env('SEP_BIG_PARAMS', '3e9'))
    huge = base.n_params() > float(_env('SEP_HUGE_PARAMS', '4e9'))
    if big:
        os.environ.setdefault('SEP_HEAD_TAU', str(sep.UNTIED_TAU))
        os.environ.setdefault('SEP_EMB_TAU', str(sep.UNTIED_TAU))
        os.environ.setdefault('SEP_R3_DDP', '1')
    if huge and _env('SN56_PROFILE', 'cand2c') == 'cand2c':
        os.environ.setdefault('SEP_GQ', '1')
        os.environ.setdefault('SEP_STATS_OVERLAP', '1')
        os.environ.setdefault('SEP_PLATEAU', '1')
        os.environ.setdefault('SEP_PLATEAU_TRIGGER', 'room')
        os.environ.setdefault('SEP_PLATEAU_READS', '4')
        os.environ.setdefault('SEP_R4_RESERVE', 'measured')
    aux = _env('SEP_AUX_GPU', 'auto')
    udev = torch.device('cuda', 1) if cuda and torch.cuda.device_count() >= 2 and (aux == '1' or (aux == 'auto' and big)) else dev
    end_margin = float(_env('SEP_END_MARGIN', '120'))
    dl = [task.deadline - end_margin]

    def remaining():
        return dl[0] - time.time()
    if remaining() < float(_env('SEP_MIN_S', '900')):
        log(f'sep: only {remaining():.0f} s before the deadline margin; not starting')
        return False
    work = work_dir(task)
    work.mkdir(parents=True, exist_ok=True)
    from quantkit_r3 import ab_ckpt
    ab = ab_ckpt.Stages.from_env(log)
    secs = {}
    t0 = time.time()

    def empty_cache():
        if cuda:
            torch.cuda.empty_cache()
    train_seed = int(_env('SN56_SEED', '0'))
    tok, examples = freeform_training_inputs(task, train_seed, log, handoff)
    if len(examples) < int(_env('SEP_MIN_EXAMPLES', '100')):
        log(f'sep: {len(examples)} train examples, too few')
        return False
    if ab is not None:
        ab.source(task, examples, int(_env('SN56_SEED', '0')))

    def load():
        m = AutoModelForCausalLM.from_pretrained(str(task.model_dir), dtype=torch.bfloat16, device_map={'': 0} if cuda else None).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        if not cuda:
            m._no_layer_compile = True
        return m
    teacher = load()
    sep.AIM_BIAS = aim_bias(teacher.config.model_type)
    log(f'sep aim bias: {sep.AIM_BIAS:g} ({teacher.config.model_type})')
    slack_mode = _env('SEP_SLACK_LEGACY', 'big')
    from quantkit_r3.data import is_chat
    chat = is_chat(task.dataset_type or {}) or _env('SEP_SLACK_ANY_FORMAT', '0') == '1'
    if chat and (slack_mode == 'all' or (slack_mode == 'big' and big)):
        from quantkit_r3.qat import label_nll_share
        t_s = time.time()
        share = label_nll_share(teacher, examples, float(_env('SN56_CE_TEACHER_NLL', '8')))
        lim = float(_env('SN56_SLACK_SHARE', '0.005'))
        log(f"sep slack check: the teacher gets {share:.2%} of the label positions > {_env('SN56_CE_TEACHER_NLL', '8')} nats wrong (limit {lim:.2%}, {time.time() - t_s:.0f} s)")
        if share >= lim:
            log("sep: slack task (the label-CE path lowers r far below the teacher's): the legacy path instead")
            if handoff is not None:
                handoff.rows = (train_seed, tok, examples)
            del teacher
            return False
    defer = big and _env('SEP_DEFER_STUDENT', '1') == '1'
    student = None if defer else load()
    from quantkit_r3.heads import check
    rows = load_calibration(task.calibration_path)
    check(teacher, torch.tensor([rows[0]['input_ids'][:256]], device=dev))
    knee = task.target.knee if task.target and task.target.knee else 1.04
    cap = task.target.cap if task.target and task.target.cap else 1.08
    curv = task.target.curvature if task.target and task.target.curvature else 2500.0
    T = sep.Target(knee - float(_env('SEP_TEST_MARGIN', '0')), cap - float(_env('SEP_TEST_MARGIN', '0')), curv)
    secs['load'] = time.time() - t0
    log(f"sep: loaded in {secs['load']:.0f} s; {len(examples)} train rows, {len(rows)} calibration rows; knee {T.knee} cap {T.cap}; {remaining():.0f} s to the deadline margin ({end_margin:.0f} s)")
    t0 = time.time()
    names = [n for n, p in teacher.named_parameters() if n.startswith('model.layers.') and p.dim() == 2]
    ntok = int(_env('SEP_TOKENS', '1048576'))
    tied = bool(getattr(teacher.config, 'tie_word_embeddings', False))
    code_untied = not tied and _env('SEP_CODE_UNTIED', '1') == '1'
    cold_scale = 0.0
    if code_untied and teacher.config.model_type == 'qwen2' and task.target and task.target.budget_nats == 0.04:
        try:
            configured = float(_env('SEP_COLD_INPUT_SCALE', '0'))
            if math.isfinite(configured) and configured > 1.0:
                cold_scale = configured
                dl[0] -= COLD_INPUT_RESERVE_SECONDS
        except ValueError:
            log('sep input embedding: invalid SEP_COLD_INPUT_SCALE')
    if _env('SEP_STATS_BATCH', ''):
        sb = int(_env('SEP_STATS_BATCH', '4096'))
    elif big and cuda:
        free = torch.cuda.mem_get_info(dev)[0]
        sb = sep.onepass_batch(teacher.config, free, grams_here=udev == dev)
        log(f'sep stats batch {sb} tokens ({free / 2 ** 30:.1f} GiB free on {dev}; Grams on {udev}, {sep.gram_bytes(teacher.config, code_untied) / 2 ** 30:.1f} GiB planned there)')
    else:
        sb = 4096
    emb_name = next((n for n, p in teacher.named_parameters() if p is teacher.get_input_embeddings().weight))
    project_snapshot = None
    grid = _env('SEP_COLD_PUBLISH_SCALE', '')
    if grid and code_untied and not cold_scale:
        from quantkit_r3.sep_cold_input import publication_transform
        project_snapshot = publication_transform(
            task, base, emb_name, tok, examples, grid, remaining, log,
            full_scale=_env('SEP_COLD_FULL_SCALE', '') or None)
    if ab is not None and ab.kind is not None:
        groups, G, x_head, g_tok = ab.load_stats(udev, dev)
    else:
        bs, got = ([], 0)
        for b in batches(examples, sb, random.Random(1)):
            if got >= ntok:
                break
            bs.append(collate(examples, b, dev))
            got += int(bs[-1][2].sum())
        groups, G, x_head, g_tok = sep.collect_onepass(teacher, bs, names, log=log, gram_device=udev, head_gram=code_untied, embed_stats=emb_name if code_untied else None)
        del bs
    empty_cache()
    G_raw, gq_s = (G, 0.0)
    from quantkit_r3 import sep_gq
    if sep_gq.mode():
        G, gq_s = sep_gq.run(teacher, examples, sb, dev, groups, G, log=log)
        secs['gq'] = gq_s
        empty_cache()
    if student is None:
        student = load()
    secs['stats'] = time.time() - t0
    log(f"sep stats: {secs['stats']:.0f} s for {g_tok} tokens")
    if ab is not None:
        if ab.saving:
            dl[0] += ab.save_stats(groups, G_raw, x_head, g_tok, remaining())
        if ab.kind is not None:
            dl[0] = time.time() + ab.stage_left('after_stats') - gq_s
    del G_raw
    embed = 'model.embed_tokens.weight' if tied else None
    pl = sep.make_plan(teacher, groups, G, g_tok, x_head, embed, log=log, untied_embed=emb_name if code_untied else None)
    del G
    from quantkit_r3 import sep_prior, sep_vocab
    emb_def = sep_prior.emb_default_for(huge, sep_vocab.enabled())
    if huge and emb_def == 1.0:
        log(f'sep step prior: embedding default x{sep_prior.EMB_STEP_MULT:g} not applied (SEP_VOCAB_AUTO chooses the embedding step)')
    sep_prior.apply(pl, len(teacher.model.layers), log, emb_default=emb_def)
    tau_u = float(_env('SEP_EMB_UNSEEN_TAU', str(sep.ROW_TAU)))
    n_cap = emb_name if code_untied else embed
    if n_cap is not None and n_cap in pl.cap and (tau_u > sep.ROW_TAU):
        seen_in = torch.zeros(pl.cap[n_cap].shape[0], dtype=torch.bool)
        for e in examples:
            seen_in[torch.as_tensor(e[0], dtype=torch.long)] = True
        cap_e = pl.cap[n_cap]
        cap_e[~seen_in.to(cap_e.device)] *= tau_u / sep.ROW_TAU
        log(f"sep {('untied' if code_untied else 'tied')} embedding: {int((~seen_in).sum())} of {seen_in.numel()} rows are never in train: cap {tau_u:g} x row rms there (others {sep.ROW_TAU:g})")
    tp = {n: p.detach() for n, p in teacher.named_parameters()}
    lev = lever_defaults(big)
    log(f"sep levers ({('big' if big else 'small')} model): gamma search {lev['gexp'] or 'off'}, L6 {('x%d passes' % lev['l6_iters'] if lev['l6'] else 'off')}, L5 vocab {lev['vocab'] or 'off'} (gate {lev['vocab_gate']}), stage-3 multiplier lr x {lev['lr_mult']:g}")
    if lev['vocab'] == 'mean' and embed is not None:
        t_v = time.time()
        try:
            from quantkit_r3 import sep_variants
            info = sep_variants.vocab_mean(tp, embed, examples, rows, lev['vocab_gate'], log=log)
            log(f"sep L5 vocab ({time.time() - t_v:.1f} s): {info.get('seen_train')} of {info.get('vocab')} tokens in the train data" + (f"; {100 * info['unseen_label_share']:.4f}% of calibration label tokens unseen (gate {100 * info['gate']:.4f}%)" if 'gate' in info else '') + (f" -> on: {info['left_out']} rows decode to their mean ({info['kept']} coded, kind e8mx)" if info.get('on') else ' -> off'))
        except Exception as e:
            sep.PLAIN_FILL.clear()
            log(f'sep L5 vocab failed ({type(e).__name__}: {e}); off')
    elif lev['vocab'] not in (None, 'mean'):
        log(f"sep L5 vocab: V_VOCAB={lev['vocab']} is not supported in the container path (only mean); off")
    if _env('V_FLAT', ''):
        from quantkit_r3 import sep_variants
        sep_variants.flat_alloc(pl, tp, float(_env('V_FLAT', '1')), _env('V_FLAT_OFF', ''), dev, log)
    rms = sorted((float((tp[n].float() / (pl.a[n][:, None].to(tp[n].device) * pl.b[n][None, :].to(tp[n].device))).pow(2).mean().sqrt()) for n in names[::max(1, len(names) // 32)]))
    alpha0 = rms[len(rms) // 2] / float(_env('SEP_CODE_RMS', '2.0'))
    cb = sep.CalibBatches(rows, dev)
    from quantkit_r3 import r3_route
    route = r3_route.Progress(log) if r3_route.enabled(task) else None
    t_rows = cb.losses(teacher)
    if cuda and _env('SEP_COMPILE_EVAL', '1') == '1':
        from quantkit_r3.qat import compile_layers
        compile_layers(student)
    ratio = float(_env('SEP_BYTES_RATIO', '0.70'))
    raw_bytes = 2 * sum((p.numel() for n, p in teacher.named_parameters() if n not in pl.a and (not (tied and n == 'lm_head.weight'))))
    last_v = [None]

    def r_sigma(model):
        with sep.phase('calibration eval'):
            v = cb.losses(model)
        st = sum(t_rows)
        r = sum(v) / st
        last_v[0] = [float(x) for x in v]
        return (r, math.sqrt(sum(((a - r * b) ** 2 for a, b in zip(v, t_rows)))) / st)
    eval_times = []

    def measure(alpha):
        t_m = time.time()
        with sep.phase('sep round'):
            bits, _ = sep.round_all(student, tp, pl, alpha)
        r, sig = r_sigma(student)
        eval_times.append(time.time() - t_m)
        return dict(alpha=alpha, r=r, sigma=sig, bytes=ratio * bits / 8 + raw_bytes)
    from quantkit_r3.ffq import FFWriter
    from quantkit_r3.modelio import LM_HEAD
    from quantkit_r3.rc import SRC
    r4_min = float(_env('SEP_R4_MIN_S', '180'))
    r4_safety = float(_env('SEP_R4_SAFETY', '2.5'))
    r4_need = [max(r4_min, float(_env('SEP_R4_GUESS_S', '90')))]
    r4_max = [0.0]
    r4_bg = [0.0]
    published = dict(score=math.inf)
    gen = [0]
    pub_gen = [None]
    so = work / 'q.so'
    decode_py = Path(__file__).resolve().parents[1] / 'decoder' / 'decode.py'
    async_r4 = _env('SEP_ASYNC_R4', '1') == '1'
    inflight = [None]

    def publish_body(point, fin, raw, label, background):
        t1 = time.time()
        if project_snapshot is not None and point.get('stage') == 'R3' and point.get('allow_projection', True):
            fin = project_snapshot(fin, r4_need[0], label)
        gen[0] += 1
        art = work / f'art{gen[0]}'
        dec = work / f'decoded{gen[0]}'
        shutil.rmtree(art, ignore_errors=True)
        art.mkdir(parents=True)
        try:
            with sep.phase('publish'):
                w = FFWriter(art / 'payload-0000.qkf', workers=16 if background else None)
                for name in base.names:
                    if name == LM_HEAD and base.tied:
                        w.add_zero(name, base.shape(name))
                    elif name in fin and fin[name].get('sc'):
                        w.add_rd(name, sep.sc_levels(fin[name]['p2'], name), fin[name]['row'], fin[name]['col'])
                    elif name in fin and 'tcq' in fin[name]:
                        w.add_tcq(name, fin[name]['p2'], fin[name]['row'], fin[name]['col'], fin[name]['tcq'], rot=fin[name].get('rot'))
                    elif name in fin:
                        w.add_e8(name, None, fin[name]['row'], fin[name]['col'], D=fin[name]['p2'], keep=fin[name].get('keep'), fill=fin[name].get('fill'), rot=fin[name].get('rot'))
                    else:
                        w.add_raw(name, raw[name] if name in raw else base.get(name).to(torch.bfloat16).cpu())
                size = w.close()
            if _env('SEP_ALLOC_LOG', '0') == '1':
                try:
                    from quantkit_r3 import sep_variants
                    log(f'sep alloc {label}: ' + sep_variants.alloc_summary(art / 'payload-0000.qkf', len(teacher.model.layers)))
                except Exception as e:
                    log(f'sep alloc {label}: failed ({type(e).__name__}: {e})')
            t_enc = time.time() - t1
            t2 = time.time()
            with sep.phase('decode check'):
                if not so.exists():
                    subprocess.run(['gcc', '-O3', '-shared', '-fPIC', '-o', str(so), str(SRC)], check=True)
                dec.mkdir(parents=True, exist_ok=True)
                ncpu = len(os.sched_getaffinity(0))
                dthreads = _env('SEP_DECODE_THREADS', str(8 if background else max(8, min(24, ncpu // 2))))
                subprocess.run([sys.executable, str(decode_py), str(art), str(dec)], env=dict(os.environ, QSO=str(so), OMP_NUM_THREADS=dthreads, QDEC_POOL=dthreads), check=True)
                from safetensors.torch import load_file
                bad, seen = (0, set())
                for fn in os.listdir(dec):
                    for name, tt in load_file(str(dec / fn)).items():
                        seen.add(name)
                        if name == LM_HEAD and base.tied:
                            continue
                        want = sep.decoded_of(fin[name]).float() if name in fin else (raw[name] if name in raw else base.get(name)).cpu().float()
                        bad += int(not torch.equal(tt, want.to(torch.bfloat16).cpu()))
                bad += sum((1 for n in base.names if n not in seen and (not (n == LM_HEAD and base.tied))))
            t_dec = time.time() - t2
        finally:
            shutil.rmtree(dec, ignore_errors=True)
        if not background or label == 'R2':
            r4_max[0] = max(r4_max[0], t_enc + t_dec)
            r4_need[0] = max(r4_min, r4_safety * r4_max[0])
        else:
            r4_bg[0] = max(r4_bg[0], t_enc + t_dec)
        sc = sep.score(size, point['r'], point['sigma'], T)
        tie = point.get('tie_dr') is not None and sc <= published['score'] + 1e-06 and (point['r'] < published.get('r', math.inf) - point['tie_dr'])
        keep = bad == 0 and (sc < published['score'] or tie) and size < fallback_bytes and sc < score_ceiling
        meta = dict(gen=gen[0], label=label, size=size, r=point['r'], sigma=point['sigma'], alpha=point['alpha'], est=point.get('bytes'), corr=point.get('corr'), stage=point.get('stage'), published=keep, background=background, t_enc=t_enc, t_dec=t_dec)
        if bad == 0 and _env('SN56_AB_KEEP_DIR', ''):
            ab_keep(_env('SN56_AB_KEEP_DIR', ''), art / 'payload-0000.qkf', meta)
        if keep and ab is not None and ab.saving:
            ab.keep_payload(art / 'payload-0000.qkf', label, gen[0], meta)
        secs[f'R4 {label}'] = t_enc + t_dec
        log(f"sep R4 {label}: {size} B ({size / 1000000.0:.1f} MB) at r {point['r']:.4f} (sigma {point['sigma']:.4f}), expected S {(math.exp(sc) / 1000000.0 if math.isfinite(sc) else float('inf')):.1f} MB; encode {t_enc:.0f} s, decode + check {t_dec:.0f} s{(' (in the background)' if background else '')}, {bad} tensors differ -> {('publishing' if keep else 'not better, kept the earlier one')}")
        if keep:
            publish_payload(art / 'payload-0000.qkf')
            published.update(score=sc, bytes=size, r=point['r'], sigma=point['sigma'], label=label, alpha=point['alpha'], stage=point.get('stage'), est=point.get('bytes'))
            pub_gen[0] = gen[0]
        shutil.rmtree(art, ignore_errors=True)
        return keep

    def publish_wait():
        job, inflight[0] = (inflight[0], None)
        if job is not None:
            t_w = time.time()
            job[0].join()
            if time.time() - t_w > 1.0:
                log(f'sep R4: waited {time.time() - t_w:.0f} s for the background publish ({job[2]})')

    def published_view():
        job = inflight[0]
        if job is None:
            return published
        if not job[0].is_alive():
            publish_wait()
            return published
        pt = job[1]
        sc = sep.score(pt['bytes'] * pt.get('corr', 1.0), pt['r'], pt['sigma'], T)
        if not sc < published['score']:
            return published
        return dict(published, score=sc, r=pt['r'], sigma=pt['sigma'], label=job[2], alpha=pt['alpha'], stage=pt.get('stage'), est=pt.get('bytes'), bytes=pt['bytes'] * pt.get('corr', 1.0))

    def publish(point, fin, label, background=False):
        publish_wait()
        sd = {n: p.detach() for n, p in student.state_dict().items()}
        raw = {n: sd[n].to(torch.bfloat16).cpu() for n in base.names if n not in fin and n in sd and (not (n == LM_HEAD and base.tied))}
        del sd
        # Freeze the choice for the encoder thread even if another segment starts.
        if route is not None:
            point = dict(point, allow_projection=route.allow)
        if not (background and async_r4):
            return publish_body(point, fin, raw, label, False)
        import threading

        def run():
            try:
                publish_body(point, fin, raw, label, True)
            except Exception as e:
                log(f'sep R4 {label} (background) failed ({type(e).__name__}: {e}); the published file stays')
        th = threading.Thread(target=run, name='sep-r4', daemon=True)
        inflight[0] = (th, point, label, time.time())
        th.start()
        return None
    _BG_WAIT[0] = publish_wait

    def state_at(alpha):
        _, kept = sep.round_all(student, tp, pl, alpha, keep=True)
        return sep.attach_fill({n: dict(p2=kept[n].cpu(), row=sep.row_steps(pl, n, alpha).cpu(), col=pl.b[n].cpu()) for n in kept})
    t0 = time.time()
    if ab is not None and ab.resumes('after_r2', 'r3'):
        r2s = ab.load_r2()
        for k_ in ('a', 'b', 'cap', 'floor'):
            got_ = getattr(pl, k_)
            for n_, v_ in r2s['plan'][k_].items():
                got_[n_] = v_.to(got_[n_].device if n_ in got_ else dev)
        for k_ in AB_MODULE_STATE:
            getattr(sep, k_).clear()
            getattr(sep, k_).update(r2s['module'].get(k_, {}))
        sep.TCQ_MULT[0] = float(r2s['module'].get('TCQ_MULT', 1.0))
        pts, best, n_r2 = (r2s['pts'], r2s['best'], r2s['n_r2'])
        eval_times[:] = r2s['eval_times']
        secs.update(r2s['secs'])
        last_v[0] = r2s['last_v']
        gen[0], r4_need[0], r4_max[0] = (r2s['gen'], r2s['r4_need'], r2s['r4_max'])
        if r2s['pub_gen'] is not None and (not ab.republish(r2s['pub_gen'], publish_payload, _env('SN56_AB_KEEP_DIR', ''), log)):
            log('ab: the saved R2 payload is missing: nothing in the output until a new publish (the published point is restored)')
        published.clear()
        published.update(r2s['published'])
        pub_gen[0] = r2s['pub_gen']
        dl[0] = time.time() + ab.stage_left('after_r2')
        if ab.saving:
            ab.inherit_r2()
        log(f"ab resume after_r2: {n_r2} R2 evals restored; best alpha {best['alpha']:.5g}: r {best['r']:.4f}, {best['bytes'] / 1000000.0:.1f} MB; published {published.get('label')}; {remaining():.0f} s to the deadline margin (as saved)")
        del r2s
    else:
        pts = []
        win = float(_env('SEP_R2_SHARE', '0.4')) * max(0.0, remaining() - r4_need[0])
        sep.search_flow(measure, float(_env('SEP_FIRST_FACTOR', '0.5')) * alpha0, T, time.time() + win, log=log, max_evals=int(_env('SEP_EVALS', '10')), pts=pts, label='R2')
        secs['R2'] = time.time() - t0
        n_r2 = len(pts)
        best = min(pts, key=lambda p: p['score'])
        log(f"sep R2: {len(pts)} evals in {secs['R2']:.0f} s; best alpha {best['alpha']:.5g}: r {best['r']:.4f}, {best['bytes'] / 1000000.0:.1f} MB, expected S {(math.exp(best['score']) / 1000000.0 if math.isfinite(best['score']) else float('inf')):.1f} MB")
        pts, best = run_levers(lev, pl, pts, best, measure, last_v, T, remaining, r4_need, eval_times, secs, teacher, log)
        if math.isfinite(best['score']) and remaining() > r4_need[0]:
            fin = state_at(best['alpha'])
            publish(best, fin, 'R2', background=_env('SEP_R2_PUBLISH_BG', '0') == '1')
            del fin
        else:
            log('sep R2: no point passes the cap (or no time to publish); nothing published from R2')
        if ab is not None and ab.saving:
            publish_wait()
            dl[0] += ab.save_r2(dict(plan={k_: {n_: v_.detach().cpu().clone() for n_, v_ in getattr(pl, k_).items()} for k_ in ('a', 'b', 'cap', 'floor')}, module=dict({k_: {n_: ab_ckpt._cpu(v_) for n_, v_ in getattr(sep, k_).items()} for k_ in AB_MODULE_STATE}, TCQ_MULT=float(sep.TCQ_MULT[0])), pts=pts, best=best, n_r2=n_r2, eval_times=list(eval_times), secs=dict(secs), last_v=last_v[0], gen=gen[0], r4_need=r4_need[0], r4_max=r4_max[0], published=dict(published), pub_gen=pub_gen[0]), remaining())
    t0 = time.time()
    target_r = best.get('aim', T.knee)
    t_eval = max(1.0, secs['R2'] / max(1, n_r2))
    reserve = r4_need[0] + 6 * 1.2 * t_eval
    sec = max(0.0, remaining() - reserve)
    if _env('SEP_R3_SECONDS', ''):
        sec = min(sec, float(_env('SEP_R3_SECONDS', '0')))
    rs3, rs3_train = (None, None)
    if ab is not None and ab.resumes('r3'):
        rs3, rs3_train = ab.load_snapshot()
        sec, reserve, t_eval, target_r = (rs3['sec'], rs3['reserve'], rs3['t_eval'], rs3['target_r'])
        published.clear()
        published.update(rs3['published'])
        if rs3['pub_gen'] is not None and rs3['pub_gen'] != pub_gen[0]:
            ab.republish(rs3['pub_gen'], publish_payload, _env('SN56_AB_KEEP_DIR', ''), log)
        pub_gen[0], gen[0], r4_need[0], r4_max[0] = (rs3['pub_gen'], rs3['gen'], rs3['r4_need'], rs3['r4_max'])
        secs.update(rs3['secs'])
        eval_times[:] = rs3['eval_times']
        r4_bg[0] = rs3.get('r4_bg', r4_bg[0])
        dl[0] = time.time() + rs3['left']

    def res_meas():
        return sep_time.reserve_measured(r4_max[0], r4_bg[0], t_eval, r4_need[0])

    def res_now():
        if sep_time.reserve_mode() != 'measured' or published.get('stage') != 'R3':
            return reserve
        job = inflight[0]
        run_s = time.time() - job[3] if job is not None and job[0].is_alive() else None
        return min(reserve, res_meas() + sep_time.inflight_extra(r4_max[0], r4_bg[0], r4_need[0], run_s))

    def r4_mid():
        if sep_time.reserve_mode() != 'measured':
            return r4_need[0]
        return res_meas() - 2 * 1.2 * t_eval
    sec_ext = [0.0 if rs3 is None else rs3.get('sec_ext', 0.0)]

    def extend_window(end_left):
        nonlocal sec
        if sep_time.reserve_mode() != 'measured' or sec_ext[0] > 0:
            return 0.0
        ext = max(0.0, reserve - res_meas()) if end_left < reserve + 30.0 else 0.0
        if ext > 0:
            sec += ext
            sec_ext[0] = ext
            log(f'sep R3 reserve (measured): R4 {max(r4_max[0], r4_bg[0]):.0f} s measured -> reserve {res_meas():.0f} s once an R3 file is published (full {reserve:.0f} s until then); window +{ext:.0f} s')
        return ext
    if sec <= float(_env('SEP_R3_MIN_S', '60')) or not math.isfinite(best['score']):
        log(f'sep R3 skipped ({sec:.0f} s window)')
        publish_wait()
        return bool(published.get('label'))
    from quantkit_r3 import sep_ddp
    u_home = [udev]
    if rs3 is not None and (rs3['ddp'] and (not sep_ddp.wanted(cuda)) or (rs3['phase'] == 0 and rs3['ddp'] != sep_ddp.wanted(cuda))):
        raise RuntimeError(f"ab resume: the snapshot was taken with {('two ranks' if rs3['ddp'] else 'one rank')}; set SEP_R3_DDP={('1' if rs3['ddp'] else '0')} (and two GPUs / SEP_R3_DDP_CPU=1) to continue it")
    if sep_ddp.wanted(cuda) and (rs3 is None or rs3['ddp']):
        for g_ in pl.groups.values():
            g_.U = g_.U.cpu()
        empty_cache()
        if cuda:
            log(f'sep R3 DDP: factors in host memory; GPU 1 holds {torch.cuda.memory_allocated(1) / 2 ** 30:.1f} GiB of this process')
        _SECOND[0] = sep_ddp.start(task, int(_env('SN56_SEED', '0')), str(work / 'ddp'), not cuda, log)
        if _SECOND[0] is not None:
            u_home[0] = torch.device('cpu')
    a3 = sep.coarse_alpha(pts, best, target_r)
    mult = _env('SEP_R3_ALPHA_MULT', '')
    auto = _env('SEP_R3_AUTO', '0') == '1' and (not mult)
    if rs3 is not None:
        auto = rs3['auto']
    if not auto:
        a3 = best['alpha'] * float(mult or '1.175')
    anchored = False
    d_start = _env('SEP_R3_START_D', '0.005' if big else '0.014')
    if rs3 is not None:
        a3, anchored = (rs3['a3'], rs3['anchored'])
    elif not auto and (not mult) and d_start and math.isfinite(best['r']):
        try:
            for g_ in pl.groups.values():
                g_.U = g_.U.to(u_home[0])
            student.eval()
            t_g = time.time()
            grid = [float(x) for x in _env('SEP_R3_START_GRID', '1.10,1.175,1.25,1.325').split(',') if x.strip()]
            got = [measure(best['alpha'] * m_) for m_ in grid]
            fit_pts = [(math.log(q['alpha']), math.log(q['r'] - 1.0)) for q in got + [p for p in pts if p.get('stage') == 'R2'] if math.isfinite(q['r']) and q['r'] > 1.0005]
            n_f = len(fit_pts)
            mx = sum((x for x, _ in fit_pts)) / n_f
            my = sum((y for _, y in fit_pts)) / n_f
            sxx = sum(((x - mx) ** 2 for x, _ in fit_pts))
            p_f = sum(((x - mx) * (y - my) for x, y in fit_pts)) / sxx if sxx > 0 else float('nan')
            r_s = target_r + float(d_start)
            lo, hi = (float(_env('SEP_R3_START_LO', '1.05')), float(_env('SEP_R3_START_HI', '1.40')))
            if math.isfinite(p_f) and p_f > 0:
                a_f = math.exp(mx + (math.log(r_s - 1.0) - my) / p_f)
                a3 = min(max(a_f, lo * best['alpha']), hi * best['alpha'])
                anchored = True
            log(f'sep R3 anchored start ({time.time() - t_g:.0f} s): ' + ', '.join((f"{q['alpha'] / best['alpha']:.3f}x r {q['r']:.4f}" for q in got)) + f"; fit p {p_f:.2f} over {n_f} points; aim {target_r:.4f} + {float(d_start):.4f} -> {a3 / best['alpha']:.3f} x the best")
        except Exception as e:
            log(f"sep R3 anchored start failed ({type(e).__name__}: {e}); {a3 / best['alpha']:.3f} x the best")
        sec = max(0.0, min(sec, remaining() - reserve))
    curves = sep.r3_curves([p for p in pts if p.get('stage') == 'R2'], best['alpha'])

    def corr_of_r2():
        return published['bytes'] / best['bytes'] if published.get('bytes') and published.get('alpha') == best['alpha'] else 1.0
    r2_pending = inflight[0] is not None and rs3 is None
    if auto and r2_pending:
        publish_wait()
        r2_pending = False
    corr = corr_of_r2()
    if rs3 is not None:
        corr = rs3['corr']
    if auto and rs3 is None:
        g = sep.r3_choose(curves[0], curves[1], curves[2], sep.r3_share(sep.R3_PRIOR_SHARE, sep.R3_PRIOR_T, sec), T, 0.7 * best['alpha'], 2.5 * best['alpha'], bytes_corr=corr)
        if g:
            a3 = g[0]
        log(f"sep R3 auto: first guess {a3:.4e} ({a3 / best['alpha']:.3f} x the best)" + (f', predicted r {g[1]:.4f} at {g[2] / 1000000.0:.1f} MB' if g else ", nothing passes with the prior: the flow's alpha"))
    v_start = [None]
    from quantkit_r3 import sep_latent
    if sep_latent.mode() != 'off':
        for line in sep_latent.estimate_lines(student.config):
            log(line)
    _dm = _env('SEP_DRIFT', 'auto')
    if _dm == 'auto':
        try:
            _cf = json.loads((Path(task.model_dir) / 'config.json').read_text())
        except (OSError, ValueError):
            _cf = {}
        _dm = '1' if drift_default(_cf, huge) else '0'
    drift_on = _dm == '1'
    drift_smp, drift_moved = ([], [None])
    if drift_on:
        _b = int(_env('SEP_DRIFT_TOKENS', '262144'))
        for j in random.Random(5).sample(range(len(examples)), len(examples)):
            if sum((int(x.numel()) for x in drift_smp)) >= _b:
                break
            drift_smp.append(torch.as_tensor(examples[j][0], dtype=torch.long)[None])
        d_p, d_q = drift_trend([p for p in pts if p.get('stage') == 'R2'])
        log(f'sep drift on ({len(drift_smp)} samples); R2 trend: ln(r - 1) slope {d_p:.2f}, ln(bytes) slope {d_q:.2f} per ln(alpha)')
    drift_st = dict(off=False, deadline=None)
    drift_max_s = float(_env('SEP_DRIFT_MAX_S', '300' if huge else '900'))
    drift_aux = udev if cuda and udev != dev else None

    def free_bytes(d_):
        if _env('SEP_DRIFT_FREE_GB', ''):
            return float(_env('SEP_DRIFT_FREE_GB', '0')) * 2 ** 30
        if d_ is None or d_.type != 'cuda':
            return None
        return float(torch.cuda.mem_get_info(d_)[0])

    def drift_codes(alpha, kept_):
        from quantkit_r3 import drift as _drift
        u_dev = {k_: g_.U.device for k_, g_ in pl.groups.items()}
        k_dev = {n_: v_.device for n_, v_ in kept_.items()}
        if cuda:
            for g_ in pl.groups.values():
                g_.U = g_.U.cpu()
            for n_ in kept_:
                kept_[n_] = kept_[n_].cpu()
        gc.collect()
        empty_cache()
        smp = _drift.bucket(drift_smp, int(_env('SEP_DRIFT_BATCH_TOKENS', '16384')))
        need = _drift.estimate_need(teacher, tp, pl, smp)
        aux_ok = drift_aux is not None and _SECOND[0] is None and (_env('SEP_DRIFT_DEV', 'auto') != 'dev')
        pl_ = _drift.place(need, free_bytes(dev), free_bytes(drift_aux) if aux_ok else None, headroom=float(_env('SEP_DRIFT_HEADROOM_GB', '2')) * 2 ** 30, cache=_env('SEP_DRIFT_CACHE', 'auto'), gram=_env('SEP_DRIFT_DEV', 'auto'))
        gdev = drift_aux if pl_['gram_aux'] else None
        log(f"sep drift memory: caches {need['cache'] / 2 ** 30:.1f} GiB ({need['tokens']} tokens in {len(smp)} batches of <= {need['batch']}), layer call {need['act'] / 2 ** 30:.1f} GiB, Grams {need['gram'] / 2 ** 30:.1f} GiB (width {need['i_max']}) -> caches in {('host memory' if pl_['host_cache'] else 'GPU memory')}, Grams on {gdev or dev}" + (f'; {free_bytes(dev) / 2 ** 30:.1f} GiB free on {dev}' if free_bytes(dev) is not None else ''))
        o_ = _drift.drift_reround(student, teacher, tp, pl, alpha, smp, residual=_env('SEP_DRIFT_RES', '1') == '1', drift=True, rescale=False, damp=float(_env('SEP_DRIFT_DAMP', '0.01')), log=log, batch_tokens=0, cache_dev=torch.device('cpu') if pl_['host_cache'] else None, gram_dev=gdev, codes_dev=torch.device('cpu') if cuda else None, deadline=drift_st['deadline'])
        codes = {n_: v_['p2'] for n_, v_ in o_.items()}
        del o_
        for n_, v_ in codes.items():
            kept_[n_] = v_
        for n_ in kept_:
            kept_[n_] = kept_[n_].to(k_dev.get(n_, dev))
        for k_, g_ in pl.groups.items():
            g_.U = g_.U.to(u_dev[k_])
        empty_cache()
        return codes

    def reround(kept_, alpha):
        kept_.clear()
        gc.collect()
        empty_cache()
        for g_ in pl.groups.values():
            g_.U = g_.U.to(u_home[0])
        kept_.update(sep.round_all(student, tp, pl, alpha, keep=True)[1])

    def drift_start(alpha, kept_):
        from quantkit_r3 import drift as _drift
        code_b = lambda k: sum((sep.kind_bits(n, k[n]) for n in k)) / 8
        t_d = time.time()
        drift_st['deadline'] = t_d + drift_max_s
        r_0, _ = r_sigma(student)
        b_0 = code_b(kept_)
        codes_a = drift_codes(alpha, kept_)
        t_1 = time.time() - t_d
        r_1, _ = r_sigma(student)
        b_1 = code_b(kept_)
        kap = (r_1 - 1.0) / max(r_0 - 1.0, 1e-09)
        q_p = d_q / d_p if math.isfinite(d_p) and d_p > 0 and math.isfinite(d_q) and (d_q > 0) else 1.0 / 3.0
        b_eq = b_1 * kap ** q_p if kap > 0 else b_1
        log(f'sep drift at {alpha:.5g}: r {r_0:.4f} -> {r_1:.4f} ((r-1) x {kap:.3f}), codes {b_0 / 1000000.0:.1f} -> {b_1 / 1000000.0:.1f} MB (at the stock r about {b_eq / 1000000.0:.1f} MB)')
        if not (r_1 < r_0 and b_eq < b_0):
            log('sep drift: not better than the stock codes at this alpha -> stock codes')
            reround(kept_, alpha)
            return (kept_, alpha)
        left = drift_st['deadline'] - time.time()
        if _env('SEP_DRIFT_ADJUST', '1') == '1' and 0.3 < kap < 0.97 and (left < t_1):
            log(f'sep drift: no time for the coarser start ({left:.0f} s of SEP_DRIFT_MAX_S {drift_max_s:.0f} left, one pass took {t_1:.0f} s) -> drift codes kept at {alpha:.5g}')
            return (kept_, alpha)
        if _env('SEP_DRIFT_ADJUST', '1') == '1' and 0.3 < kap < 0.97:
            p_eff = max(float(_env('SEP_DRIFT_P', '1.8')), d_p if math.isfinite(d_p) else 0.0)
            a_new = alpha * min(float(_env('SEP_DRIFT_ADJ_MAX', '1.25')), kap ** (-1.0 / p_eff))
            reround(kept_, a_new)
            capped = None
            try:
                drift_codes(a_new, kept_)
            except _drift.DriftAbort as e:
                capped = str(e)
            r_2 = math.inf if capped else r_sigma(student)[0]
            tol = float(_env('SEP_DRIFT_ADJ_TOL', '0.002'))
            if capped:
                log(f'sep drift: the coarser start x{a_new / alpha:.3f} stopped ({capped}) -> drift codes at {alpha:.5g}')
            elif r_2 <= r_0 + tol:
                log(f'sep drift: start moved {alpha:.5g} -> {a_new:.5g} (x{a_new / alpha:.3f}): r {r_2:.4f} (stock start {r_0:.4f})')
                drift_moved[0] = a_new
                return (kept_, a_new)
            else:
                log(f'sep drift: x{a_new / alpha:.3f} overshoots (r {r_2:.4f} > stock {r_0:.4f} + {tol:g}) -> drift codes at {alpha:.5g}')
            reround(kept_, alpha)
            _drift.write_codes(student, pl, alpha, codes_a)
            for n_, v_ in codes_a.items():
                kept_[n_] = v_.to(kept_[n_].device)
        log(f'sep drift: drift codes kept at {alpha:.5g} ({time.time() - t_d:.0f} s of SEP_DRIFT_MAX_S {drift_max_s:.0f})')
        return (kept_, alpha)

    def stock_codes(alpha):
        why = ''
        for k_, home in enumerate((u_home[0], torch.device('cpu'))):
            gc.collect()
            empty_cache()
            try:
                for g_ in pl.groups.values():
                    g_.U = g_.U.to(home)
                return sep.round_all(student, tp, pl, alpha, keep=True)[1]
            except Exception as e:
                why = f'{type(e).__name__}: {e}'
            log(f'sep stock codes at {alpha:.5g} failed ({why})' + ('; again with the factors in host memory' if k_ == 0 else ''))
        raise R3SetupError(why)
    lat_names, lat_bits0 = ([], [0.0])
    lat_seg = [0]

    def setup_codes(alpha):
        from quantkit_r3 import sep_tcq
        sep_tcq.arm(drift_on, log)
        for g_ in pl.groups.values():
            g_.U = g_.U.to(u_home[0])
        _, kept_ = sep.round_all(student, tp, pl, alpha, keep=True)
        if drift_on and (not drift_st['off']):
            why, t_f = (None, time.time())
            try:
                kept_, alpha = drift_start(alpha, kept_)
            except Exception as e:
                why = ('skipped (' if isinstance(e, _drift_abort_type()) else 'failed (') + f'{type(e).__name__}: {e})'
            if why is not None:
                drift_st['off'] = True
                drift_moved[0] = None
                kept_ = None
                log(f'sep drift {why} after {time.time() - t_f:.0f} s; stock codes (drift off for the rest of R3)')
                kept_ = stock_codes(alpha)
        r_s, s_s = r_sigma(student)
        v_start[0] = last_v[0]
        b_s = ratio * (sum((sep.kept_bits(n, kept_[n]) for n in kept_)) + sum((8 * 2 * (pl.a[n].numel() + pl.b[n].numel()) for n in pl.a))) / 8 + raw_bytes
        ql_ = sep.wrap_steps(student, kept_, pl, alpha)
        if lat_seg[0] >= int(_env('SEP_R3_LAT_FROM_SEG', '0')):
            lat_names[:] = sep_latent.attach(ql_, tp, log=log)
        else:
            lat_names[:] = []
            log(f"sep latent: R3 start {lat_seg[0]} stays multipliers-only (SEP_R3_LAT_FROM_SEG {_env('SEP_R3_LAT_FROM_SEG', '0')})")
        lat_seg[0] += 1
        lat_bits0[0] = sum((sep.code_bits(kept_[n]) for n in lat_names))
        if udev == dev:
            for g_ in pl.groups.values():
                g_.U = g_.U.cpu()
        empty_cache()
        return (kept_, r_s, s_s, b_s, ql_)

    def pick_start(a_c, share, tag):
        k = int(_env('SEP_R3_TRIES', '5'))
        spread = float(_env('SEP_R3_SPREAD', '0.03'))
        if k <= 1:
            return a_c
        for g_ in pl.groups.values():
            g_.U = g_.U.to(u_home[0])
        student.eval()
        res = []
        for j in range(k):
            a = a_c * (1.0 + spread * (2.0 * j / (k - 1) - 1.0))
            m_ = measure(a)
            rp = 1.0 + (m_['r'] - 1.0) * (1.0 - share)
            res.append((sep.score(m_['bytes'] * corr, rp, math.hypot(m_['sigma'], sep.R3_PRED_ERR), T), a, m_['r']))
        best_ = min(res)
        log(f'sep R3 start tries ({tag}): ' + ', '.join((f"{a / best['alpha']:.3f}x r {r:.4f}" for _, a, r in sorted(res, key=lambda x: x[1]))) + (f' -> {best_[1]:.4e}' if math.isfinite(best_[0]) else ' -> none passes: the centre'))
        return best_[1] if math.isfinite(best_[0]) else a_c
    if auto and rs3 is None:
        a3 = pick_start(a3, sep.r3_share(sep.R3_PRIOR_SHARE, sep.R3_PRIOR_T, sec), 'prior')
    ladder = dict(on=_env('SEP_LADDER', '1') == '1' and (not auto), cands=[], evs=[], steps=0, max=int(_env('SEP_LADDER_MAX', '2')), force=_env('SEP_LADDER_FORCE', '0') == '1')
    if rs3 is not None:
        ladder.update({k_: v_ for k_, v_ in rs3['ladder'].items() if not (k_ == 'max' and _env('SEP_LADDER_MAX', '') or (k_ == 'force' and _env('SEP_LADDER_FORCE', '')))})
    elif ladder['on']:
        for g_ in pl.groups.values():
            g_.U = g_.U.to(dev if _SECOND[0] is None else u_home[0])
        student.eval()
        t_c = time.time()
        alphas = {round(best['alpha'] * float(x), 12) for x in _env('SEP_LADDER_MULTS', '1.25,1.40,1.60,1.80,2.00').split(',') if x.strip()}
        alphas |= {round(a3 * float(x), 12) for x in _env('SEP_LADDER_REL', '1.15,1.35').split(',') if x.strip()}
        for a_ in sorted(alphas):
            if a_ > a3 * 1.01:
                ladder['cands'].append(measure(a_))
        if _env('SEP_RESCUE', '1') == '1':
            ladder['fine'] = [measure(a3 * float(x)) for x in _env('SEP_RESCUE_MULTS', '0.90,0.95').split(',') if x.strip()]
        log(f'sep R3 ladder candidates ({time.time() - t_c:.0f} s): ' + (', '.join((f"{c['alpha'] / best['alpha']:.3f}x r {c['r']:.4f} {c['bytes'] * corr / 1000000.0:.1f} MB" for c in ladder['cands'])) or 'none') + '; rescue: ' + (', '.join((f"{c['alpha'] / best['alpha']:.3f}x r {c['r']:.4f} {c['bytes'] * corr / 1000000.0:.1f} MB" for c in ladder.get('fine', []))) or 'none'))
        ladder['on'] = bool(ladder['cands']) or bool(ladder.get('fine'))
    if r2_pending:
        t_w = time.time()
        publish_wait()
        corr = corr_of_r2()
        reserve = r4_need[0] + 6 * 1.2 * t_eval
        sec = max(0.0, remaining() - reserve)
        if _env('SEP_R3_SECONDS', ''):
            sec = min(sec, float(_env('SEP_R3_SECONDS', '0')))
        log(f'sep R2 publish (background) overlapped the R3 start measurements; waited {time.time() - t_w:.0f} s at the R3 setup; corr {corr:.4f}, R4 reserve {reserve:.0f} s')
    setup_alpha = [a3 if rs3 is None else rs3['setup_alpha']]
    if rs3 is not None and rs3.get('plan_r3'):
        for k_ in ('a', 'b'):
            for n_, v_ in rs3['plan_r3'][k_].items():
                getattr(pl, k_)[n_] = v_.to(getattr(pl, k_)[n_].device)
    if rs3 is not None:
        drift_st['off'] = rs3.get('drift_off', drift_st['off'])
    ladder.setdefault('plat', dict(steps=0, hist=[], kappa=None, t_setup0=None, t_setup=None, eval_every=None, said=None))
    t_su = time.time()
    try:
        kept, r_start, s_start, bytes3, ql = setup_codes(setup_alpha[0])
        if rs3 is None:
            ladder['plat']['t_setup0'] = time.time() - t_su
    except R3SetupError as e:
        log(f'sep R3 skipped: no codes at {setup_alpha[0]:.5g} ({e}); the published file stays')
        publish_wait()
        return bool(published.get('label'))
    if drift_moved[0]:
        a3, drift_moved[0] = (drift_moved[0], None)
    if rs3 is not None:
        a3 = rs3['a3']
        log(f"ab resume R3: phase {rs3['phase']} alpha {a3:.6g}; start r re-measured {r_start:.6f} vs saved {rs3['r_start']:.6f}, bytes {bytes3:.0f} vs {rs3['bytes3']:.0f}")
        r_start, s_start, bytes3, v_start[0], last_v[0] = (rs3['r_start'], rs3['s_start'], rs3['bytes3'], rs3['v_start'], rs3['last_v'])
    r3_ours = _env('SEP_R3_MODE', 'ours') == 'ours'
    train_tok = sum((len(e[0]) for e in examples))
    if r3_ours:
        bt = int(_env('SEP_BATCH', '0')) or 2048
        max_steps = 10 ** 9
        sep.MULT_LIMIT = (0.8, 1.25)
        os.environ.setdefault('SN56_CE_TEACHER_NLL', '8')
    else:
        cfg_m = student.config
        free = torch.cuda.mem_get_info(dev)[0] if cuda else 8 * 2 ** 30
        per_tok = 16 * cfg_m.vocab_size + 48 * cfg_m.hidden_size * cfg_m.num_hidden_layers
        bt = int(_env('SEP_BATCH', '0')) or int(min(16384, max(1024, 0.4 * free / per_tok)))
        max_steps = max(1, int(4 * train_tok / bt))
    if _env('SEP_R3_MAX_STEPS', ''):
        max_steps = int(_env('SEP_R3_MAX_STEPS', '0'))
    lr_floor = float(_env('SEP_LR_FLOOR', '0.02'))

    def r3_cfg(seconds, steps=10 ** 9):
        common = dict(seconds=seconds, max_steps=steps, lr=0.0001, lr_scale_mult=lev['lr_mult'], compile_layers=cuda, batch_tokens=bt, accum=int(_env('SEP_ACCUM', '1')), train_vocab=False, train_bias=_env('SEP_TRAIN_RAW', '0') == '1', ce_weight=float(_env('SEP_CE', '0' if big else '0.2')))
        if r3_ours:
            return QATConfig(**common, lr_rest=float(_env('SEP_LR_REST', '0')), warmup=0.02, floor=lr_floor, betas=(0.9, 0.98), clip=1.0, prompt_kl=float(_env('SN56_PKL', '0.3')))
        return QATConfig(**common, lr_rest=float(_env('SEP_LR_REST', '0')), warmup=0.0, floor=1.0, betas=(0.9, 0.999), clip=1000000000.0, prompt_kl=float(_env('SN56_PKL', '0')))
    log(f"sep R3: alpha {a3:.5g} ({a3 / best['alpha']:.3f} x the best, {('auto' if auto else 'anchored' if anchored else 'fixed multiple')}), start r {r_start:.4f}, about {bytes3 / 1000000.0:.1f} MB; {len(ql)} matrices, {sec:.0f} s window, batches of {bt} tokens, {('ours' if r3_ours else 'the flow')} settings" + (f', lr floor {lr_floor:g}' if r3_ours else ''))
    curve = [(0.0, r_start)] if rs3 is None else [tuple(x) for x in rs3['curve']]
    sdir = work / (f'steps_{a3:.6e}' + ('_ours' if r3_ours else ''))
    probe = dict(on=auto, t=min(450.0, max(120.0, 0.125 * sec)), done=False, switch=None, pts=[])
    if rs3 is not None:
        probe.update(rs3['probe'])
    t_train0 = [time.time()]
    t_r3 = [time.time()]
    ck_every = int(_env('SEP_CKPT_EVERY', '500'))
    eval_every = float(_env('SEP_EVAL_EVERY', '300' if big else '600'))
    mid_publish = _env('SEP_R3_PUBLISH', '1') == '1'
    nxt = [time.time() + eval_every]
    n_step = [0 if rs3 is None else rs3['n_step']]
    phase = [0 if rs3 is None else rs3['phase']]
    tot_step = [0 if rs3 is None else rs3['tot_step']]
    train_secs = [sec if rs3 is None else rs3['train_seconds']]
    ddp_on = [False]
    hk = None if ab is None else dict(save=None, want=False)

    def publishing():
        return inflight[0] is not None and inflight[0][0].is_alive()

    def ab_save(tst):
        if publishing():
            ab.retry = True
            return
        now = time.time()
        ab.save_snapshot(dict(phase=phase[0], setup_alpha=setup_alpha[0], a3=a3, anchored=anchored, auto=auto, corr=corr, bytes3=bytes3, r_start=r_start, s_start=s_start, v_start=v_start[0], last_v=last_v[0], curve=list(curve), n_step=n_step[0], tot_step=tot_step[0], ladder=dict(ladder), probe=dict(probe), published=dict(published), pub_gen=pub_gen[0], gen=gen[0], r4_need=r4_need[0], r4_max=r4_max[0], secs=dict(secs), eval_times=list(eval_times), sec=sec, reserve=reserve, t_eval=t_eval, target_r=target_r, r4_bg=r4_bg[0], sec_ext=sec_ext[0], train_seconds=train_secs[0], ddp=ddp_on[0], left=remaining(), el_r3=now - t_r3[0], el_train0=now - t_train0[0], el_t0=now - t0, to_nxt=nxt[0] - now, snap_next=ab.snap_next, drift_off=bool(drift_st['off']), plan_r3=None if phase[0] == 0 else {k_: {n_: v_.detach().cpu().clone() for n_, v_ in getattr(pl, k_).items()} for k_ in ('a', 'b')}), tst)

    def ab_rebase():
        nonlocal t0
        now = time.time()
        dl[0] = now + rs3['left']
        t_r3[0], t_train0[0], nxt[0], t0 = (now - rs3['el_r3'], now - rs3['el_train0'], now + rs3['to_nxt'], now - rs3['el_t0'])
        ab.snap_next = rs3['snap_next']
    if ab is not None:
        hk['save'] = ab_save if ab.saving else None
        hk['want'] = ab.saving and rs3 is None
        if rs3 is not None:
            hk['resume'], hk['on_resume'] = (rs3_train, ab_rebase)

    def fin_now():
        with torch.no_grad():
            f = {n: dict(p2=q.cur_p2().cpu(), row=q.steps()[0].cpu(), col=q.steps()[1].cpu()) for n, q in ql.items()}
            for n in kept:
                if n not in f:
                    f[n] = dict(p2=kept[n].cpu(), row=sep.row_steps(pl, n, sep.code_alpha(n, a3)).cpu(), col=pl.b[n].cpu())
        return sep.attach_fill(f)

    def paired_se():
        st_ = sum(t_rows)
        if v_start[0] is None or last_v[0] is None:
            return 0.0
        dd = [a - b for a, b in zip(v_start[0], last_v[0])]
        dr = sum(dd) / st_
        return math.sqrt(sum(((d - dr * t) ** 2 for d, t in zip(dd, t_rows)))) / st_

    def ladder_check(r, sg):
        ladder['evs'].append(r)
        if not ladder['on'] or ladder['steps'] >= ladder['max']:
            return False
        evs = ladder['evs'][-int(_env('SEP_LADDER_AVG', '3')):]
        if len(ladder['evs']) < int(_env('SEP_LADDER_MIN_EVALS', '2')) and (not ladder['force']):
            return False
        r = sum(evs) / len(evs)
        spread = math.sqrt(sum(((x - r) ** 2 for x in evs)) / (len(evs) - 1)) if len(evs) > 1 else 0.0

        def decide(pub):
            el = time.time() - t_train0[0]
            t_left = min(sec - (time.time() - t_r3[0]), remaining() - res_now()) - 3.0 * t_eval
            banked = pub.get('label', '').startswith('R3') and pub.get('alpha') == a3
            a_r = None
            if ladder['force']:
                cs = [c for c in ladder['cands'] if c['alpha'] > a3 * 1.01]
                a_new, why = (cs[-1]['alpha'] if cs and banked and (t_left > 0) else None, 'forced')
            else:
                a_new, r_p, sc_p, why = sep.ladder_choose(r_start, r, paired_se(), el, t_left, ladder['cands'], banked, pub['score'], bytes3, sg, a3, T, corr=corr, safety=float(_env('SEP_LADDER_SAFETY', str(sep.LADDER_SAFETY))), exp=float(_env('SEP_LADDER_EXP', str(sep.LADDER_EXP))), min_gain=float(_env('SEP_LADDER_MIN_GAIN', '0.01')), min_left=float(_env('SEP_LADDER_MIN_LEFT', '900')), pred_err=math.hypot(sep.R3_PRED_ERR, spread), r_add=cal_gap)
            if a_new is None and (not banked) and (not ladder['force']) and ladder.get('fine'):
                a_r, _, _, why_r = sep.rescue_choose(r_start, r, el, t_left, ladder['fine'], pub['score'], bytes3, sg, a3, T, corr=corr, safety=float(_env('SEP_LADDER_SAFETY', str(sep.LADDER_SAFETY))), exp=float(_env('SEP_LADDER_EXP', str(sep.LADDER_EXP))), min_gain=float(_env('SEP_LADDER_MIN_GAIN', '0.01')), min_left=float(_env('SEP_LADDER_MIN_LEFT', '900')), pred_err=math.hypot(sep.R3_PRED_ERR, spread), r_add=cal_gap)
                why = f'{why}; {why_r}'
                if a_r:
                    a_new = a_r
            log(f"sep R3 ladder at {el:.0f} s of {a3 / best['alpha']:.3f}x: mean r {r:.4f} of {len(evs)} evals (spread {spread:.4f}); {why}" + (f" -> restart at {a_new / best['alpha']:.3f}x" if a_new else ' -> stay') + (' (background publish in flight, counted as landed)' if pub is not published else ''))
            return (a_new, a_r)
        a_new, a_r = decide(published_view())
        if a_new and inflight[0] is not None:
            publish_wait()
            a_new, a_r = decide(published)
        if a_r:
            ladder['fine'] = [c for c in ladder['fine'] if c['alpha'] < a_r * 0.99]
        if a_new:
            ladder['steps'] += 1
            ladder['evs'] = []
            probe['switch'], probe['share'] = (a_new, None)
            return True
        return False
    cal_gap = float(_env('SEP_CAL_GAP', '0') or 0)

    def plat_eval_every():
        return float(_env('SEP_PLATEAU_EVAL_EVERY', '') or max(30.0, 0.5 * eval_every))

    def cur_eval():
        return ladder['plat'].get('eval_every') or eval_every

    preserve_warm_steps = _env('SEP_STEPBACK_RESTORE_STEPS', '0') == '1'

    def stepback_check(pt):
        # 12-15 (r3self x3, Qwen2.5-7B, nats): a warm step whose alpha never gets publishable kept training there for the
        # rest of the window (30-60 min, nothing published; sub89n2 1.277x, ab8n 1.220x). After SEP_STEPBACK_S at the new
        # alpha with its state still not the published one, step back once to the geometric midpoint of the two alphas.
        repeat = _env('SEP_STEPBACK_REPEAT', '0') == '1'
        if _env('SEP_STEPBACK', '1') != '1' or (not pt['hist'] and not repeat):
            return False
        h = pt['hist'][-1] if pt['hist'] else None
        if not repeat and (h.get('back') or abs(a3 - h['alpha'] * h['m']) > 1e-6 * a3 or h['m'] <= 1.0):
            return False
        el_ = time.time() - t_train0[0]
        if el_ < float(_env('SEP_STEPBACK_S', '600')):
            return False
        pub_ = published_view()
        if pub_.get('label', '').startswith('R3') and pub_.get('alpha') == a3:
            return False
        t_left_ = min(sec - (time.time() - t_r3[0]), remaining() - res_now()) - t_eval
        if t_left_ < float(_env('SEP_STEPBACK_MIN_LEFT', '600')):
            return False
        if inflight[0] is not None:
            publish_wait()
            if published.get('label', '').startswith('R3') and published.get('alpha') == a3:
                return False
            if preserve_warm_steps:
                pub_ = published
        if repeat:
            anchor = pub_.get('alpha')
            if anchor is None or not pub_.get('label', '').startswith('R3'):
                return False
            a_back = sep_time.rollback_alpha(a3, anchor)
            if a_back is None:
                return False
        else:
            a_back = h['alpha'] * math.sqrt(h['m'])
            h['back'] = True
        rs_ = ladder['evs'][-3:]
        log(f"sep R3 step back: {el_:.0f} s at {a3 / best['alpha']:.3f}x without a publishable state (r {(sum(rs_) / len(rs_)) if rs_ else float('nan'):.4f}, "
            f"aim {target_r:.4f}); {t_left_:.0f} s left -> {a_back / best['alpha']:.3f}x (geometric rollback)")
        pt['hist'].append(dict(m=a_back / a3, r_before=(sum(rs_) / len(rs_)) if rs_ else None, alpha=a3, el=el_, kappa=None, r_after=0.0, back=True))  # r_after set: no kappa is read off a step back
        ladder['evs'] = []
        probe['switch'], probe['share'], probe['warm'] = (a_back, None, True)
        anchor = probe.get('warm_anchor')
        if preserve_warm_steps and anchor is not None and anchor['alpha'] == pub_.get('alpha'):
            probe['restore_warm_anchor'] = True
        return True

    def plateau_check(sg):
        pt = ladder['plat']
        raw_slope_on = _env('SEP_PLATEAU_RAW_SLOPE', '0') == '1' and T.knee <= 1.0 + 1e-9
        if stepback_check(pt):
            return True
        if not sep_time.plateau_on() or auto or ladder['force'] or (pt['steps'] >= int(_env('SEP_PLATEAU_MAX', '3'))):
            return False
        f = sep_time.flat(ladder['evs'])
        trig = 'flat'
        if not f['ok']:
            f = sep_time.room_trigger(ladder['evs'], target_r, cal_gap)
            if not f['ok']:
                return False
            trig = f"room {f['room']:.4f}"
        cv = curves[3]
        p_r, b_exp = (float(cv.get('r_exp', 2.0)), float(cv.get('bytes_exp', -0.31)))
        if pt['hist'] and pt['hist'][-1].get('r_after') is None:
            h = pt['hist'][-1]
            h['r_after'] = f['mean']
            pt['kappa'] = sep_time.kappa_seen(h['r_before'], f['mean'], h['m'], p_r)
            if raw_slope_on:
                seen = sep_time.observed_slope(h['r_before'], f['mean'], h['m'])
                if seen is not None:
                    old = pt.get('raw_slope')
                    pt['raw_slope'] = seen if old is None else 0.5 * (old + seen)
                    pt['raw_slope_steps'] = pt.get('raw_slope_steps', 0) + 1
                    log(f"sep R3 observed plateau slope {pt['raw_slope']:.6f} r/log-alpha from {pt['raw_slope_steps']} positive landed steps")
            log(f"sep R3 plateau: step x{h['m']:.3f} landed at r {f['mean']:.4f} (before {h['r_before']:.4f}): kappa {pt['kappa']:.2f}")
        el = time.time() - t_train0[0]
        t_left = min(sec - (time.time() - t_r3[0]), remaining() - res_now()) - t_eval
        t_setup = pt['t_setup'] or 1.5 * (pt['t_setup0'] or 4.0 * t_eval) + 30.0
        need = sep_time.need_seconds(t_setup, plat_eval_every(), t_eval)
        head = f"sep R3 plateau at {el:.0f} s of {a3 / best['alpha']:.3f}x: mean r {f['mean']:.4f} of {f['n']} (spread {f['spread']:.4f}, drop {f['drop']:+.4f}" + ('' if trig == 'flat' else f', {trig}') + ')'
        if t_left < need:
            if pt.get('said') != 'time':
                log(f'{head}; {t_left:.0f} s left < {need:.0f} s a warm step needs (setup {t_setup:.0f} s) -> stay')
                pt['said'] = 'time'
            return False
        pub = published_view()
        if not (pub.get('label', '').startswith('R3') and pub.get('alpha') == a3):
            if pt.get('said') != 'bank':
                log(f"{head}; this alpha's state is not the published one -> stay")
                pt['said'] = 'bank'
            return False
        kappa = pt['kappa'] if pt['kappa'] is not None else float(_env('SEP_PLATEAU_KAPPA', '1.0'))
        raw_slope = pt.get('raw_slope') if raw_slope_on and pt.get('raw_slope_steps', 0) >= 2 else None
        m = sep_time.choose_mult(f['mean'], target_r, cal_gap, kappa, p_r, slope=raw_slope)
        b_now = bytes_now(bytes_live())
        score_search = _env('SEP_PLATEAU_SCORE_SEARCH', '0') == '1' and not _env('SEP_PLATEAU_MULT', '')
        if route is not None:
            score_search = score_search and route.allow
        if score_search:
            def predicted_score(mult):
                r_next, b_next = sep_time.predict(f['mean'], b_now, mult, kappa, p_r, b_exp, slope=raw_slope)
                return sep.score(b_next, r_next + cal_gap, sg, T)
            m = sep_time.score_search(m, predicted_score, minimum=float(_env('SEP_PLATEAU_MULT_MIN', '1.02')))
        r_p, b_p = sep_time.predict(f['mean'], b_now, m, kappa, p_r, b_exp, slope=raw_slope)
        sc_p = sep.score(b_p, r_p + cal_gap, sg, T)
        gate = _env('SEP_PLATEAU_GATE', 'always')
        why = f"x{m:.3f} (kappa {kappa:.2f}{(' measured' if pt['kappa'] is not None else ' prior')}, p {p_r:.2f}): predicted r {r_p:.4f}, S {(math.exp(sc_p) / 1000000.0 if math.isfinite(sc_p) else float('inf')):.1f} MB vs published {math.exp(pub['score']) / 1000000.0:.1f} MB"
        if raw_slope is not None:
            why += f' (observed slope {raw_slope:.6f} r/log-alpha)'
        if score_search:
            why += ' (bounded expected-score search)'
        if (score_search and m <= 1.0) or ((gate == 'always' or (gate == 'learned' and pt['kappa'] is not None)) and (not sc_p < pub['score'] - float(_env('SEP_PLATEAU_MIN_GAIN', '0.002')))):
            if pt.get('said') != 'gate':
                log(f'{head}; {why} -> stay')
                pt['said'] = 'gate'
            return False
        if inflight[0] is not None:
            publish_wait()
            if not (published.get('label', '').startswith('R3') and published.get('alpha') == a3):
                return False
        log(f"{head}; {t_left:.0f} s left (needs {need:.0f}); {why} -> warm step to {a3 * m / best['alpha']:.3f}x")
        pt['steps'] += 1
        pt['said'] = None
        pt['hist'].append(dict(m=m, r_before=f['mean'], alpha=a3, el=el, kappa=kappa, r_after=None))
        ladder['evs'] = []
        probe['switch'], probe['share'], probe['warm'] = (a3 * m, None, True)
        return True

    def plateau_start_publish(r_s0, s_s0):
        if _env('SEP_PLATEAU_PUBLISH_START', '1') != '1':
            return
        b_l = bytes_live()
        b_n = bytes_now(b_l)
        r_l = r_s0 + cal_gap
        if sep.score(b_n, r_l, s_s0, T) < published_view()['score'] - 0.005 and remaining() > res_now() + r4_mid():
            publish(dict(alpha=a3, r=r_l, sigma=s_s0, bytes=b_l, stage='R3', corr=b_n / b_l), fin_now(), f"R3 warm start x{a3 / best['alpha']:.3f} (r {r_s0:.4f})", background=True)

    def probe_check():
        probe['done'] = True
        student.eval()
        r_p, sg_p = r_sigma(student)
        student.train()
        el = time.time() - t_train0[0]
        sh_p = max(0.0, (r_start - r_p) / max(r_start - 1.0, 1e-06))
        se = paired_se()
        if r_start - r_p < 2.0 * se or sh_p <= 0:
            log(f'sep R3 probe at {el:.0f} s: r {r_start:.4f} -> {r_p:.4f}, drop < 2 x paired SE {se:.4f}')
            if 2 * el <= 0.55 * sec:
                probe['t'], probe['done'] = (2 * el, False)
            return False
        probe['pts'].append((el, sh_p))
        f_sh, f_t, f_e = sep.r3_share_fit(list(probe['pts']))
        if len(probe['pts']) < 2 and 2 * el <= 0.55 * sec:
            log(f'sep R3 probe at {el:.0f} s: r {r_start:.4f} -> {r_p:.4f}, share {sh_p:.3f}; a second point at {2 * el:.0f} s')
            probe['t'], probe['done'] = (2 * el, False)
            return False
        sgm = sg_p / max(curves[2](a3), 1e-06)
        err = sep.R3_PRED_ERR * max(1.0, math.sqrt(sec / max(el, 1.0) / 4.0))
        b_fit = corr * bytes3 / max(curves[1](a3), 1.0)
        sh_keep = sep.r3_share(f_sh, f_t, sec, f_e)
        r_keep = 1.0 + (r_start - 1.0) * (1.0 - sh_keep)
        sc_keep = sep.score(bytes3 * corr, r_keep, math.hypot(sg_p, err), T)
        rem = sec - el - 90.0
        sw = sep.r3_choose(curves[0], curves[1], curves[2], sep.r3_share(f_sh, f_t, rem, f_e), T, 0.7 * best['alpha'], 2.5 * best['alpha'], sigma_mult=sgm, bytes_corr=b_fit, pred_err=err) if rem > 0.25 * sec else None
        fmt = lambda x: f'{math.exp(x) / 1000000.0:.1f} MB' if math.isfinite(x) else 'fails'
        log(f'sep R3 probe at {el:.0f} s: r {r_start:.4f} -> {r_p:.4f}, share {sh_p:.3f}; keep: predicted r {r_keep:.4f}, S {fmt(sc_keep)}' + (f"; best restart {sw[0]:.4e} ({sw[0] / best['alpha']:.3f} x): r {sw[1]:.4f}, S {fmt(sw[3])}" if sw else '; no restart fits'))
        if sw and sw[3] < sc_keep - 0.005 and (abs(math.log(sw[0] / a3)) > 0.03):
            probe['switch'], probe['share'] = (sw[0], sep.r3_share(f_sh, f_t, rem, f_e))
            log(f'sep R3 probe: switching to {sw[0]:.4e}')
            return True
        return False
    publish_avg = max(1, int(_env('SEP_PUBLISH_AVG', '3')))
    publish_min_reads = int(_env('SEP_PUBLISH_MIN_READS', '2'))

    def bytes_now(b=None):
        b = bytes3 if b is None else b
        pub = dict(published)
        if _env('SEP_PUBLISH_REANCHOR', '1') == '1' and pub.get('stage') == 'R3' and pub.get('est'):
            return b * pub['bytes'] / pub['est']
        return b * corr

    def bytes_live():
        if not lat_names:
            return bytes3
        with torch.no_grad():
            bits = sum((float(sep.code_bits_t(ql[n].cur_p2())) for n in lat_names))
        return bytes3 + ratio * (bits - lat_bits0[0]) / 8

    def smooth_r():
        rs = [v for _, v in curve[1:]][-publish_avg:]
        return sum(rs) / len(rs) if rs else curve[0][1]

    pressure = None

    def every(frac):
        if probe['on'] and (not probe['done']) and (time.time() - t_train0[0] >= probe['t']) and probe_check():
            return True
        n_step[0] += 1
        tot_step[0] += 1
        if ck_every and n_step[0] % ck_every == 0:
            sep.save_steps(str(sdir / f'step_{n_step[0]}.pt'), ql, n_step[0], curve, dict(alpha=a3, t=time.time() - t0))
        if time.time() >= nxt[0]:
            student.eval()
            r, sg = r_sigma(student)
            curve.append((n_step[0], r))
            with torch.no_grad():
                mv = torch.stack([(q.scale.detach().float() - 1).abs().mean() for q in ql.values()]).mean().item()
            b_live = bytes_live()
            lat_txt = ''
            if lat_names:
                st_ = sep_latent.stats(ql)
                lat_txt = f"; latent codes moved {st_['moved']:.2%} (mean |u| {st_['mean_abs_u']:.3f} step), code estimate {bytes3 / 1000000.0:.3f} -> {b_live / 1000000.0:.3f} MB"
            log(f'sep R3 at {time.time() - t0:.0f} s (step {n_step[0]}): calibration r {r:.4f} (sigma {sg:.4f}); multipliers moved mean {mv:.4f}{lat_txt}')
            r_s = smooth_r() + cal_gap
            if pressure is not None and sep_latent.active(ql):
                pull = pressure.observe(curve, frac, target_r, cal_gap)
                for name in lat_names:
                    ql[name].r3_pull = pull
                log(f'R3 pressure frac={frac:.4f} aim={target_r:.6f} r={r:.6f} gap={cal_gap:.6f} rate={pull:.7f}')
            b_now = bytes_now(b_live)
            if route is not None:
                route.check(curve, sg, paired_se(), T, remaining(), res_now() + r4_mid(),
                            bool(published.get('label')), gap=cal_gap)
            if mid_publish and len(curve) - 1 >= publish_min_reads and (sep.score(b_now, r_s, sg, T) < published_view()['score'] - 0.005) and (remaining() > res_now() + r4_mid()):
                publish(dict(alpha=a3, r=r_s, sigma=sg, bytes=b_live, stage='R3', corr=b_now / b_live), fin_now(), f'R3 at {time.time() - t0:.0f} s (r {r:.4f}, smoothed {r_s:.4f})', background=True)
            if ladder_check(r, sg) or plateau_check(sg):
                return True
            student.train()
            nxt[0] = time.time() + cur_eval()
        if remaining() < res_now():
            return True
        if hk is not None and hk['save'] is not None and (not hk['want']) and (not publishing()) and ab.due(time.time() - t_r3[0], tot_step[0]):
            hk['want'] = True
        return False

    if route is not None:
        every.report_tokens = route.observe

    def unwrap():
        mods_ = dict(student.named_modules())
        for n, q in ql.items():
            parent, leaf = n[:-len('.weight')].rsplit('.', 1)
            lin = torch.nn.Linear(q.in_features, q.out_features, bias=q.bias is not None, device=q.p2.device, dtype=torch.bfloat16)
            if q.bias is not None:
                lin.bias = q.bias
            lin.weight.requires_grad_(False)
            setattr(mods_[parent], leaf, lin)
    if rs3 is None:
        extend_window(remaining() - sec)
    else:
        train_secs[0] += extend_window(rs3['left'] - (rs3['sec'] - rs3['el_r3']))
    rec = ab is not None and ab.saving
    cache = TeacherCache(max(QATConfig.cache_teacher_gb, min(48.0, host_gb_available() - 30)), record=rec)
    t_train0[0] = time.time()
    t_r3[0] = time.time()
    dd = dict(second=None, pr=None, ex=examples, cache=cache, same=False, dump='')
    stopped = [False]

    def every_dd(frac):
        if stopped[0]:
            return True
        if every(frac):
            stopped[0] = True
            student.train()
            return True
        return False

    if route is not None:
        every_dd.report_tokens = route.observe

    def go_one_gpu():
        if dd['second'] is not None:
            sep_ddp.finish(dd['second'], log)
        _SECOND[0] = dd['second'] = dd['pr'] = None
        dd['ex'], dd['cache'] = (sep_gen.r3_rows(examples, gen_rows, gen_seed), cache)
        u_home[0] = udev

    def train_seg(cfg_s):
        nonlocal pressure
        if sep_latent.active(ql) and _env('SEP_R3_PRESSURE', '0') == '1':
            from quantkit_r3.r3_pressure import Pressure
            pressure = Pressure()
            for name in lat_names:
                ql[name].r3_pull = 0.0
        train_secs[0] = cfg_s.seconds
        ddp_on[0] = dd['pr'] is not None
        if dd['pr'] is None:
            if not sep_latent.active(ql):
                return train(student, teacher, ql, dd['ex'], cfg_s, log=log, cache=dd['cache'], after_step=every, hooks=hk)
            t_s, oom = (time.time(), None)
            try:
                return train(student, teacher, ql, dd['ex'], cfg_s, log=log, cache=dd['cache'], after_step=every, hooks=hk)
            except torch.OutOfMemoryError as e:
                oom = f'{type(e).__name__}: {str(e)[:160]}'
            sep_latent.drop(ql, f'one GPU, {oom}', log=log)
            left = min(sec - (time.time() - t_r3[0]), remaining() - res_now())
            if left < 30:
                return None
            student.train()
            return train(student, teacher, ql, dd['ex'], sep_ddp.rest_cfg(cfg_s, t_s, left), log=log, cache=dd['cache'], after_step=every, hooks=hk)
        stopped[0] = False
        second = dd['second']
        log(f"sep R3 DDP: TWO GPUs, rank 0 + rank-1 process {second.proc.pid}, {len(dd['ex'])} rows each side, one gradient all-reduce per step ({torch.distributed.get_backend()}), teacher cache {dd['gb']:.0f} GiB per rank")
        steps = sep_ddp.train_two(second, dd['pr'], lambda c, pair: train(student, teacher, ql, dd['ex'], c, log=log, cache=dd['cache'], after_step=every_dd, pair=pair, hooks=hk), cfg_s, ql, log, lambda: 0.0 if stopped[0] else min(sec - (time.time() - t_r3[0]), remaining() - res_now()), keep=True, on_alone=lambda why: sep_latent.active(ql) and sep_latent.drop(ql, f'two ranks: {why}'[:240], log=log))
        if dd['dump']:
            torch.save({n: q.scale.detach().cpu() for n, q in ql.items()}, dd['dump'] + '.rank0')
            if lat_names:
                torch.save({n: q.cur_p2().cpu() for n, q in ql.items() if q.lat_on}, dd['dump'] + '.codes.rank0')
        ddp_on[0] = False
        if not sep_ddp.alive(second):
            go_one_gpu()
        return steps
    if rs3 is not None and rs3['phase'] > 0:
        student.train()
    gen_rows, gen_s, gen_seed = ([], 0.0, int(_env('SN56_SEED', '0')))
    if sep_gen.gen_on():
        if ab is not None and ab.saving:
            log('sep R3 gen: off in a dev/ab saving run (its teacher-cache put log could not be replayed)')
        else:
            t_g = time.time()
            own = examples if _SECOND[0] is None or _env('SEP_R3_DDP_SAME_DATA', '0') == '1' else sep_ddp.split(examples, 0)
            gen_rows = sep_gen.sample_rows(teacher, own, sep_gen.gen_seconds(sec if rs3 is None else train_secs[0]), gen_seed, log=log)
            gen_s = time.time() - t_g
            nxt[0] += gen_s
            empty_cache()
    if gen_rows or sep_gen.train_frac() < 1.0:
        dd['ex'] = sep_gen.r3_rows(examples, gen_rows, gen_seed)
        log(f'sep R3 rows (rank 0): {len(gen_rows)} teacher rows + a share {sep_gen.train_frac():g} of its real rows ({len(examples)} real rows in all)')
    if _SECOND[0] is not None:
        second = _SECOND[0]
        same = _env('SEP_R3_DDP_SAME_DATA', '0') == '1'
        gb_dd = max(2.0, min(48.0, (host_gb_available() - 30) / 2))
        cfg0 = r3_cfg(sec, max_steps)
        dump = _env('SEP_R3_DDP_DUMP', '')
        extra = None
        if rs3 is not None:
            extra = dict(resume1=str(ab.rank1_path()), lag_prev=rs3_train['frac'], ab_phase=phase[0])
            cfg0 = r3_cfg(train_secs[0], max_steps)
            if gen_s > 0:
                cfg0.seconds = max(1.0, cfg0.seconds - gen_s)
        pr = sep_ddp.join(second, student, teacher, ql, examples, cfg0, gb_dd, log, ready_s=float(_env('SEP_R3_DDP_READY_S', '600')), timeout_s=float(_env('SEP_R3_DDP_TIMEOUT', '600')), same_data=same, dump=dump, extra=extra)
        if rs3 is not None and pr is None:
            raise RuntimeError('ab resume: rank 1 did not join; a two-rank snapshot needs both ranks')
        if pr is None:
            dd['second'] = second
            go_one_gpu()
        else:
            dd.update(second=second, pr=pr, ex=sep_gen.r3_rows(examples if same else sep_ddp.split(examples, 0), gen_rows, gen_seed), same=same, dump=dump, gb=gb_dd, cache=TeacherCache(gb_dd, record=rec))
        if rs3 is None:
            cfg0.seconds = max(1.0, min(sec - (time.time() - t_r3[0]), remaining() - (reserve - sec_ext[0])))
        train_seg(cfg0)
    else:
        train_seg(r3_cfg(max(1.0, (sec if rs3 is None else train_secs[0]) - gen_s) if gen_s > 0 else sec if rs3 is None else train_secs[0], max_steps))
    keep_min = float(_env('SEP_R3_DDP_KEEP_MIN_S', '120'))
    while probe['switch']:
        a_new, probe['switch'] = (probe['switch'], None)
        el = time.time() - t_train0[0]
        student.eval()
        plat_step = bool(probe.pop('warm', False))
        warm = _env('SEP_LADDER_WARM', '0') == '1' or plat_step
        t_su = time.time()
        restore_anchor = probe.pop('restore_warm_anchor', False)
        if preserve_warm_steps and restore_anchor:
            anchor = probe['warm_anchor']
            resid = sep.restore_folded_steps(pl, anchor)
            log(f"sep R3 rollback: restored folded steps from alpha {anchor['alpha']:.5g}")
        else:
            resid = sep.fold_multipliers(pl, ql) if warm else None
            if preserve_warm_steps and warm and published.get('stage') == 'R3' and published.get('alpha') == a3:
                steps = {axis: {name: value.detach().to('cpu', copy=True) for name, value in getattr(pl, axis).items()}
                         for axis in ('a', 'b')}
                probe['warm_anchor'] = dict(steps, alpha=a3, residual=resid)
        unwrap()
        del ql
        empty_cache()
        a3 = pick_start(a_new, probe['share'], 'restart') if auto else a_new
        setup_alpha[0] = a3
        kept = None
        try:
            kept, r_start, s_start, bytes3, ql = setup_codes(a3)
        except R3SetupError as e:
            log(f'sep R3 restart failed: no codes at {a3:.5g} ({e}); the published file stays')
            if dd['second'] is not None:
                go_one_gpu()
            publish_wait()
            return bool(published.get('label'))
        if drift_moved[0]:
            a3, drift_moved[0] = (drift_moved[0], None)
        if resid:
            with torch.no_grad():
                for n_, q_ in ql.items():
                    if n_ in resid:
                        q_.scale.copy_(resid[n_].to(q_.scale.device).clamp(*sep.MULT_LIMIT))
            r_cold = r_start
            student.eval()
            r_start, s_start = r_sigma(student)
            v_start[0] = last_v[0]
            log(f'sep R3 warm restart: trained multipliers folded into the steps, codes re-rounded at the new alpha; start r {r_cold:.4f} on the folded steps, {r_start:.4f} with the residual column multipliers')
        if route is not None:
            route.allow = False
        curve = [(0.0, r_start)]
        sdir = work / (f'steps_{a3:.6e}' + ('_ours' if r3_ours else ''))
        n_step[0] = 0
        sec2 = min(sec - (time.time() - t_r3[0]), remaining() - res_now())
        log(f"sep R3 restart: alpha {a3:.4e} ({a3 / best['alpha']:.3f} x the best), start r {r_start:.4f}, about {bytes3 * corr / 1000000.0:.1f} MB, {sec2:.0f} s left (the previous alpha trained {el:.0f} s)" + (', two GPUs' if dd['pr'] is not None and sec2 >= keep_min else ''))
        if sec2 < float(_env('SEP_R3_MIN_S', '60')):
            break
        cfg2 = r3_cfg(sec2, max_steps)
        if dd['pr'] is not None:
            pr2 = sep_ddp.next_segment(dd['second'], student, ql, cfg2, log, extra=dict(ab_phase=phase[0] + 1)) if sec2 >= keep_min else None
            if pr2 is None:
                go_one_gpu()
            else:
                dd['pr'] = pr2
                cfg2.seconds = max(1.0, min(sec - (time.time() - t_r3[0]), remaining() - res_now()))
        if plat_step:
            pt_ = ladder['plat']
            pt_['t_setup'] = max(pt_['t_setup'] or 0.0, time.time() - t_su)
            pt_['eval_every'] = plat_eval_every()
            log(f"sep R3 plateau step {pt_['steps']}: setup {time.time() - t_su:.0f} s, evaluations every {pt_['eval_every']:.0f} s")
            plateau_start_publish(r_start, s_start)
        student.train()
        nxt[0] = time.time() + cur_eval()
        t_train0[0] = time.time()
        phase[0] = phase[0] + 1
        if hk is not None:
            hk['want'] = hk['save'] is not None
        train_seg(cfg2)
    if dd['second'] is not None:
        go_one_gpu()
    publish_wait()
    student.eval()
    r3, s3 = r_sigma(student)
    if ck_every:
        curve.append((n_step[0], r3))
        sep.save_steps(str(sdir / f'step_{n_step[0]}.pt'), ql, n_step[0], curve, dict(alpha=a3, t=time.time() - t0))
    secs['R3'] = time.time() - t0
    if not ck_every:
        curve.append((n_step[0], r3))
    r3_s = smooth_r()
    b3_live = bytes_live()
    r3_s = r3_s + cal_gap
    if route is not None:
        route.check(curve, s3, paired_se(), T, remaining(), r4_need[0],
                    bool(published.get('label')), gap=cal_gap)
    p3 = dict(alpha=a3, r=r3_s, sigma=s3, bytes=b3_live, stage='R3')
    p3['score'] = sep.score(bytes_now(b3_live), r3_s, s3, T)
    if lat_names:
        st_ = sep_latent.stats(ql)
        log(f"sep R3 latent codes at the end: {st_['moved']:.2%} of {st_['n'] / 1000000.0:.1f} M moved, mean |u| {st_['mean_abs_u']:.3f} step; code estimate {bytes3 / 1000000.0:.3f} -> {b3_live / 1000000.0:.3f} MB")
    log(f"sep R3 done: r {r_start:.4f} -> {r3:.4f}, about {bytes3 * corr / 1000000.0:.1f} MB, expected S {(math.exp(p3['score']) / 1000000.0 if math.isfinite(p3['score']) else float('inf')):.1f} MB ({secs['R3']:.0f} s, {n_step[0]} steps); {remaining():.0f} s left for R4 (needs about {r4_need[0]:.0f} s)")
    tie_dr = _env('SEP_FINAL_TIE_DR', '0.002')
    tie = bool(tie_dr) and published.get('stage') == 'R3' and (published.get('alpha') == a3) and math.isfinite(p3['score']) and (p3['score'] <= published['score'] + 1e-06) and (r3_s < published.get('r', math.inf) - float(tie_dr)) and (remaining() > r4_need[0])
    if p3['score'] < published['score'] or tie or _env('SN56_AB_FINAL_R4', '0') == '1':
        if tie and (not p3['score'] < published['score']):
            p3['tie_dr'] = float(tie_dr)
            log(f"sep R3 final: same expected S as the published R3 file, smoothed r {r3_s:.4f} vs {published['r']:.4f}: publishing the final state")
        final = fin_now()
        if cold_scale:
            dl[0] = min(dl[0] + COLD_INPUT_RESERVE_SECONDS, task.deadline - end_margin)
        if cold_scale and emb_name in final and remaining() > r4_need[0]:
            try:
                from quantkit_r3 import sep_cold_input

                def has_time():
                    return remaining() > r4_need[0]

                mask = sep_cold_input.editable_rows(task, tok, examples, tp[emb_name].shape[0], has_time)
                if mask is not None:
                    trial = sep_cold_input.widen(final[emb_name], tp[emb_name], mask, cold_scale, has_time)
                    if trial is not None:
                        final[emb_name] = trial
                        log(f'sep R4 input embedding: x{cold_scale:g} E8 steps on {int(mask.sum())} unobserved rows')
            except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                log(f'sep R4 input embedding retained the original codes ({type(exc).__name__}: {exc})')
        publish(p3, final, 'R3')
    log(f"sep final: {published.get('label')} {published.get('bytes', 0) / 1000000.0:.1f} MB at calibration r {published.get('r', float('nan')):.4f}; stage seconds: " + ', '.join((f'{k} {v:.0f}' for k, v in secs.items())))
    try:
        json.dump(dict(points=pts, published=published, curve=curve, seconds=secs), open(work / 'sep_points.json', 'w'), indent=1, default=float)
    except (OSError, TypeError):
        pass
    return bool(published.get('label'))
