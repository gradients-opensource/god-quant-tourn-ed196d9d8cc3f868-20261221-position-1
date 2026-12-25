import json
import os
import sys
import time

def layers_for_every_kind(config) -> int:
    cols = [v for v in (getattr(config, 'layer_types', None), getattr(config, 'no_rope_layers', None)) if isinstance(v, (list, tuple)) and v]
    if not cols:
        return 0
    n = min((len(c) for c in cols))
    first = {}
    for i in range(n):
        first.setdefault(tuple((c[i] for c in cols)), i)
    return max(first.values()) + 1

def main(argv=None) -> int:
    t0 = time.time()
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    import torch
    from quantkit.task import load_task
    say = lambda m: print(f"[precompile {time.strftime('%H:%M:%S')}] {m}", flush=True)
    frac = float(os.environ.get('SN56_PRECOMPILE_MEM', '0.3'))
    total = torch.cuda.get_device_properties(0).total_memory
    need = frac * total + 4 * 2 ** 30
    deadline = time.time() + float(os.environ.get('SN56_PRECOMPILE_WAIT', '180'))
    while torch.cuda.mem_get_info(0)[0] < need:
        if time.time() > deadline:
            say(f'not enough free GPU memory ({torch.cuda.mem_get_info(0)[0] / 2 ** 30:.1f} GB < {need / 2 ** 30:.1f} GB); giving up')
            return 0
        time.sleep(5)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    task = load_task(argv, started_at=time.time())
    spec = task.spec
    from transformers import AutoTokenizer
    from quantkit import qat as qat_mod
    from quantkit import qat_run as qr
    from quantkit.modelio import is_quantised_weight
    from quantkit.qat import TeacherCache, mse_init, train, wrap
    seed = int(os.environ.get('SN56_SEED', '0'))
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = qr.supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=qr.token_cap(task), max_len=2048, seed=seed, exclude=task.calibration_path, log=say)
    if os.environ.get('SN56_EXTRA_DATA'):
        examples = qr.add_extra(examples, say)
    teacher, student = (qr._load(task, teacher=True), qr._load(task))
    qr._pad_setup(task, say)
    for p in list(teacher.parameters()) + list(student.parameters()):
        p.requires_grad_(False)
    ref_out, calib_rows = (os.environ.get('SN56_PRECOMPILE_REF_OUT'), None)
    if ref_out and task.calibration_path and task.calibration_path.exists():
        try:
            from quantkit.calib import load_calibration
            t_r = time.time()
            calib_rows = load_calibration(task.calibration_path)
            ref = qr.Reference(teacher, calib_rows)
            with open(ref_out + '.tmp', 'w') as f:
                json.dump({'ref': ref.ref, 'rows': len(calib_rows), 'path': str(task.calibration_path)}, f)
            os.replace(ref_out + '.tmp', ref_out)
            say(f'calibration reference {ref.ref:.6f} over {len(calib_rows)} rows ({time.time() - t_r:.0f} s)')
        except Exception as ex:
            say(f'calibration reference not written ({type(ex).__name__}: {str(ex)[:160]})')
            calib_rows = None
        torch.cuda.empty_cache()
    names = [n for n, p in student.named_parameters() if n.startswith('model.layers.') and is_quantised_weight(n, list(p.shape))]
    zeros = (-1, 0) if not spec.symmetric else (0,)
    lr = qr.auto_lr(student, names, say)
    k = int(os.environ.get('SN56_PRECOMPILE_LAYERS', '2'))
    if k > 0:
        need = layers_for_every_kind(teacher.config)
        if need > k:
            say(f'precompile keeps {need} decoder layers, not {k}: the first {k} miss a layer kind of this model')
            k = need
    if k > 0:
        for m in (teacher, student):
            if len(m.model.layers) > k:
                m.model.layers = m.model.layers[:k]
                m.config.num_hidden_layers = k
                for a in ('layer_types', 'no_rope_layers'):
                    if isinstance(getattr(m.config, a, None), list):
                        setattr(m.config, a, getattr(m.config, a)[:k])
        torch.cuda.empty_cache()
        names = [n for n, p in student.named_parameters() if n.startswith('model.layers.') and is_quantised_weight(n, list(p.shape))]
    sp = dict(student.named_parameters())
    inits = {n: mse_init(sp[n].data, spec.weight_bits, spec.group_size, zeros) for n in names}
    chain = False
    frozen = qr.fixed_knob('SN56_FIXED_FREEZE_CODES', chain) == '1'
    margin0 = qat_mod.LAT_MARGIN
    if os.environ.get('SN56_FIXED_LAT_MARGIN'):
        qat_mod.LAT_MARGIN = float(os.environ['SN56_FIXED_LAT_MARGIN'])
    try:
        ql = wrap(student, inits)
    finally:
        qat_mod.LAT_MARGIN = margin0
    inits.clear()
    from quantkit.unified import recipe_bits
    cfg = qr._fixed_cfg(3600.0, seed, lr, frozen, chain)
    cfg.distill_bits = recipe_bits(task)
    cfg.max_steps = int(os.environ.get('SN56_PRECOMPILE_STEPS', '30'))
    os.environ['SN56_CE_TEACHER_NLL'] = qr.fixed_knob('SN56_CE_TEACHER_NLL', chain)
    hook = None
    if os.environ.get('SN56_LOSS_CKPT', 'auto') == 'auto':
        os.environ['SN56_LOSS_CKPT'] = '0'
        done = [0]

        def hook(frac):
            done[0] += 1
            if done[0] == max(1, cfg.max_steps - 3):
                os.environ['SN56_LOSS_CKPT'] = '1'
            return False
    cache = TeacherCache(0.5)
    if os.environ.get('SN56_PRECOMPILE_PREFILL') == '1':
        cache = TeacherCache(1000000.0)
        H, prompts = (teacher.config.hidden_size, cfg.prompt_kl > 0)
        zb = torch.zeros(max((len(e[0]) for e in examples)), H, dtype=torch.bfloat16)
        n_pf = 0
        for i, (ids, lab) in enumerate(examples):
            c = max(len(ids) - 1, 0)
            n = c if prompts else sum((1 for j in range(c) if lab[j + 1] != -100))
            if n and cache.prefill(i, zb[:n]):
                n_pf += 1
        say(f"teacher states: {n_pf} of {len(examples)} examples prefilled (zeros), as the main QAT's")
    say(f'ready after {time.time() - t0:.0f} s; compiling through {cfg.max_steps} QAT steps')
    t1 = time.time()
    qat_mod.CHUNK_REC['on'] = os.environ.get('SN56_PRECOMPILE_CHUNK1', '0') == '1'
    train(student, teacher, ql, examples, cfg, log=say, cache=cache, after_step=hook)
    say(f'done: QAT graphs compiled in {time.time() - t1:.0f} s ({time.time() - t0:.0f} s in all)')
    if qat_mod.CHUNK_REC.pop('on', False):
        try:
            qat_mod.compile_one_position_chunk(say)
        except Exception as ex:
            say(f'one-position loss chunk graphs not compiled ({type(ex).__name__}: {str(ex)[:160]})')
        qat_mod.CHUNK_REC.clear()
    if os.environ.get('SN56_PRECOMPILE_SHAPES', '1') == '1':
        t_b = time.time()
        try:
            import dataclasses
            import random as _random
            ep = qat_mod.batches(examples, cfg.batch_tokens, _random.Random(seed))
            groups: dict = {}
            for bt_ in ep:
                n = max((len(examples[i][0]) for i in bt_))
                if not any((any((x != -100 for x in examples[i][1][1:])) for i in bt_)):
                    continue
                groups.setdefault((len(bt_) == 1, n % 8 == 0, len(bt_) * n // 256), []).append((len(bt_) * n, bt_))
            plan = []
            for k in sorted(groups):
                g = sorted(groups[k], key=lambda t: t[0])
                plan += [g[0][1]] + ([g[-1][1]] if len(g) > 1 else [])
            ok = sorted((i for i, (ids, lab) in enumerate(examples) if len(ids) <= cfg.batch_tokens and any((x != -100 for x in lab[1:]))), key=lambda i: -len(examples[i][0]))
            for want8 in (True, False):
                i = next((i for i in ok if (len(examples[i][0]) % 8 == 0) == want8), None)
                if i is not None:
                    plan.append([i])
            cap = int(os.environ.get('SN56_PRECOMPILE_SHAPES_MAX', '96'))
            if len(plan) > cap:
                plan = [plan[j * len(plan) // cap] for j in range(cap)]
            if len(plan) % 2:
                plan.append(plan[-1])
            os.environ['SN56_LOSS_CKPT'] = '0'
            qat_mod.BATCH_PLAN = plan
            try:
                cfg1 = dataclasses.replace(cfg, max_steps=len(plan) // 2, accum=2)
                train(student, teacher, ql, examples, cfg1, log=lambda m: None, cache=TeacherCache(0.5))
            finally:
                qat_mod.BATCH_PLAN = None
            say(f'micro-batch shapes compiled: {len(plan)} micro-batches over {len(groups)} kinds of {len(ep)} ({time.time() - t_b:.0f} s)')
        except Exception as ex:
            say(f'micro-batch shapes not compiled ({type(ex).__name__}: {str(ex)[:160]})')
    if calib_rows:
        t_e = time.time()
        try:
            student.eval()
            qr.score_rows(student, calib_rows)
            say(f'candidate eval graphs compiled ({time.time() - t_e:.0f} s)')
        except Exception as ex:
            say(f'candidate eval graphs not compiled ({type(ex).__name__}: {str(ex)[:160]})')
    qat_mod.cache_stats(say, 'precompile')
    return 0
if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
