import dataclasses
import gc
import math
import json
import os
import shutil
import sys
import traceback
import time
from contextlib import nullcontext
import torch
from quantkit import fixed as fx
from quantkit.data import read_rows, supervised_examples
from quantkit.manifest import write_manifest
from quantkit.modelio import is_quantised_weight
from quantkit.heads import logits as head_logits
from quantkit.qat import QATConfig, TeacherCache, mse_init, overlap_sync, train, wrap

def attn_impl(model_dir) -> str | None:
    want = os.environ.get('SN56_ATTN', 'auto')
    if want != 'auto':
        return None if want in ('', 'default') else want
    try:
        cfg = json.load(open(os.path.join(str(model_dir), 'config.json')))
    except (OSError, ValueError):
        return None
    cfg = cfg.get('text_config') or cfg
    w = cfg.get('sliding_window')
    return 'eager' if isinstance(w, int) and 0 < w < 2048 and (cfg.get('use_sliding_window', True) is not False) else None

def token_cap(task) -> int | None:
    import glob
    v = os.environ.get('SN56_TOKENIZE_CAP', 'auto')
    if v != 'auto':
        return int(float(v)) or None
    params = sum((os.path.getsize(f) for f in glob.glob(os.path.join(str(task.model_dir), '*.safetensors')))) / 2 / 1000000000.0
    hours = float(getattr(task, 'hours', 0.0) or 0.0)
    return int(max(80000000.0, hours * 3600 * 70000 / max(params, 0.1)))

def _cap_note(task, examples, log) -> None:
    cap = token_cap(task)
    n = sum((len(a) for a, _ in examples))
    if cap and n >= cap:
        log(f'train split tokenised up to the cap: {len(examples)} rows, {n / 1000000.0:.1f}M tokens (SN56_TOKENIZE_CAP {cap / 1000000.0:.0f}M)')

def _pad_setup(task, log) -> None:
    import quantkit.qat as qat_pad
    impl = attn_impl(task.model_dir)
    qat_pad.PAD_MULT = int(os.environ.get('SN56_PAD_MULT', '') or (8 if impl == 'eager' else 1))
    if impl or qat_pad.PAD_MULT > 1:
        log(f"attention: student {impl or 'default'}, teacher {os.environ.get('SN56_ATTN_TEACHER') or 'default'}; micro-batch lengths padded to a multiple of {qat_pad.PAD_MULT}")

def _load(task, device: int=0, teacher: bool=False):
    from transformers import AutoModelForCausalLM
    kw = {}
    impl = os.environ.get('SN56_ATTN_TEACHER') or None if teacher else attn_impl(task.model_dir)
    if impl:
        kw['attn_implementation'] = impl
    return AutoModelForCausalLM.from_pretrained(str(task.model_dir), dtype=torch.bfloat16, device_map={'': device}, trust_remote_code=False, **kw).eval()
FIXED_CHAIN = {'SN56_FIXED_FREEZE_CODES': '1', 'SN56_FIXED_TRAIN_BIAS': '1', 'SN56_FIXED_LR_REST': '5e-5', 'SN56_FIXED_BLOCK_SHARE': '0.3', 'SN56_BLOCK_LR': '2e-4', 'SN56_CE_TEACHER_NLL': '8'}
FIXED_GPTQ = {'SN56_GPTQ_START': '1', 'SN56_GPTQ_SAMPLES': '512', 'SN56_GPTQ_SEQ': '1'}

def fixed_knob(name: str, chain: bool, off: str='0') -> str:
    v = os.environ.get(name)
    if v not in (None, ''):
        return v
    if name in FIXED_GPTQ:
        return FIXED_GPTQ[name]
    return FIXED_CHAIN[name] if chain and name in FIXED_CHAIN else off
LR_PER_RMS = 0.004

def auto_lr(model, names, log=print) -> float:
    if os.environ.get('SN56_LR'):
        return float(os.environ['SN56_LR'])
    ps = dict(model.named_parameters())
    rms = sorted((float(ps[n].detach().float().pow(2).mean().sqrt()) for n in names))
    lr = min(0.001, max(2e-05, LR_PER_RMS * rms[len(rms) // 2]))
    log(f'learning rate {lr:.2e} from median weight rms {rms[len(rms) // 2]:.5f}')
    return lr
FIXED_AR = {'SN56_FIXED_AUTOROUND': '1', 'SN56_AR_ITERS': '1000', 'SN56_GPTQ_START': '0', 'SN56_FIXED_BLOCK_SHARE': '0', 'SN56_FIXED_FREEZE_CODES': '0', 'SN56_FIXED_LR_REST': '0', 'SN56_FIXED_LAT_MARGIN': '0', 'SN56_CE_TEACHER_NLL': '0', 'SN56_AR_SAMPLES': '1024', 'SN56_AR_LR': '2e-3', 'SN56_AR_COMPILE': '1', 'SN56_FOLD': '0.15', 'SN56_PKL': '0.3', 'SN56_TCACHE_GPU_GB': '60', 'SN56_LR_FLOOR': '0.1', 'SN56_CE': '0.1', 'SN56_CE_LABELS_ONLY': '1', 'SN56_CE_SHORT': '0.3', 'SN56_MCPERM': '1', 'SN56_MCPERM_REPLACE': '1'}
FIXED_AR_3BIT = ('SN56_CE_SHORT', 'SN56_MCPERM')
FIXED_AR_BITS = {'SN56_CE_SHORT': ('SN56_CE_SHORT_BITS', '2,3'), 'SN56_MCPERM': ('SN56_MCPERM_BITS', '3'), 'SN56_MCPERM_REPLACE': ('SN56_MCPERM_REPLACE_BITS', '3')}
FIXED_AR_BIG = {'SN56_AR_ITERS': '2000', 'SN56_AR_SAMPLES': '2048'}
FIXED_AR_BIG_EXTRA = {'SN56_AR_SPEED': '1'}
_R2 = {}
R2_SAFE = {'SN56_QAT_PACK_STEPS': '0', 'SN56_QAT_FA3': '0', 'SN56_GEN_SIDE': '0'}
R2_RETRY_MIN_S = float(os.environ.get('SN56_RETRY_MIN_S', '240'))

def _safe(log, what: str, fn, default=None, tries: int=1):
    for k in range(tries):
        try:
            return fn()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return default() if callable(default) else default

def _twice(log, what: str, fn):
    try:
        return fn()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return fn()

def _init_tensor(name, w, spec, zeros, dev, log):
    for where in (dev, dev, torch.device('cpu')):
        try:
            g = mse_init(w.to(where), spec.weight_bits, spec.group_size, zeros)
            if where != dev:
                g = dataclasses.replace(g, q=g.q.to(dev), scale=g.scale.to(dev), zero=None if g.zero is None else g.zero.to(dev))
            return g
        except Exception as e:
            err = e
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    raise err

def _r2_publish_ar(task, base, spec, log) -> bool:
    if _R2.get('published') or 'ar' not in _R2:
        return False
    try:
        t, ar = (time.time(), _R2['ar'])
        for g in ar.values():
            g.bits = spec.weight_bits
        if not all((bool(torch.isfinite(g.scale).all()) for g in ar.values())):
            raise ValueError('AutoRound scales are not finite')
        state = fx.build_state_dict(base, spec, lambda n, w: ar[n], dict(_R2['rest']), weights=False)
        write_manifest(task.output_dir, task.task_id, 'fixed', fx.write_checkpoint(base, spec, state, task.output_dir))
        _R2['published'] = 1
        return True
    except Exception as e:
        return False

def _r2_flush(log) -> None:
    flush, p = (_R2.pop('flush', None), _R2.pop('precomp', None))
    if flush is not None:
        try:
            flush()
        except Exception:
            pass
    if p is not None and p.poll() is None:
        _stop_precompile(p, log)

def _r2_kept(log) -> bool:
    if _R2.get('published'):
        return True
    return False

def _r2_can_retry(task, reserve_s: float, log) -> bool:
    left = task.seconds_left()
    if left < R2_RETRY_MIN_S + reserve_s:
        return False
    os.environ.update(R2_SAFE)
    torch._dynamo.reset()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _R2['retry'] = 'ar' in _R2
    return True

def run_qat_fixed(task, base, spec, log, reserve_s: float=75.0) -> bool:
    added = []
    if os.environ.get('SN56_FIXED_AUTOROUND', '') == '' and spec.weight_bits <= int(os.environ.get('SN56_AR_MAX_BITS', '3')):
        for k, v in FIXED_AR.items():
            if k in FIXED_AR_BITS:
                ek, dflt = FIXED_AR_BITS[k]
                widths = os.environ.get('SN56_RECIPE3_BITS', '') or os.environ.get(ek, dflt)
                if str(spec.weight_bits) not in widths.split(','):
                    continue
            if k in FIXED_AR_BIG and str(spec.weight_bits) in os.environ.get('SN56_AR_BIG_BITS', '3').split(','):
                v = FIXED_AR_BIG[k]
            if os.environ.get(k, '') == '':
                os.environ[k] = v
                added.append(k)
        if str(spec.weight_bits) in os.environ.get('SN56_AR_BIG_BITS', '3').split(','):
            for k, v in FIXED_AR_BIG_EXTRA.items():
                if os.environ.get(k, '') == '':
                    os.environ[k] = v
                    added.append(k)
        log(f"fixed defaults: autoround + latent QAT ({', '.join((f'{k}={os.environ.get(k, chr(34) * 2)}' for k in (*FIXED_AR, *FIXED_AR_BIG_EXTRA)))})")
    import quantkit.qat as qat_mod
    drop0 = qat_mod._DROP
    labels_only0 = qat_mod._CE_LABELS_ONLY
    qat_mod._CE_LABELS_ONLY = os.environ.get('SN56_CE_LABELS_ONLY', '0') == '1'
    ce_short0 = qat_mod._CE_SHORT
    qat_mod._CE_SHORT = float(os.environ.get('SN56_CE_SHORT', '0') or 0)
    from quantkit import autoround as ar_mod
    _R2.clear()
    _R2.update(published=0, r=float('inf'))
    qat_mod.GUARD[0] = ar_mod.GUARD[0] = True
    env0 = {k: os.environ.get(k) for k in R2_SAFE}
    try:
        try:
            done = _run_qat_fixed(task, base, spec, log, reserve_s)
            _r2_flush(log)
            return done or _r2_kept(log) or _r2_publish_ar(task, base, spec, log)
        except Exception as e:
            failed = e.with_traceback(None)
            failed.__context__ = failed.__cause__ = None
        _r2_flush(log)
        if _r2_can_retry(task, reserve_s, log):
            try:
                done = _run_qat_fixed(task, base, spec, log, reserve_s)
                _r2_flush(log)
                return done or _r2_kept(log) or _r2_publish_ar(task, base, spec, log)
            except Exception as e:
                failed = e.with_traceback(None)
            _r2_flush(log)
        if os.environ.get('SN56_R2_GUARD') == '1':
            raise failed
        if _r2_kept(log) or _r2_publish_ar(task, base, spec, log):
            return True
        raise failed
    finally:
        qat_mod.GUARD[0] = ar_mod.GUARD[0] = False
        _R2.clear()
        for k, v in env0.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        qat_mod._CE_LABELS_ONLY = labels_only0
        qat_mod._CE_SHORT = ce_short0
        qat_mod._DROP = drop0
        for k in added:
            os.environ.pop(k, None)

def _fixed_cfg(budget, seed, lr, frozen, chain):
    from quantkit.e2e_run import host_gb_available
    bt = int(os.environ.get('SN56_QAT_BATCH', '4096'))
    cfg = QATConfig(seconds=budget, seed=seed, lr=lr, compile_layers=True, batch_tokens=bt, accum=max(1, int(os.environ.get('SN56_QAT_STEP_TOKENS', '8192')) // bt), schedule=os.environ.get('SN56_SCHEDULE', QATConfig.schedule), floor=float(os.environ.get('SN56_LR_FLOOR', str(QATConfig.floor))), wsd_decay=float(os.environ.get('SN56_WSD_DECAY', str(QATConfig.wsd_decay))), cache_teacher_gb=max(QATConfig.cache_teacher_gb, min(48.0, host_gb_available() - 30)), prompt_kl=float(os.environ.get('SN56_PKL', '0')), ce_weight=float(os.environ.get('SN56_CE', '0')), lr_scale_mult=1.0 if frozen else float(os.environ.get('SN56_FIXED_SCALE_MULT', str(QATConfig.lr_scale_mult))), lr_rest=float(fixed_knob('SN56_FIXED_LR_REST', chain, str(QATConfig.lr_rest))), train_bias=fixed_knob('SN56_FIXED_TRAIN_BIAS', chain) == '1')
    if os.environ.get('SN56_QAT_MAX_STEPS'):
        cfg.max_steps = int(os.environ['SN56_QAT_MAX_STEPS'])
        if os.environ.get('SN56_QAT_LR_REPLAY_WALL', '0') != '1':
            cfg.seconds = float('inf')
    return cfg

def _warm_vec_isa(log):
    if os.environ.get('SN56_VECISA_WARM', '1') != '1':
        return
    import threading

    def run():
        t = time.time()
        try:
            from torch._inductor import cpu_vec_isa
            isa = cpu_vec_isa.pick_vec_isa()
            log(f"inductor CPU ISA checked ahead: {isa or 'none'} ({time.time() - t:.0f} s, helper thread)")
        except Exception as e:
            log(f'inductor CPU ISA check ahead failed ({type(e).__name__}: {e})')
    threading.Thread(target=run, daemon=True, name='sn56-vecisa').start()

def _start_precompile(log, extra=None):
    if os.environ.get('SN56_PRECOMPILE', '1') != '1' or not torch.cuda.is_available():
        return None
    import subprocess
    import sys
    import tempfile
    import quantkit
    root = os.path.dirname(os.path.dirname(os.path.abspath(quantkit.__file__)))
    env = dict(os.environ, SN56_TCACHE_GPU_GB='0', PYTHONUNBUFFERED='1', PYTHONPATH=root + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
    if extra and os.environ.get('SN56_PRECOMPILE_MATCH_SEQ', '1') == '1':
        env.update(SN56_EXTRA_DATA=extra, SN56_PRECOMPILE_PREFILL='1')
    path = os.path.join(tempfile.gettempdir(), f'sn56_precompile_{os.getpid()}.log')
    ref_path = None
    if os.environ.get('SN56_PRECOMPILE_REF', '1') == '1' and os.environ.get('SN56_SELECT', '1') == '1' and (float(os.environ.get('SN56_CALIB_TRAIN', '0')) <= 0):
        ref_path = path[:-len('.log')] + '.ref.json'
        env['SN56_PRECOMPILE_REF_OUT'] = ref_path
    try:
        f = open(path, 'w')
        p = subprocess.Popen([sys.executable, '-m', 'quantkit.precompile'] + sys.argv[1:], env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        p.log_path, p.t0, p.ref_path = (path, time.time(), ref_path)
        log(f'precompile: side process {p.pid} compiles the QAT graphs during AutoRound (log {path})')
        _warm_vec_isa(log)
        return p
    except Exception as e:
        return None

def _precompiled_ref(p, task, rows, log):
    path = getattr(p, 'ref_path', None) if p is not None else None
    if not path or not os.path.exists(path):
        return None
    try:
        m = json.load(open(path))
        if m.get('rows') != len(rows) or m.get('path') != str(task.calibration_path) or (not m.get('ref', 0) > 0):
            log(f'calibration reference from the precompile process does not match ({m}); computing it')
            return None
        log(f"calibration reference {m['ref']:.6f} from the precompile process")
        return float(m['ref'])
    except Exception as ex:
        return None

def _stop_precompile(p, log) -> None:
    if p is None:
        return
    last = ''
    try:
        with open(p.log_path) as f:
            lines = [l.strip() for l in f if l.startswith('[precompile')]
            last = lines[-1] if lines else ''
    except OSError:
        pass
    if p.poll() is None:
        p.kill()
        p.wait()
        log(f'precompile still running at QAT start after {time.time() - p.t0:.0f} s: stopped ({last[:160]})')
    else:
        log(f'precompile ended (exit {p.returncode}): {last[:200]}')
_GEN = {}

def _start_gen_side(task, examples, seed: int, log):
    if os.environ.get('SN56_GEN_SIDE', '0') != '1' or not torch.cuda.is_available():
        return None
    import ctypes
    import signal
    import subprocess
    import tempfile
    py = os.environ.get('SN56_GEN_PY', '/opt/ev/bin/python')
    if not os.path.exists(py):
        log(f'gen side: no vLLM python at {py}; training on the given rows only')
        return None
    d = tempfile.mkdtemp(prefix=f'sn56_gen_{os.getpid()}_')
    rows, out, logp = (os.path.join(d, 'rows.jsonl'), os.path.join(d, 'gen.jsonl'), os.path.join(d, 'gen_side.log'))
    if examples is not None:
        with open(rows, 'w') as f:
            for ids, lab in examples:
                f.write(json.dumps({'input_ids': list(ids), 'labels': list(lab)}) + '\n')
    e = os.environ.get
    cmd = [py, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gen_side.py'), '--model', str(task.model_dir), '--rows', rows, '--out', out, '--mem', e('SN56_GEN_MEM', '0.2'), '--hard', e('SN56_GEN_HARD', '0.3'), '--rep', e('SN56_GEN_REP', '2'), '--cut', e('SN56_GEN_CUT', '0.3,0.7'), '--tokens', str(int(float(e('SN56_GEN_TOKENS', '3200000')) * _GEN.get('mult', 1.0))), '--seed', str(seed + 17), '--nll', e('SN56_GEN_NLL', 'hf'), '--kv-gb', e('SN56_GEN_KV_GB', '8'), '--nll-frac', e('SN56_GEN_NLL_FRAC', '1'), '--nll-ans', e('SN56_GEN_NLL_ANS', '0'), '--nll-attn', e('SN56_GEN_NLL_ATTN', ''), '--stream', e('SN56_GEN_STREAM', '1'), '--quant', e('SN56_GEN_QUANT', 'none'), '--kv-dtype', e('SN56_GEN_KV_DTYPE', 'auto'), '--max-seqs', e('SN56_GEN_MAX_SEQS', '512'), '--seconds', e('SN56_GEN_SECONDS', '0')]
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTORCH_CUDA_ALLOC_CONF')}
    env.setdefault('VLLM_DISABLE_COMPILE_CACHE', '1')
    for kv in filter(None, e('SN56_GEN_ENV', '').split(',')):
        k, _, v = kv.partition('=')
        env[k.strip()] = v
    if e('SN56_GEN_COMP'):
        cmd += ['--comp', e('SN56_GEN_COMP')]
    if e('SN56_GEN_ENGINES', '1') != '1':
        cmd += ['--engines', e('SN56_GEN_ENGINES')]
    if e('SN56_GEN_MPS_PCT'):
        env['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = e('SN56_GEN_MPS_PCT')
    die = lambda: ctypes.CDLL('libc.so.6').prctl(1, signal.SIGKILL)
    hfd, keep = (-1, ())
    seq = e('SN56_GEN_SEQ', '0') == '1'
    if seq:
        hard = os.path.join(d, 'hard.json')
        gfd = os.memfd_create('sn56_gen_states')
        cmd += ['--hard-from', hard, '--gen-fd', str(gfd)]
        cmd[cmd.index('--kv-gb') + 1] = e('SN56_GEN_KV_GB', '30')
        cmd[cmd.index('--max-seqs') + 1] = e('SN56_GEN_MAX_SEQS', '1024')
        cmd[cmd.index('--mem') + 1] = e('SN56_GEN_MEM', '0.85')
        keep = (gfd,)
        _GEN.update(hard=hard, gen_fd=gfd, gen_meta=out + '.gen.json', gen_idx=out + '.gidx.npy')
    elif e('SN56_GEN_REUSE', '1') == '1':
        try:
            from quantkit.e2e_run import host_gb_available
            hgb = min(48.0, host_gb_available() - 40)
            if hgb >= 4:
                hfd = os.memfd_create('sn56_teacher_states')
                cmd += ['--hid-fd', str(hfd), '--hid-gb', f'{hgb:.1f}']
                keep = (hfd,)
                _GEN.update(hid_fd=hfd, hid_meta=out + '.hid.json')
        except Exception:
            pass
    try:
        f = open(logp, 'w')
        if examples is None:
            sp = os.path.join(d, 'spec.json')
            json.dump({'dataset_path': str(task.dataset_path), 'dataset_type': task.dataset_type, 'model_dir': str(task.model_dir), 'calibration_path': str(task.calibration_path) if task.calibration_path else None, 'seed': seed, 'max_tokens': token_cap(task), 'rows': rows}, open(sp, 'w'))
            rp = subprocess.Popen([sys.executable, '-m', 'quantkit.gen_rows', sp], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, preexec_fn=die)
            _GEN.update(rows=rows, rows_p=rp)
            if not seq:
                cmd += ['--wait-rows', '300']
        p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, preexec_fn=die, pass_fds=keep, start_new_session=True)
    except Exception as ex:
        return None
    p.out, p.log_path, p.t0 = (out, logp, time.time())
    _GEN['p'] = p
    import atexit
    atexit.register(lambda: _GEN.get('p') is not None and _kill_group(_GEN['p'], 5.0))
    what = f'{len(examples)} rows' if examples is not None else 'the train split (tokenised by its helper quantkit.gen_rows: early start)'
    log(f"gen side: process {p.pid} writes teacher rows from the hardest {e('SN56_GEN_HARD', '0.3')} of {what} (log {logp})")
    return p

def start_gen_side_early(task, log):
    if _mc_replace_planned(task):
        return None
    if os.environ.get('SN56_GEN_SIDE', '0') != '1' or os.environ.get('SN56_GEN_EARLY', '1') != '1' or 'p' in _GEN:
        return None
    if os.environ.get('SN56_GEN_AUTO', '0') == '1':
        return None
    return _start_gen_side(task, None, int(os.environ.get('SN56_SEED', '0')), log)

def ar_seconds_est(task, gpu: float=1.0, left: float=0.0) -> float:
    import glob
    params = sum((os.path.getsize(f) for f in glob.glob(os.path.join(str(task.model_dir), '*.safetensors')))) / 2
    try:
        cfg = json.load(open(os.path.join(str(task.model_dir), 'config.json')))
        cfg = cfg.get('text_config') or cfg
        layers = int(cfg['num_hidden_layers'])
        emb = int(cfg['vocab_size']) * int(cfg['hidden_size']) * (1 if cfg.get('tie_word_embeddings', True) else 2)
    except Exception:
        return float(os.environ.get('SN56_AR_SHARE', '0.6')) * left
    per = max(0.0, params - emb) / max(layers, 1) / 1000000.0
    ms = (5.0 + 0.16 * per) / max(gpu, 0.1)
    est = layers * float(os.environ.get('SN56_AR_ITERS', '1000')) * ms / 1000 + 30.0
    return min(est, float(os.environ.get('SN56_AR_SHARE', '0.6')) * left) if left > 0 else est

def gen_auto_mult(task, examples, reserve_s: float, log) -> float:
    import glob
    e = os.environ.get
    bits = str(getattr(getattr(task, 'spec', None), 'weight_bits', ''))
    if not e('SN56_GEN_AUTO_MULTS') and bits in {b.strip() for b in e('SN56_GEN_OFF_BITS', '3').split(',') if b.strip()}:
        log(f'gen auto: {bits}-bit is in SN56_GEN_OFF_BITS -> 0x generated data')
        return 0.0
    n = max(1, sum((len(ids) for ids, _ in examples)))
    params = sum((os.path.getsize(f) for f in glob.glob(os.path.join(str(task.model_dir), '*.safetensors')))) / 2 / 1000000000.0
    name = ''
    try:
        name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    gpu = float(e('SN56_GEN_AUTO_PCIE', '0.65')) if 'pcie' in name.lower() else 1.0
    speed = float(e('SN56_GEN_AUTO_K', '70000')) / max(params, 0.1) * gpu
    left = max(0.0, task.seconds_left() - reserve_s)
    ar = ar_seconds_est(task, gpu, left) if e('SN56_FIXED_AUTOROUND', '0') == '1' else 0.0
    T = max(0.0, left - ar)
    share = T / max(left, 1.0)
    e0 = T * speed / n
    bounds = [float(x) for x in e('SN56_GEN_AUTO_BOUNDS', '3,8').split(',')]
    mults = [float(x) for x in e('SN56_GEN_AUTO_MULTS', '0,1,3').split(',')]
    mult = mults[min(sum((1 for b in bounds if e0 >= b)), len(mults) - 1)]
    log(f"gen auto: QAT ~{T:.0f} s ({share:.2f} of the time left; AutoRound ~{ar:.0f} s) x ~{speed / 1000.0:.1f}k tok/s ({params:.2f}B params, {name or 'no GPU name'}{(', PCIe x' + str(gpu) if gpu != 1.0 else '')}) / {n / 1000000.0:.2f}M train tokens -> E0 {e0:.2f} -> {mult:g}x generated data (bounds {bounds}, multipliers {mults})")
    return mult

def _kill_group(p, timeout: float=20.0) -> None:
    import signal
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        if p.poll() is None:
            p.kill()
    p.wait()
    t = time.time()
    while time.time() - t < timeout:
        try:
            os.killpg(p.pid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.1)

def _collect_gen_side(p, log) -> str | None:
    if p is None:
        return None
    wait = float(os.environ.get('SN56_GEN_WAIT', '0'))
    t = time.time()
    while p.poll() is None and (not os.path.exists(p.out)) and (time.time() - t < wait):
        time.sleep(1)
    t1 = time.time()
    while p.poll() is None and os.path.exists(p.out) and (time.time() - t1 < 0.5):
        time.sleep(0.25)
    waited, code = (time.time() - t, p.poll())
    _kill_group(p)
    _GEN.pop('p', None)
    try:
        tail = [l.strip() for l in open(p.log_path) if l.startswith(('[gen_side', 'GEN_SIDE', 'Traceback')) or 'Error' in l][-2:]
    except OSError:
        tail = []
    ok = os.path.exists(p.out)
    log(f"gen side: {('rows ready' if ok else 'no rows')} {time.time() - p.t0:.0f} s after its start (waited {waited:.0f} s at the QAT start; exit {p.returncode}): {' | '.join((x[:200] for x in tail))}")
    return p.out if ok else None

def seq_teacher_pass(teacher, examples, log) -> bool:
    if 'hard' not in _GEN:
        return False
    from quantkit.e2e_run import host_gb_available
    from quantkit.gen_side import HidSink, nll_hf, pick_hard
    t0 = time.time()
    rows = [{'input_ids': list(ids), 'labels': list(lab)} for ids, lab in examples]
    hfd = os.memfd_create('sn56_teacher_states')
    meta = _GEN['hard'] + '.hid.json'
    sink = HidSink(hfd, rows, max(4.0, min(48.0, host_gb_available() - 40)) * 2 ** 30)
    tdrop = float(os.environ.get('SN56_TDROP', '0') or 0)
    hooks = teacher_dropout(teacher, tdrop, log) if tdrop > 0 else []
    if os.environ.get('SN56_GEN_TP_COMPILE', '1') == '1':
        from quantkit.qat import compile_layers
        compile_layers(teacher)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    nll = nll_hf(None, rows, max_tokens=int(os.environ.get('SN56_GEN_TP_TOKENS', '32768')), model=teacher, sink=sink, fused=os.environ.get('SN56_GEN_TP_FUSED', '1') == '1')
    for h in hooks:
        h.remove()
    peak = torch.cuda.max_memory_reserved() / 2 ** 30 if torch.cuda.is_available() else 0.0
    sink.finish(meta, time.time() - t0)
    _GEN.update(hid_fd=hfd, hid_meta=meta)
    _GEN['teacher_nll'] = sum(nll) / max(len(nll), 1)
    log(f"teacher pass: mean label NLL over the {len(nll)} train rows {_GEN['teacher_nll']:.4f}")
    idx = pick_hard(nll, min(1.0, float(os.environ.get('SN56_GEN_HARD', '0.3')) * _GEN.get('mult', 1.0)))
    with open(_GEN['hard'] + '.tmp', 'w') as f:
        json.dump({'idx': idx}, f)
    os.replace(_GEN['hard'] + '.tmp', _GEN['hard'])
    log(f'teacher pass: {len(rows)} train rows, states of {sink.k} ({sink.bytes / 2 ** 30:.1f} GB) for the QAT teacher cache, {len(idx)} hard rows to the gen side ({time.time() - t0:.1f} s; trainer GPU peak {peak:.1f} GiB reserved)')
    return True

def teacher_dropout(teacher, p: float, log) -> list:
    import torch.nn.functional as F

    def hook(_m, _a, out):
        if isinstance(out, tuple):
            return (F.dropout(out[0], p, True),) + tuple(out[1:])
        return F.dropout(out, p, True)
    mods = [m for n, m in teacher.named_modules() if '.layers.' in f'.{n}' and n.rsplit('.', 1)[-1] in ('mlp', 'self_attn')]
    log(f"teacher pass: dropout {p:g} on {len(mods)} attention / MLP outputs (SN56_TDROP; train rows' teacher states only)")
    return [m.register_forward_hook(hook) for m in mods]

def seq_wait_gen(p, log) -> str | None:
    t = time.time()
    lim = float(os.environ.get('SN56_GEN_SEQ_WAIT', '900'))
    while p.poll() is None and (not os.path.exists(p.out)) and (time.time() - t < lim):
        time.sleep(0.2)
    out = _collect_gen_side(p, log)
    log(f'gen side (sequential): waited {time.time() - t:.1f} s for its rows')
    return out

def _gen_states_meta(examples, log):
    import numpy as np
    import quantkit.qat as qat_mod
    fd, mp, ip = (_GEN.get('gen_fd', -1), _GEN.get('gen_meta'), _GEN.get('gen_idx'))
    if fd < 0 or not mp or (not os.path.exists(mp)) or (not os.path.exists(ip)):
        return None
    try:
        m = json.load(open(mp))
        first = qat_mod.NOSWITCH_FROM
        path = os.environ.get('SN56_EXTRA_DATA', '')
        if first is None or not path or os.environ.get('SN56_EXTRA_REPEAT', '1') not in ('', '1'):
            return None
        src = [json.loads(line) for line in open(path) if line.strip()]
        if len(src) != m['rows'] or first + len(src) > len(examples):
            log(f"generated rows' states: {m['rows']} rows vs {len(src)} in the file; not used")
            return None
        for r, row in zip(range(len(src)), src):
            if list(examples[first + r][0]) != row['input_ids']:
                log("generated rows' states: the rows are not the examples' extra rows; not used")
                return None
        H = int(m['hidden'])
        size = os.fstat(fd).st_size
        import mmap
        stage = torch.frombuffer(mmap.mmap(fd, size, access=mmap.ACCESS_READ), dtype=torch.bfloat16).view(-1, H)
        need = sum((len(r['input_ids']) - 1 for r in src)) * H * 2
        return {'rows': len(src), 'first': first, 'src': src, 'start': m['start'], 'gidx': np.load(ip), 'stage': stage, 'H': H, 'gb': need / 2 ** 30}
    except Exception as ex:
        return None

def _prefill_items(examples, prompts: bool, hidden: int, log):
    import mmap
    from quantkit.gen_side import rows_digest
    fd, meta = (_GEN.pop('hid_fd', -1), _GEN.pop('hid_meta', None))
    if fd < 0:
        return None
    try:
        if not meta or not os.path.exists(meta):
            log('teacher states: none from the gen side (its NLL had not finished); the teacher runs in QAT')
            return None
        m = json.load(open(meta))
        k, H = (int(m['rows']), int(m['hidden']))
        if k < 1 or k > len(examples) or H != hidden or (rows_digest((examples[i][0] for i in range(k))) != m['digest']):
            log(f'teacher states: rows do not match the examples ({k} rows, hidden {H}); not used')
            return None
        size = os.fstat(fd).st_size
        if size < m['bytes']:
            log(f"teacher states: {size} bytes, {m['bytes']} expected; not used")
            return None
        base = torch.frombuffer(mmap.mmap(fd, size, access=mmap.ACCESS_COPY), dtype=torch.bfloat16)
        gen = _gen_states_meta(examples, log)
        o, items, offs = (0, [], [])
        for i in range(k):
            ids, lab = examples[i]
            c = max(len(ids) - 1, 0)
            offs.append(o)
            t = base[o:o + c * H].view(c, H)
            o += c * H
            if not prompts:
                t = t.index_select(0, torch.tensor([j for j in range(c) if lab[j + 1] != -100], dtype=torch.long))
            if t.shape[0] == 0:
                break
            items.append(t)
        gitems = []
        if gen:
            for r, row in enumerate(gen['src']):
                s0 = gen['start'][r]
                i, c, L = (row.get('src'), row.get('cut'), len(row['input_ids']))
                if s0 < 0 or i is None or i >= len(offs):
                    continue
                g = gen['stage'].index_select(0, torch.as_tensor(gen['gidx'][s0:s0 + (L - c)], dtype=torch.long))
                t = torch.cat([base[offs[i]:offs[i] + (c - 1) * H].view(c - 1, H), g]) if prompts else g
                gitems.append((gen['first'] + r, i, t))
            gen['stage'] = None
        return {'m': m, 'H': H, 'prompts': prompts, 'items': items, 'n_offs': len(offs), 'gitems': gitems, 'gen': gen, 'rows': len(examples)}
    except Exception as ex:
        return None
    finally:
        os.close(fd)
        if _GEN.get('gen_fd', -1) >= 0:
            os.close(_GEN.pop('gen_fd'))

def prefill_early(examples, hidden: int, log):
    if os.environ.get('SN56_PREFILL_EARLY', '1') != '1' or _GEN.get('hid_fd', -1) < 0:
        return None
    from concurrent.futures import ThreadPoolExecutor
    try:
        prompts = float(os.environ.get('SN56_PKL', '0')) > 0
        pool = ThreadPoolExecutor(1, thread_name_prefix='sn56-prefill')
        fut = pool.submit(_prefill_items, examples, prompts, hidden, log)
        pool.shutdown(wait=False)
        log('teacher states: cache entries prepared on a helper thread during fold and AutoRound')
        return fut
    except Exception as ex:
        return None

def teacher_prefill(examples, cfg, teacher, log, early=None):
    from quantkit.e2e_run import host_gb_available
    from quantkit.qat import _hidden, collate, positions
    prompts = cfg.prompt_kl > 0
    if early is not None:
        prep = early.result()
        if prep is not None and (prep['prompts'] != prompts or prep['rows'] != len(examples)):
            log(f"teacher states: prepared for other examples ({prep['rows']} rows, prompts {prep['prompts']}); not used")
            return None
    else:
        prep = _prefill_items(examples, prompts, teacher.config.hidden_size, log)
    if prep is None:
        return None
    try:
        m, gen = (prep['m'], prep['gen'])
        gb = max(cfg.cache_teacher_gb, min(48.0, host_gb_available() + m['bytes'] / 2 ** 30 - 30))
        cache = TeacherCache(gb + (gen['gb'] if gen else 0.0))
        n_in, n_offs = (0, prep['n_offs'])
        for i, t in enumerate(prep['items']):
            if not cache.prefill(i, t):
                n_offs = i + 1
                break
            n_in += 1
        n_gen = 0
        for j, i, t in prep['gitems']:
            if i >= n_offs:
                continue
            if not cache.prefill(j, t):
                break
            n_gen += 1
        prep.clear()
        dev = next(teacher.parameters()).device
        rng = __import__('random').Random(0)
        chk = rng.sample(range(n_in), min(2, n_in))
        if n_gen:
            chk += rng.sample([i for i in range(gen['first'], gen['first'] + gen['rows']) if i in cache.d], min(2, n_gen))
        with torch.no_grad():
            ids_c, _, att_c = collate(examples, chk, dev)
            fa_c, _, _ = positions(examples, chk, prompts, dev)
            ref = _hidden(teacher, ids_c, att_c, fa_c).float()
            got = torch.cat([cache.d[i] for i in chk]).to(dev).float()
        rel = float((ref - got).abs().mean() / ref.abs().mean().clamp_min(1e-12))
        lim = float(os.environ.get('SN56_GEN_REUSE_MAX_REL', '0.02'))
        if float(os.environ.get('SN56_TDROP', '0') or 0) > 0:
            lim = max(lim, float(os.environ.get('SN56_TDROP_MAX_REL', '5')))
        if not rel <= lim:
            log(f'teacher states: rows {chk} recomputed differ by {rel:.4f} (> {lim}); not used')
            return None
        log(f"teacher states from the gen side: {n_in} of {len(examples)} examples prefilled ({m['bytes'] / 2 ** 30:.1f} GB, its NLL forward {m.get('seconds', 0):.0f} s; recomputed check rel {rel:.5f}); the QAT teacher runs on the rest only")
        if gen:
            log(f"generated rows' teacher states (vLLM decode): {n_gen} of {gen['rows']} rows prefilled")
        return cache
    except Exception as ex:
        return None
_PREFETCH = {}

def prefetch_examples(task, log) -> None:
    try:
        if start_gen_side_early(task, log) is not None:
            return
    except Exception:
        pass
    if os.environ.get('SN56_PREFETCH_DATA', '1') != '1':
        return
    from concurrent.futures import ThreadPoolExecutor
    seed = int(os.environ.get('SN56_SEED', '0'))

    def work():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(task.model_dir))
        return (tok, supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=token_cap(task), max_len=2048, seed=seed, exclude=task.calibration_path, log=log))
    pool = ThreadPoolExecutor(1)
    _PREFETCH[task.task_id, seed] = pool.submit(work)
    pool.shutdown(wait=False)

def extra_examples(log=print, max_len: int=2048) -> list:
    import json
    path = os.environ.get('SN56_EXTRA_DATA', '')
    if not path:
        return []
    rep = int(os.environ.get('SN56_EXTRA_REPEAT', '1') or 1)
    rows, skipped, n_lab = ([], 0, 0)
    with open(path) as f:
        for n_line, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                ids, lab = ([int(x) for x in r['input_ids']], [int(x) for x in r['labels']])
            except Exception as e:
                skipped += 1
                continue
            k = sum((x != -100 for x in lab[1:]))
            if len(ids) != len(lab) or len(ids) > max_len or k == 0:
                skipped += 1
                continue
            rows.append((ids, lab))
            n_lab += k
    log(f'extra training rows (SN56_EXTRA_DATA): {len(rows)} from {path} x {rep} copies ({n_lab} label tokens each pass; {skipped} skipped)')
    return rows * rep
_MC = {'rows': []}

def _mc_replace_planned(task) -> bool:
    if os.environ.get('SN56_MCPERM_REPLACE', '') != '':
        return mc_replace_enabled(default_mcp='1')
    w = str(getattr(getattr(task, 'spec', None), 'weight_bits', ''))
    widths = os.environ.get('SN56_RECIPE3_BITS', '') or os.environ.get('SN56_MCPERM_REPLACE_BITS', '3')
    return w in widths.split(',') and int(os.environ.get('SN56_MCPERM', '1') or 0) > 0

def mc_replace_enabled(*, default_mcp: str='0') -> bool:
    return os.environ.get('SN56_MCPERM_REPLACE', '0') == '1' and int(os.environ.get('SN56_MCPERM', default_mcp) or 0) > 0

def _replace_mc_examples(examples, source_rows, shuffled_rows, task, tok, seed, log):
    from collections import defaultdict, deque
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from quantkit.data import CalibrationIndex

    def key(example):
        ids, labels = example
        return (tuple(ids), tuple(labels))
    with TemporaryDirectory() as tmp:

        def encode(name, rows):
            path = Path(tmp) / name
            path.write_text(json.dumps(rows))
            return supervised_examples(path, task.dataset_type, tok, max_len=sys.maxsize, seed=seed)

        def encode_pairs(src, shuf):
            try:
                a, b = (encode('sources.json', src), encode('shuffled.json', shuf))
                if len(a) == len(src) and len(b) == len(shuf):
                    return (a, b)
            except Exception:
                pass
            bad[0] += len(src) == 1
            if len(src) == 1 or bad[0] > 64:
                return ([], [])
            h = len(src) // 2
            (a0, b0), (a1, b1) = (encode_pairs(src[:h], shuf[:h]), encode_pairs(src[h:], shuf[h:]))
            return (a0 + a1, b0 + b1)
        bad = [0]
        sources, shuffled = encode_pairs(source_rows, shuffled_rows)
    pairs = [(original, replacement) for original, replacement in zip(sources, shuffled, strict=True) if len(replacement[0]) <= 2048]
    if task.calibration_path is not None and Path(task.calibration_path).exists():
        try:
            index = CalibrationIndex(task.calibration_path, tok)
            hits = index.mask([row[0] for _, row in pairs], [row[1] for _, row in pairs])
        except Exception as e:
            hits = [False] * len(pairs)
        pairs = [pair for pair, hit in zip(pairs, hits, strict=True) if not hit]
    by_source = defaultdict(deque)
    for original, replacement in pairs:
        by_source[key(original)].append(replacement)
    out = []
    swapped = 0
    for row in examples:
        candidates = by_source.get(key(row))
        if candidates:
            row = candidates.popleft()
            swapped += 1
        out.append(row)
    log(f'MC shuffle REPLACE: {swapped} original rows swapped in place ({len(examples)} -> {len(out)}); before teacher pass and prefill')
    return out

def mc_shuffle_rows(task, tok, seed: int, log=print, *, replace_in=None) -> list:
    import json
    import random
    import re
    import tempfile
    from pathlib import Path
    k = int(os.environ.get('SN56_MCPERM', '0') or 0)
    unchanged = replace_in if replace_in is not None else []
    if k <= 0:
        return unchanged
    if replace_in is not None and k != 1:
        k = 1
    try:
        dt = task.dataset_type if isinstance(task.dataset_type, dict) else {}
        fi, fn, fo = (dt.get('field_instruction') or 'instruct', dt.get('field_input') or 'input', dt.get('field_output') or 'output')
        rows = read_rows(task.dataset_path, log)
        if not isinstance(rows, list):
            return unchanged
        opt = re.compile('\\nA([:.]) (.*?)\\nB\\1 (.*?)\\nC\\1 (.*?)\\nD\\1 (.*?)(\\s*)$', re.S)
        ref = re.compile('\\b[ABCD]\\s*(?:and|or|&|,)\\s*[ABCD]\\b|\\b(?:[Cc]hoices?|[Oo]ptions?|[Aa]nswers?|[Ss]tatements?)\\s+\\(?[ABCD]\\b|\\([ABCD]\\)|\\b(?:[Aa]bove|[Bb]elow)\\b')
        closing = re.compile('\\s+(?:Choose|Select|Pick|Give|Answer)\\b[^\\n]*\\bA\\b[^\\n]*\\bD\\b[^\\n]*$')
        rng = random.Random(seed + 911)
        aug, sources, n_mc, skipped = ([], [], 0, 0)
        for i_row, r in enumerate(rows):
            try:
                if not isinstance(r, dict):
                    continue
                o = str(r.get(fo, '')).strip()
                if o not in ('A', 'B', 'C', 'D'):
                    continue
                field = next((f for f in (fi, fn) if isinstance(r.get(f), str) and opt.search(r[f])), None)
                if field is None:
                    continue
                m = opt.search(r[field])
                sep, opts, tail = (m.group(1), [m.group(i) for i in range(2, 6)], m.group(6))
                ci = closing.search(opts[3])
                if ci:
                    opts[3], tail = (opts[3][:ci.start()], ci.group(0) + tail)
                if any((ref.search(x) for x in opts)):
                    skipped += 1
                    continue
                n_mc += 1
                ans = 'ABCD'.index(o)
                perms = set()
                while len(perms) < min(k, 23):
                    p = list(range(4))
                    rng.shuffle(p)
                    if p != [0, 1, 2, 3]:
                        perms.add(tuple(p))
                for p in sorted(perms):
                    txt = r[field][:m.start()] + ''.join((f"\n{'ABCD'[j]}{sep} {opts[p[j]]}" for j in range(4))) + tail
                    aug.append({**r, field: txt, fo: str(r[fo]).replace(o, 'ABCD'[p.index(ans)])})
                    if replace_in is not None:
                        sources.append(r)
            except Exception:
                pass
        if not aug:
            log(f'MC shuffle (SN56_MCPERM={k}): no option-list MC rows ({skipped} skipped)')
            return unchanged
        if replace_in is not None:
            return _replace_mc_examples(replace_in, sources, aug, task, tok, seed, log)
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
            json.dump(aug, f)
        ex = supervised_examples(Path(f.name), task.dataset_type, tok, max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
        os.unlink(f.name)
        log(f'MC shuffle (SN56_MCPERM={k}): {len(ex)} shuffled rows from {n_mc} MC train rows ({skipped} skipped: an option refers to other options); own rows, label CE')
        return ex
    except Exception as e:
        return unchanged

def add_extra(examples: list, log=print) -> list:
    import quantkit.qat as qat_mod
    if _MC['rows']:
        examples = examples + _MC['rows']
    extra = extra_examples(log)
    qat_mod.NOSWITCH_FROM = len(examples) if extra else None
    if extra:
        log(f'extra rows {len(examples)}..{len(examples) + len(extra) - 1}: KL only (no label-loss switch)')
    return examples + extra

def helper_examples(log, timeout: float=300.0):
    rp, t_w = (_GEN.pop('rows_p'), time.time())
    try:
        rp.wait(timeout=timeout)
        if rp.returncode == 0 and os.path.exists(_GEN['rows']):
            with open(_GEN['rows']) as f:
                ex = [(r['input_ids'], r['labels']) for r in map(json.loads, f)]
            log(f"train split tokenised by the gen side's helper ({len(ex)} examples; waited {time.time() - t_w:.1f} s)")
            return ex
        log(f"gen side's tokenising failed (exit {rp.returncode}); tokenising now")
    except Exception:
        pass
    return None

def _calib_rows(path, vocab: int, log) -> list:
    from quantkit.calib import load_calibration
    try:
        rows = load_calibration(path)
    except Exception as e:
        data = json.loads(open(path, encoding='utf-8', errors='replace').read())
        rows = data.get('examples', []) if isinstance(data, dict) else data
    ok = [_row_ok(e, vocab) for e in rows]
    good = [e for e, k in zip(rows, ok) if k]
    if len(good) < len(rows):
        bad = [i for i, k in enumerate(ok) if not k]
    if not good:
        raise ValueError('no usable calibration row')
    return good

def _row_ok(e, vocab: int) -> bool:
    try:
        a, b = (e['input_ids'], e['labels'])
        return len(a) == len(b) and len(a) > 1 and (0 <= min(a)) and (max(a) < vocab) and (max(b) < vocab) and any((x != -100 for x in b[1:]))
    except Exception:
        return False

def _in_vocab(examples, vocab: int, log) -> list:
    out = [e for e in examples if e[0] and max(e[0]) < vocab and (max(e[1]) < vocab)]
    if len(out) < len(examples):
        bad = next((e for e in examples if not (e[0] and max(e[0]) < vocab and (max(e[1]) < vocab))))
        return out
    return examples

def few_rows_fallback(task, tok, examples, seed, log) -> list:
    try:
        cut = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=token_cap(task), max_len=2048, seed=seed, exclude=task.calibration_path, log=log, truncate=True)
        if len(cut) > len(examples):
            examples = cut
    except Exception:
        pass
    if len(examples) < 100 and task.calibration_path and task.calibration_path.exists():
        try:
            from quantkit.calib import load_calibration
            cal = [(list(e['input_ids']), list(e['labels'])) for e in load_calibration(task.calibration_path) if len(e['input_ids']) <= 2048]
            examples = list(examples) + cal
        except Exception:
            pass
    return examples

def _hook_ids(student) -> dict:
    ms = [getattr(layer, k, None) for layer in student.model.layers for k in ('mlp', 'self_attn')]
    return {m: set(m._forward_hooks) for m in ms if m is not None}

def _qat_resume(student, ql: dict, cfg, clock, hooks0: dict, left: float, stuck: int, diverged: bool, log) -> bool:
    import quantkit.qat as qat_mod
    overlap_sync()
    for m, keep in hooks0.items():
        for k in [k for k in m._forward_hooks if k not in keep]:
            del m._forward_hooks[k]
    for p in student.parameters():
        p.grad = None
    if clock is not None:
        clock.deferred, clock.pending, clock.norms, clock.scale_g = ([], None, [], 1.0)
    good, cfg.good = (cfg.good, None)
    if good is not None and (not good.finite()):
        if not good.restore():
            raise qat_mod.BrokenWeights('QAT weights not finite and no good copy')
    del good
    for q in ql.values():
        if hasattr(q, 'reset_moments'):
            q.reset_moments()
            q.requant()
        elif getattr(q, 'cached', None) is not None:
            q.cached = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    f = min(max(cfg.frac, 0.0), 0.999)
    rem = min(cfg.seconds * (1.0 - f), left)
    if stuck > 3 or rem < 20:
        return False
    cfg.seconds = rem / (1.0 - f)
    cfg.paused_s = -f * cfg.seconds
    cfg.seed += 1000
    cfg.epochs_drawn = 0
    if diverged:
        cfg.lr *= 0.5
    return True

def _run_qat_fixed(task, base, spec, log, reserve_s: float=75.0) -> bool:
    from transformers import AutoTokenizer
    seed = int(os.environ.get('SN56_SEED', '0'))
    retry = _R2 if _R2.get('retry') else {}
    fut = _PREFETCH.pop((task.task_id, seed), None)
    got = (retry['tok'], retry['ar_examples']) if retry else None
    if fut is not None:
        try:
            got = fut.result()
        except Exception:
            pass
    if got is None and _GEN.get('rows_p') is not None:
        ex_ = helper_examples(log)
        got = (None, ex_) if ex_ is not None else None
    if got is not None:
        tok, examples = got
        if tok is None:
            tok = _twice(log, 'tokenizer', lambda: AutoTokenizer.from_pretrained(str(task.model_dir)))
        else:
            log(f'train split tokenised in the background ({len(examples)} examples)')
    else:
        tok = _twice(log, 'tokenizer', lambda: AutoTokenizer.from_pretrained(str(task.model_dir)))
        examples = _safe(log, 'tokenising', lambda: supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=token_cap(task), max_len=2048, seed=seed, exclude=task.calibration_path, log=log), list, 2)
    if len(examples) < 100:
        examples = few_rows_fallback(task, tok, examples, seed, log)
    if len(examples) < 8:
        log('too few training examples for QAT')
        return False
    vocab = _safe(log, 'embedding size', lambda: int(base.shape(next(iter([n for n in base.names if n.endswith('embed_tokens.weight')])))[0]), 2 ** 31)
    examples = _in_vocab(examples, vocab, log)
    _cap_note(task, examples, log)
    ar_examples = examples
    if retry:
        examples = retry['examples']
    elif mc_replace_enabled():
        _MC['rows'] = []
        examples = mc_shuffle_rows(task, tok, seed, log, replace_in=examples)
    else:
        _MC['rows'] = mc_shuffle_rows(task, tok, seed, log)
    if os.environ.get('SN56_GEN_SIDE', '0') == '1' and os.environ.get('SN56_GEN_AUTO', '0') == '1' and ('p' not in _GEN):
        _GEN['mult'] = _safe(log, 'gen auto', lambda: gen_auto_mult(task, examples, reserve_s, log), 0.0)
    gen_p = None if retry else _GEN.get('p') or (None if _GEN.get('mult') == 0 else _safe(log, 'gen side', lambda: _start_gen_side(task, examples, seed, log)))
    calib_hold, calib_add = (None, [])
    precomp = None
    calib_train = float(os.environ.get('SN56_CALIB_TRAIN', '0'))
    if calib_train > 0 and task.calibration_path and task.calibration_path.exists():
        try:
            import random
            rows = _calib_rows(task.calibration_path, vocab, log)
            order = list(range(len(rows)))
            random.Random(seed + 7).shuffle(order)
            pick = os.environ.get('SN56_CALIB_PICK', '')
            if pick in ('low', 'high') and all((r.get('reference_loss') is not None for r in rows)):
                order.sort(key=lambda i: float(rows[i]['reference_loss']), reverse=pick == 'high')
            k = int(round(len(rows) * min(calib_train, 1.0)))
            rep = int(os.environ.get('SN56_CALIB_REPEAT', '4'))
            add = [(list(rows[i]['input_ids']), list(rows[i]['labels'])) for i in order[:k] if len(rows[i]['input_ids']) <= 2048]
            calib_add = add * rep
            calib_hold = [rows[i] for i in order[k:]]
            log(f'calibration rows trained on: {len(add)} of {len(rows)} x {rep} copies; {len(calib_hold)} kept for selection')
        except Exception as e:
            calib_hold, calib_add = (None, [])
    teacher = _twice(log, 'teacher load', lambda: _load(task, teacher=True))
    student = _twice(log, 'student load', lambda: _load(task))
    _safe(log, 'padding setup', lambda: _pad_setup(task, log))
    for p in teacher.parameters():
        p.requires_grad_(False)
    seq_rows = None
    if gen_p is not None and 'hard' in _GEN:
        try:
            if seq_teacher_pass(teacher, examples, log):
                seq_rows = seq_wait_gen(gen_p, log)
                gen_p = None
                if os.environ.get('SN56_GEN_SEQ_EXIT') == '1':
                    log('SN56_GEN_SEQ_EXIT: sequential phase done; exiting')
                    import signal
                    os.kill(os.getppid(), signal.SIGTERM)
                    os._exit(0)
        except Exception as e:
            if _GEN.get('p') is not None:
                _kill_group(_GEN.pop('p'))
            gen_p = None
        torch.cuda.empty_cache()
    import quantkit.qat as qat_mod
    if os.environ.get('SN56_DROP_GATE_NLL', '') and qat_mod._DROP > 0:
        tn, thr = (_GEN.get('teacher_nll'), float(os.environ['SN56_DROP_GATE_NLL']))
        if tn is None:
            log(f'dropout gate: no teacher NLL (no sequential teacher pass): dropout p={qat_mod._DROP} kept')
        elif tn < thr:
            log(f'dropout gate: teacher train NLL {tn:.4f} < {thr:g}: dropout OFF for this task')
            qat_mod._DROP = 0.0
        else:
            log(f'dropout gate: teacher train NLL {tn:.4f} >= {thr:g}: dropout p={qat_mod._DROP} ON')
    qat_examples, early = (None, None)
    if seq_rows and os.environ.get('SN56_PREFILL_EARLY', '1') == '1' and (float(os.environ.get('SN56_GEN_FIXED_S', '0')) <= 0):
        if not os.environ.get('SN56_EXTRA_DATA'):
            os.environ['SN56_EXTRA_DATA'] = seq_rows
        qat_examples = _safe(log, 'extra rows', lambda: add_extra(examples + calib_add, log), lambda: examples + calib_add)
        early = prefill_early(qat_examples, teacher.config.hidden_size, log)
    fold_p = 0.0 if retry else float(os.environ.get('SN56_FOLD', '0') or 0)
    if fold_p > 0:
        try:
            rel = fold_student(student, ar_examples, fold_p, seed, log)
            bad = not rel <= float(os.environ.get('SN56_FOLD_MAX_REL', '1e-3'))
        except Exception as e:
            bad = True
        if bad:
            log('fold undone: the student is reloaded unfolded')
            del student
            gc.collect()
            torch.cuda.empty_cache()
            student = _load(task)
    names = [n for n, p in student.named_parameters() if n.startswith('model.layers.') and is_quantised_weight(n, list(p.shape))]
    zeros = (-1, 0) if not spec.symmetric else (0,)
    lr = _safe(log, 'lr rule', lambda: auto_lr(student, names, log), 0.0001)
    dev0 = next(student.parameters()).device
    inits = {n: _init_tensor(n, dict(student.named_parameters())[n].data, spec, zeros, dev0, log) for n in names}
    shrink = float(os.environ.get('SN56_SCALE_SHRINK', '1') or 1)
    if shrink != 1.0:
        inits = {n: shrink_init(dict(student.named_parameters())[n].data.to(dev0), g, shrink) for n, g in inits.items()}
        log(f'scale init x {shrink} of the MSE-optimal scales (codes re-rounded)')
    rule_bits_ = {int(b) for b in os.environ.get('SN56_LR_SCALE_BITS', '3').split(',') if b.strip()}
    rule_ = os.environ.get('SN56_LR_RULE', 'scale' if spec.weight_bits in rule_bits_ else 'rms')
    if rule_ == 'scale' and (not os.environ.get('SN56_LR')):
        sc_ = sorted((x for x in (float(g.scale.float().median()) for g in inits.values()) if math.isfinite(x))) or [lr / float(os.environ.get('SN56_LR_PER_STEP', '0.004'))]
        per_ = float(os.environ.get('SN56_LR_PER_STEP', '0.004'))
        lr = min(0.001, max(2e-05, per_ * sc_[len(sc_) // 2]))
        log(f"learning rate {lr:.2e} = {per_} x the median quantisation step {sc_[len(sc_) // 2]:.5f} (W{spec.weight_bits} g{spec.group_size} {('sym' if spec.symmetric else 'asym')}; lr rule 'scale')")
    ar_load = os.environ.get('SN56_AR_LOAD', '')
    if ar_load:
        inits = load_ar_checkpoint(student, names, spec, ar_load, log)
    if fixed_knob('SN56_GPTQ_START', False) == '1' and (not spec.symmetric) and (spec.weight_bits <= int(os.environ.get('SN56_GPTQ_MAX_BITS', '2'))):
        from quantkit.ddp import block_samples
        from quantkit.e2e_run import gptq_inits
        dev = next(teacher.parameters()).device
        samples, _ = block_samples(ar_examples, seed)
        gs = [x.to(dev) for x in samples[:int(fixed_knob('SN56_GPTQ_SAMPLES', False, '128'))]]
        if fixed_knob('SN56_GPTQ_SEQ', False) == '1':
            sp = dict(student.named_parameters())
            keep = {n: sp[n].detach().to('cpu', copy=True) for n in names}
            g = gptq_inits(student, names, gs, spec, log, write=True)
            with torch.no_grad():
                for n in names:
                    sp[n].copy_(keep[n].to(sp[n].device))
            del keep, sp
            log('GPTQ start: sequential (quantised inputs)')
        else:
            g = gptq_inits(teacher, names, gs, spec, log)
        inits.update({n: v for n, v in g.items() if n in inits})
        gptq_started = True
    else:
        gptq_started = False
    import quantkit.qat as qat_mod
    chain = gptq_started
    block_share = float(fixed_knob('SN56_FIXED_BLOCK_SHARE', chain))
    blocked = False
    autorounded = False
    ar_seconds = None
    if ar_load:
        autorounded = blocked = True
    elif retry:
        sp_ = dict(student.named_parameters())
        with torch.no_grad():
            for n_, t_ in retry['rest'].items():
                sp_[n_].data.copy_(t_.to(sp_[n_].device))
        del sp_
        inits = dict(retry['ar'])
        autorounded = blocked = True
    elif os.environ.get('SN56_FIXED_AUTOROUND', '0') == '1':
        from quantkit import autoround as ar
        ar.SYM[0] = bool(spec.symmetric)
        for p in student.parameters():
            p.requires_grad_(False)
        sec = float(os.environ.get('SN56_AR_SHARE', '0.6')) * (task.seconds_left() - reserve_s)
        exports = {}
        ar_started = time.monotonic()
        precomp = _safe(log, 'precompile', lambda: _start_precompile(log, extra=seq_rows))
        _R2['precomp'] = precomp
        try:
            ar_ex = ar_examples
            ar_cal = float(os.environ.get('SN56_AR_CAL', '0') or 0)
            if 0 < ar_cal < 1 and task.calibration_path and task.calibration_path.exists():
                try:
                    cr_ = [(e['input_ids'], e['labels']) for e in _calib_rows(task.calibration_path, vocab, log)]
                    t_tr = sum((len(e[0]) for e in ar_examples))
                    t_c = max(1, sum((len(e[0]) for e in cr_)))
                    rep_ = max(1, round(ar_cal / (1 - ar_cal) * t_tr / t_c))
                    ar_ex = ar_examples + cr_ * rep_
                    log(f'AutoRound data (SN56_AR_CAL={ar_cal:g}): {len(cr_)} calibration rows ({t_c} tokens) x {rep_} + {len(ar_examples)} train rows ({t_tr} tokens): calibration {rep_ * t_c / (rep_ * t_c + t_tr):.0%} of the pool')
                except Exception as e:
                    ar_ex = ar_examples
            try:
                ar.autoround_blocks(student, dict(inits), ar_ex, sec, log=log, seed=seed + 2, exports=exports, **ar.knobs())
            except Exception as e:
                if exports:
                    raise
                ar.plain_env(log, fa3=False)
                sec = float(os.environ.get('SN56_AR_SHARE', '0.6')) * (task.seconds_left() - reserve_s)
                ar.autoround_blocks(student, dict(inits), ar_ex, sec, log=log, seed=seed + 2, exports=exports, **ar.knobs())
        except Exception as exc:
            if os.environ.get('SN56_R2_GUARD') == '1':
                log(f'AutoRound failed: {exc}')
                raise
        missing = [n for n in names if n not in exports]
        if missing and os.environ.get('SN56_R2_GUARD') == '1':
            raise RuntimeError(f'incomplete AutoRound ({len(missing)} missing tensors)')
        if missing:
            log(f'autoround left {len(missing)} tensors untrained; keeping their start')
        inits = {n: exports.get(n, inits.get(n)) for n in names}
        del exports
        autorounded = blocked = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ar_seconds = time.monotonic() - ar_started
        log(f'autoround done, {task.seconds_left():.0f} s left')
        try:
            host = lambda t: None if t is None else t.detach().to('cpu', copy=True)
            kept = {n: dataclasses.replace(g, q=host(g.q), scale=host(g.scale), zero=host(g.zero)) for n, g in inits.items()}
            _R2.update(rest={n: host(p) for n, p in student.named_parameters() if n not in inits}, tok=tok, ar_examples=ar_examples, examples=examples, ar=kept)
        except Exception:
            pass
    if block_share > 0:
        from quantkit.blockwise import quantise_blocks
        from quantkit.ddp import block_samples
        bs, btok = block_samples(examples, seed)
        n_layers = len(student.model.layers)
        per = block_share * (task.seconds_left() - reserve_s) / (n_layers + 1)
        log(f'block-wise: {len(bs)} samples, {btok} tokens, {per:.1f} s per block')
        for p in student.parameters():
            p.requires_grad_(False)
        exports: dict = {}
        quantise_blocks(student, inits, [x.to(dev0) for x in bs], per, batch=4, log=log, seed=seed + 1, exports=exports, lr=float(fixed_knob('SN56_BLOCK_LR', chain, '1e-4')))
        missing = [n for n in names if n not in exports]
        if missing:
            log(f'block-wise left {len(missing)} tensors untrained; keeping their start')
        inits = {n: exports.get(n, inits.get(n)) for n in names}
        del exports, bs
        blocked = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f'block-wise done, {task.seconds_left():.0f} s left')
    from quantkit.unified import ar_peak, recipe_bits
    bits = recipe_bits(task) if autorounded else 0
    if bits == 3 and not os.environ.get('SN56_LR'):
        lr = ar_peak(inits, log)
    frozen = fixed_knob('SN56_FIXED_FREEZE_CODES', chain) == '1'
    margin0 = qat_mod.LAT_MARGIN
    if frozen:
        from quantkit.blockwise import wrap_scales
        ql = wrap_scales(student, inits)
        med = float(torch.stack([q.scale.detach().float().median() for q in ql.values()]).median())
        lr = float(os.environ.get('SN56_FIXED_SCALE_LR_REL', '0.005')) * med
        log(f'frozen codes: scale lr {lr:.2e} (median group scale {med:.5f})')
    else:
        if os.environ.get('SN56_FIXED_LAT_MARGIN'):
            qat_mod.LAT_MARGIN = float(os.environ['SN56_FIXED_LAT_MARGIN'])
        try:
            ql = wrap(student, inits)
        finally:
            qat_mod.LAT_MARGIN = margin0
    inits.clear()
    quant_ids = {id(p) for q in ql.values() for p in (q.weight, q.scale)}
    if retry.get('qat_examples') is not None:
        examples = retry['qat_examples']
    elif qat_examples is not None:
        examples = qat_examples
    else:
        if calib_add:
            examples = examples + calib_add
        gen_rows = seq_rows or _safe(log, 'gen rows', lambda: _collect_gen_side(gen_p, log))
        if gen_rows and (not os.environ.get('SN56_EXTRA_DATA')):
            os.environ['SN56_EXTRA_DATA'] = gen_rows
        examples = _safe(log, 'extra rows', lambda: add_extra(examples, log), lambda: examples)
    _R2['qat_examples'] = examples
    gen_s = float(os.environ.get('SN56_GEN_FIXED_S', '0'))
    if gen_s > 0:
        from quantkit.gen import unseen
        try:
            cut = tuple((float(x) for x in os.environ.get('SN56_GEN_CUT', '0.3,0.6').split(',')))
            new = unseen(teacher, examples, gen_s, batch=int(os.environ.get('SN56_GEN_BATCH', '256')), cut=cut, seed=seed + 11, log=log)
            examples = examples + new * int(os.environ.get('SN56_GEN_REPEAT', '1'))
        except Exception as e:
            torch.cuda.empty_cache()
    log(f"qat: {len(examples)} examples, {len(ql)} layers, {task.seconds_left():.0f} s left{(', GPTQ start' if gptq_started else '')}, latent margin {float(os.environ.get('SN56_FIXED_LAT_MARGIN', margin0)):.2f}{(', codes frozen' if frozen else '')}")
    ref = None
    if task.calibration_path and task.calibration_path.exists() and (os.environ.get('SN56_SELECT', '1') == '1'):
        try:
            if calib_hold is None:
                rows = _calib_rows(task.calibration_path, vocab, log)
                pre = _precompiled_ref(precomp, task, rows, log)
                ref = Reference(teacher, rows, ref=pre)
            elif calib_hold:
                ref = Reference(teacher, calib_hold)
            if ref is not None and (not (math.isfinite(ref.ref) and ref.ref > 0)):
                raise ValueError(f'reference {ref.ref}')
        except Exception as e:
            ref = None
    gd_ = float(os.environ.get('SN56_GOLDDEB', '0') or 0)
    qat_mod._GOLD_DELTA = 0.0
    if gd_ > 0:
        tn_ = _GEN.get('teacher_nll')
        if ref is None or tn_ is None:
            log(f'gold debiasing: needs the calibration reference ({ref is not None}) and the teacher pass NLL ({tn_ is not None}); off')
        else:
            qat_mod._GOLD_DELTA = max(0.0, gd_ * (ref.ref - tn_))
            log(f"gold debiasing: teacher label NLL train {tn_:.4f} vs calibration {ref.ref:.4f} -> raise the original rows' teacher gold NLL by {qat_mod._GOLD_DELTA:.4f} nats (x{gd_:g}) at their label positions")
    best = [_R2['r']]
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1) if os.environ.get('SN56_ASYNC_PUBLISH', '1') == '1' else None
    pending = [None]
    deferred = [None]
    ar_snapshot = task.output_dir.parent / 'autoround-start' if ar_seconds is not None and os.environ.get('SN56_AR_SAVE') == '1' else None
    diagnostic_replay = bool(os.environ.get('SN56_QAT_LR_REPLAY')) and os.environ.get('SN56_QAT_LR_REPLAY_WALL', '0') != '1'
    diagnostic_step = int(os.environ.get('SN56_QAT_DIAG_SNAPSHOT_STEP', '0'))
    diagnostic_tag = f'step-{diagnostic_step}' if diagnostic_step else None

    strict = os.environ.get('SN56_R2_GUARD') == '1'
    ar_ratio = None
    completed = False

    def _write(tag, r, exported, over, *, select=True):
        t = time.time()
        if not (tag == 'final' and os.environ.get('SN56_FINAL_GPU_PACK', '1') == '1'):
            exported = {n: qat_mod.group_to_host(g) for n, g in exported.items()}
        over = {n: p.cpu() for n, p in over.items()}
        state = fx.build_state_dict(base, spec, lambda n, w: exported[n], over, weights=False)
        save_ar = tag == 'autoround' and ar_snapshot is not None
        diagnostic = tag == diagnostic_tag
        out = task.output_dir.parent / tag if diagnostic else task.output_dir if select else ar_snapshot
        stage = 'trained'
        if strict and tag == 'final' and select:
            from quantkit import r2_guard
            if not completed or not bits:
                raise ValueError('R2 training incomplete')
            r2_guard.check_final(cfg, r, ar_ratio, state)
            stage = r2_guard.FINAL
        files = fx.write_checkpoint(base, spec, state, out)
        manifest = write_manifest(out, task.task_id, 'fixed', files, stage=stage)
        if save_ar:
            ar_snapshot.mkdir(parents=True, exist_ok=True)
            if select:
                for name in [*files, 'quant_manifest.json']:
                    temp = ar_snapshot / (name + '.link')
                    temp.unlink(missing_ok=True)
                    os.link(out / name, temp)
                    os.replace(temp, ar_snapshot / name)
            marker = ar_snapshot / 'autoround.json'
            tmp = marker.with_suffix('.tmp')
            tmp.write_text(json.dumps({'seconds': ar_seconds, 'task_id': task.task_id, 'files': manifest['files']}))
            os.replace(tmp, marker)
            log(f'AutoRound start preserved at {ar_snapshot} ({ar_seconds:.1f} s)')
        if diagnostic:
            log(f'QAT diagnostic checkpoint saved at step {diagnostic_step} [write {time.time() - t:.1f} s]')
        if not select:
            return time.time() - t
        if r is not None:
            best[0] = r
            _R2['r'] = r
        _R2['published'] = _R2.get('published', 0) + 1
        log(f'fixed QAT candidate published ({tag})' + (f', calibration r {r:.4f}' if r is not None else '') + f' [write {time.time() - t:.1f} s]')
        return time.time() - t

    def write_twice(tag, r, exported, over):
        for k in (0, 1):
            try:
                return _write(tag, r, exported, over)
            except Exception as e:
                if k:
                    best[0] = _R2['r']
                    raise

    def wait_pending():
        if pending[0] is not None:
            try:
                pending[0][0].result()
            except Exception:
                pass

    def flush():
        if deferred[0] is not None:
            tag, r, exported, over, _ = deferred[0]
            deferred[0] = None
            write_twice(tag, r, exported, over)
        wait_pending()
    _R2['flush'] = flush

    def publish(tag, wait=False):
        nonlocal ar_ratio
        if deferred[0] is not None:
            dtag, dr, dex, dov, dfg = deferred[0]
            deferred[0] = None
            pending[0] = (pool.submit(write_twice, dtag, dr, dex, dov), dfg)
        wait_pending()
        overlap_sync()
        clean_weights(ql)
        t0 = time.time()
        r = None
        select = tag != diagnostic_tag
        if ref is not None and select:
            student.eval()
            try:
                r = ref.r(student)
            except Exception as e:
                torch.cuda.empty_cache()
            student.train()
            if r is not None and (not math.isfinite(r)):
                return
            if tag == 'autoround':
                ar_ratio = r
            replay_final = tag == 'final' and diagnostic_replay
            # Only prefer final if an EMA was actually swapped into the model.
            if tag == 'final' and bits and cfg.ema_selected:
                if r is None and _R2.get('published'):
                    log('EMA final calibration unavailable, keeping the published checkpoint')
                    return
                if r is not None:
                    log(f'EMA final calibration r {r:.5f}, prior best {best[0]:.5f}')
                    replay_final = True
            if r is not None and r >= best[0] and (not replay_final):
                log(f'fixed QAT candidate ({tag}) calibration r {r:.4f}, not better than the published {best[0]:.4f}; keeping that')
                if tag != 'autoround' or ar_snapshot is None:
                    return
                select = False
        if r is None and (not all((bool(torch.isfinite(q.scale).all()) for q in ql.values()))):
            return
        dev_snap = pool is not None and (not wait) and (os.environ.get('SN56_EXPORT_ASYNC', '1') == '1') or (tag == 'final' and os.environ.get('SN56_FINAL_GPU_PACK', '1') == '1' and torch.cuda.is_available())
        exported = {n: q.export(host=False) if dev_snap and isinstance(q, qat_mod.QLinear) else q.export() for n, q in ql.items()}
        for g in exported.values():
            g.bits = spec.weight_bits
        over = {n: p.detach().clone() if dev_snap else p.detach().cpu() for n, p in student.named_parameters() if id(p) not in quant_ids and n not in exported}
        fg = time.time() - t0
        if not select:
            _write(tag, r, exported, over, select=False)
        elif pool is None or wait:
            write_twice(tag, r, exported, over)
        elif tag in ('autoround', 'block-wise', 'GPTQ start') and os.environ.get('SN56_DEFER_FIRST_WRITE', '1') == '1':
            best[0] = r if r is not None else best[0]
            deferred[0] = (tag, r, exported, over, fg)
        else:
            pending[0] = (pool.submit(write_twice, tag, r, exported, over), fg)

    def mid_publish(tag):
        try:
            publish(tag)
        except Exception as e:
            student.train()
    if gptq_started and ref is not None and (not blocked):
        mid_publish('GPTQ start')
    if blocked and (ref is not None or ar_snapshot is not None) and (not diagnostic_replay):
        mid_publish('block-wise' if block_share > 0 or not autorounded else 'autoround')
    budget = task.seconds_left() - reserve_s
    if budget < 60:
        return False
    first, fitted, steps, ckey, need_final = ([False], [False], [0], [None], [None])
    # R2 needs wall time for EMA export, calibration, upload preparation
    # and process shutdown even if the 40% candidate was never published.
    if bits:
        need_final[0] = 35.0
    probe_env = os.environ.get('SN56_CALIB_EVERY', '0')
    probe_epoch = probe_env == 'epoch'
    probe_every = 0 if probe_epoch else int(probe_env)
    probe_ep, ep_base = ([0], [0])
    epoch_select = os.environ.get('SN56_EPOCH_SELECT', '1') == '1'
    epoch_dump_mode = os.environ.get('SN56_EPOCH_DUMP', '0')
    epoch_dump = epoch_dump_mode in ('1', 'best')
    dump_best = epoch_dump_mode == 'best'
    best_dump = [float('inf')]

    def mid_safe(frac):
        try:
            return mid(frac)
        except Exception as e:
            student.train()
            return False

    def mid(frac):
        steps[0] += 1
        if diagnostic_step and steps[0] == diagnostic_step:
            publish(diagnostic_tag, wait=True)
        if need_final[0] is not None and task.seconds_left() < need_final[0]:
            log(f'qat stopped by the deadline guard: {task.seconds_left():.0f} s left, the final candidate needs ~{need_final[0]:.0f} s')
            need_final[0] = None
            return True
        if deferred[0] is not None and steps[0] >= 5:
            tag, r, exported, over, fg = deferred[0]
            deferred[0] = None
            pending[0] = (pool.submit(write_twice, tag, r, exported, over), fg)
        ep = getattr(cfg, 'epochs_drawn', 0)
        new_ep = ep != probe_ep[0]
        probe_ep[0] = ep
        if epoch_dump and new_ep and (ep >= 2) and (frac < 0.97):
            t_d = time.time()
            overlap_sync()
            clean_weights(ql)
            r_d = None
            if ref is not None:
                student.eval()
                try:
                    r_d = ref.r(student)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                student.train()
            if dump_best and (r_d is None or r_d >= best_dump[0]):
                log(f'epoch dump: epoch {ep - 1} end calibration r {(r_d if r_d is None else round(r_d, 4))}, not better than step-best {best_dump[0]:.4f}; kept')
                new_ep = False
        if epoch_dump and new_ep and (ep >= 2) and (frac < 0.97):
            if dump_best:
                best_dump[0] = r_d
            async_d = pool is not None
            ex_d = {n: q.export(host=False) if async_d and isinstance(q, qat_mod.QLinear) else q.export() for n, q in ql.items()}
            for g in ex_d.values():
                g.bits = spec.weight_bits
            ov_d = {n: p.detach().clone() if async_d else p.detach().cpu() for n, p in student.named_parameters() if id(p) not in quant_ids and n not in ex_d}
            d_dir = task.output_dir.parent / ('step-best' if dump_best else f'step-{ep - 1}')
            fg_d = time.time() - t_d
            tag_d = f'epoch {ep - 1} end (QAT step {steps[0]}, {frac:.1%}) -> {d_dir.name}' + (f', calibration r {r_d:.4f}' if r_d is not None else '')

            def _dump(ex_d=ex_d, ov_d=ov_d, d_dir=d_dir, tag_d=tag_d, fg_d=fg_d):
                t_w = time.time()
                ex_h = {n: qat_mod.group_to_host(g) for n, g in ex_d.items()}
                ov_h = {n: p.cpu() for n, p in ov_d.items()}
                w_dir = d_dir.with_name(d_dir.name + '.tmp') if dump_best else d_dir
                if dump_best and w_dir.exists():
                    shutil.rmtree(w_dir)
                w_dir.mkdir(parents=True, exist_ok=True)
                st_d = fx.build_state_dict(base, spec, lambda n, w: ex_h[n], ov_h, weights=False)
                write_manifest(w_dir, task.task_id, 'fixed', fx.write_checkpoint(base, spec, st_d, w_dir))
                if dump_best:
                    (w_dir / 'EPOCH.txt').write_text(tag_d + '\n')
                    if d_dir.exists():
                        shutil.rmtree(d_dir)
                    w_dir.rename(d_dir)
                log(f'epoch dump: {tag_d} [training stopped {fg_d:.1f} s, write {time.time() - t_w:.1f} s on the writer thread]')
                return time.time() - t_w
            if async_d:
                wait_pending()
                pending[0] = (pool.submit(_dump), fg_d)
            else:
                _dump()
            new_ep = False
        if epoch_select and new_ep and (ep >= 2) and (ref is not None) and (frac < 0.95):
            mid_publish(f'epoch {ep_base[0] + ep - 1}')
            new_ep = False
        at_epoch = probe_epoch and new_ep
        if ref is not None and (at_epoch or (probe_every > 0 and steps[0] % probe_every == 0)):
            overlap_sync()
            student.eval()
            t = time.time()
            try:
                where = f'epoch {ep} start (QAT step {steps[0]})' if at_epoch else f'QAT step {steps[0]} (epoch {ep})'
                log(f'calibration probe at {where}: r {ref.r(student):.4f} ({time.time() - t:.1f} s)')
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
            student.train()
        k = qat_mod.cache_key()
        if k != ckey[0]:
            ckey[0] = k
            qat_mod.cache_stats(log, f'after QAT step {steps[0]}')
        if frac > 0.4 and (not first[0]) and (not diagnostic_replay):
            first[0] = True
            mid_publish('40%')
        elif first[0] and (not fitted[0]) and (pending[0] is not None) and pending[0][0].done():
            fitted[0] = True
            try:
                raw = pending[0][1] + pending[0][0].result()
                need = 1.5 * raw + 10.0
                if bits:
                    # A previous async write can underestimate finalization.
                    # Also allow 10 s for setup outside the QAT clock.
                    need = max(need, need_final[0] + 10.0)
            except Exception:
                return
            gain = reserve_s - need
            if gain > 5 and os.environ.get('SN56_FIT_RESERVE', '1') == '1':
                cfg.seconds += gain
                need_final[0] = max(need_final[0] or 0.0, raw + 5.0)
                log(f'reserve fitted: the final candidate needs ~{need:.0f} s, not {reserve_s:.0f}; QAT runs {gain:.0f} s longer')
    cfg = _fixed_cfg(budget, seed, lr, frozen, chain)
    cfg.distill_bits = bits
    if bits:
        objective = 'CONF (teacher top-1 < 0.5) + Forward KL' if bits == 2 else 'SKL'
        log(f'W{bits} QAT: {objective} + NT 0.5, peak LR {cfg.lr:.10g}, '
            f'LatentGain={bits == 3 and not os.environ.get("SN56_LR")}')
    ema_halves = [float(x) for x in os.environ.get('SN56_EMA_HALF', '').split(',') if x.strip() and float(x) > 0]
    ema_dump = os.environ.get('SN56_EMA_DUMP', '0') == '1' and bool(ema_halves)
    if ema_dump:
        ema_s = len(ema_halves) * float(os.environ.get('SN56_EMA_DUMP_S', '20'))
        cfg.seconds -= ema_s
        log(f'EMA dump: half-lives {ema_halves} written after the final candidate; QAT {ema_s:.0f} s shorter for them')
    nll_old = os.environ.get('SN56_CE_TEACHER_NLL')
    os.environ['SN56_CE_TEACHER_NLL'] = fixed_knob('SN56_CE_TEACHER_NLL', chain)
    log(f"fixed defaults: chain {('on' if chain else 'off')}, block share {block_share}, codes {('frozen' if frozen else 'latent')}, lr_rest {cfg.lr_rest:.0e}, bias {('trained' if cfg.train_bias else 'fixed')}, CE teacher NLL {os.environ['SN56_CE_TEACHER_NLL']}")
    _safe(log, 'precompile stop', lambda: _stop_precompile(precomp, log))
    _safe(log, 'cache statistics', lambda: qat_mod.cache_stats(log, 'before QAT'))
    if precomp is not None and os.environ.get('SN56_DYNAMO_RESET', '1') == '1':
        torch._dynamo.reset()
        log('qat: dynamo state reset (QAT graphs as the precompile process traced them)')
    cache = _safe(log, 'teacher states', lambda: teacher_prefill(examples, cfg, teacher, log, early=early))
    t_model, t_head, clock = (teacher, None, None)
    mode, offload = _safe(log, 'memory plan', lambda: _lean_plan(student, teacher, ql, examples, cfg, cache, log), (0 if os.environ.get('SN56_QAT_LEAN', '0') in ('', '0') else 2, False))
    if offload:
        t_head = teacher.lm_head.weight.detach().clone()
        teacher.to('cpu')
        t_model = None
        gc.collect()
        torch.cuda.empty_cache()
        log(f"qat lean: teacher model on the host (every example's states cached; its head stays: {t_head.numel() * t_head.element_size() / 2 ** 30:.2f} GB); GPU {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB allocated")
    if mode == 2:
        clock = _to_inplace(student, ql, spec, cfg, seed, log)
        quant_ids.clear()
        quant_ids.update((id(p) for q in ql.values() for p in (q.weight, q.scale)))
    make_packing = lambda: nullcontext(0)
    pack_micros = int(os.environ.get('SN56_QAT_PACK_STEPS', '0') or 0)
    if pack_micros:
        from quantkit import qat as qat_mod
        from quantkit.packed_sdpa import prepare
        uniform_residual_dropout = os.environ.get('SN56_QAT_PACK_RESIDUAL_DROP', '0') == '1' and student.config.model_type == 'gemma2' and (pack_micros == 1) and (qat_mod._DROP_FROM == 1) and (not (qat_mod._DROP_MC or qat_mod._DROP_TOK))
        if pack_micros in (1, 2) and (mode == 2) and (spec.weight_bits in (2, 3)) and (cfg.lr_rest == 0.0) and (cfg.accum == 2) and (cfg.prompt_kl > 0) and all((len(ids) > 1 for ids, _ in examples)) and (not qat_mod._DROP or uniform_residual_dropout) and (not (qat_mod._NEFT or qat_mod._TSAMP or qat_mod._PCOR or qat_mod._HL_AT or qat_mod._HARD_W)):
            make_packing = lambda: prepare(student, examples, log, microbatches=pack_micros)
        else:
            pack_micros = 0
    mc_changed = ()
    if mc_replace_enabled() and os.environ.get('SN56_MC_CACHE_LOG') == '1':
        mc_changed = tuple((i for i, (before, after) in enumerate(zip(ar_examples, examples)) if before != after))
        if cache is None:
            cache = TeacherCache(cfg.cache_teacher_gb)
            log('MC teacher cache: filling from the QAT teacher on first use')
    if cache is None:
        cache = TeacherCache(cfg.cache_teacher_gb)
    stuck, hooks0 = (0, _hook_ids(student))
    try:
        while True:
            s0 = steps[0]
            try:
                with make_packing() as packed:
                    if pack_micros and (not packed):
                        pass
                    if os.environ.get('SN56_LRSEARCH', '0') == '1' and ref is not None:
                        t_s = time.time()
                        m_use = _lr_search(student, t_model, ql, examples, cfg, cache, clock, t_head, ref, task, log, packed=packed)
                        if os.environ.get('SN56_LRSEARCH_ONLY', '1') == '1':
                            log('lr search only (SN56_LRSEARCH_ONLY=1): QAT skipped; the published candidate stays')
                            if pool is not None:
                                wait_pending()
                                pool.shutdown(wait=True)
                            return True
                        if m_use is not None:
                            cfg.lr *= m_use
                            cfg.seconds -= time.time() - t_s
                            log(f'lr search: QAT at lr {cfg.lr:.3g} (x{m_use:g}), {cfg.seconds:.0f} s left for it')
                    train(student, t_model, ql, examples, cfg, log=log, after_step=mid_safe, cache=cache, clock=clock, teacher_head=t_head, packed=packed)
                    completed = True
                break
            except Exception as e:
                if not qat_mod.GUARD[0] or isinstance(e, qat_mod.BrokenWeights):
                    raise
                diverged = isinstance(e, qat_mod.Diverged)
            ep_base[0] += getattr(cfg, 'epochs_drawn', 0)
            stuck = 1 if steps[0] - s0 >= 20 else stuck + 1
            if steps[0] - s0 < 200:
                make_packing, pack_micros = (lambda: nullcontext(0), 0)
            if not _qat_resume(student, ql, cfg, clock, hooks0, task.seconds_left() - (need_final[0] or reserve_s), stuck, diverged, log):
                break
        if mc_changed:
            cache._settle(block=True)
            mc_cached = sum((i in cache.d for i in mc_changed))
            log(f'MC teacher cache: {mc_cached}/{len(mc_changed)} changed rows stored; {len(cache.d)}/{len(examples)} total rows stored')
    finally:
        if nll_old is None:
            os.environ.pop('SN56_CE_TEACHER_NLL', None)
        else:
            os.environ['SN56_CE_TEACHER_NLL'] = nll_old
    if deferred[0] is not None:
        tag, r, exported, over, fg = deferred[0]
        deferred[0] = None
        pending[0] = (pool.submit(write_twice, tag, r, exported, over), fg)
    try:
        publish('final', wait=True)
    except Exception as e:
        gc.collect()
        torch.cuda.empty_cache()
        if strict:
            publish('final', wait=True)
        else:
            _safe(log, 'final candidate', lambda: publish('final', wait=True))
    if pool is not None:
        pool.shutdown(wait=True)
    if ema_dump:
        _ema_dumps(cfg, student, ql, quant_ids, ref, spec, base, task, log)
    return bool(_R2.get('published')) or not qat_mod.GUARD[0]

def _ema_dumps(cfg, student, ql, quant_ids, ref, spec, base, task, log):
    import quantkit.qat as qat_mod
    ema = cfg.ema
    if ema is None or ema.avg is None:
        log('EMA dump: no EMA was kept (SN56_EMA_FROM past the end?)')
        return
    for i, h in enumerate(ema.halves):
        t_d = time.time()
        try:
            ema.swap(i)
            try:
                r_d = None
                if ref is not None:
                    student.eval()
                    try:
                        r_d = ref.r(student)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                ex_d = {n: q.export() for n, q in ql.items()}
                for g in ex_d.values():
                    g.bits = spec.weight_bits
                ov_d = {n: p.detach().cpu() for n, p in student.named_parameters() if id(p) not in quant_ids and n not in ex_d}
            finally:
                ema.swap(i)
            ex_h = {n: qat_mod.group_to_host(g) for n, g in ex_d.items()}
            d_dir = task.output_dir.parent / f'step-{int(h)}'
            d_dir.mkdir(parents=True, exist_ok=True)
            st_d = fx.build_state_dict(base, spec, lambda n, w: ex_h[n], ov_d, weights=False)
            write_manifest(d_dir, task.task_id, 'fixed', fx.write_checkpoint(base, spec, st_d, d_dir))
            log(f'EMA dump: half-life {h:g} ({ema.n} updates from {ema.start:.0%}) -> {d_dir.name}' + (f', calibration r {r_d:.4f}' if r_d is not None else '') + f' [{time.time() - t_d:.1f} s]')
        except Exception as e:
            log(f'EMA dump: half-life {h:g} failed ({type(e).__name__}: {str(e)[:200]})')

def _lr_search(student, t_model, ql, examples, cfg, cache, clock, t_head, ref, task, log, packed=False):
    import copy
    import math
    import re
    if clock is None:
        log('lr search: needs the in-place layers (SN56_QAT_LEAN mode 2); skipped')
        return None
    mults = [float(x) for x in os.environ.get('SN56_LRSEARCH_MULTS', '0.5,0.75,1,1.5,2').split(',')]
    scheds = [x for x in os.environ.get('SN56_LRSEARCH_SCHED', 'const,cosine').split(',') if x]
    n = int(os.environ.get('SN56_LRSEARCH_STEPS', '300'))
    margin = float(os.environ.get('SN56_LRSEARCH_MARGIN_S', '45'))
    t_all = time.time()
    overlap_sync()
    with torch.no_grad():
        snap = {k: (q.X.detach().to('cpu', copy=True), q.scale.detach().to('cpu', copy=True)) for k, q in ql.items()}
    gen_state = clock.gen.get_state() if clock.gen is not None else None
    student.eval()
    r0 = ref.r(student)
    student.train()
    log(f'lr search: {len(scheds)} schedule(s) {scheds} x lr multipliers {mults} (rule lr {cfg.lr:.3g}), {n} steps each; start calibration r {r0:.4f}; snapshot {time.time() - t_all:.1f} s')

    def restore():
        overlap_sync()
        with torch.no_grad():
            for k, q in ql.items():
                X, s = snap[k]
                q.X.copy_(X)
                q.scale.copy_(s)
                q.reset_moments()
                q.requant()
        if gen_state is not None:
            clock.gen.set_state(gen_state)
        clock.t, clock.norms, clock.deferred, clock.pending, clock.scale_g = (1, [], [], None, 1.0)

    def tail(vals):
        if not vals:
            return float('nan')
        t_ = sorted(vals[max(1, int(len(vals) * 0.8)):]) or sorted(vals)
        k = max(1, int(0.1 * len(t_)))
        kept = t_[k:-k] if len(t_) > 2 * k else t_
        return sum(kept) / len(kept)
    res, last = ({}, 0.0)
    pat = re.compile('qat step (\\d+) .*?ce ([0-9.na]+) kl ([0-9.na]+)')
    for sch in scheds:
        for m in mults:
            if task.seconds_left() < margin + 1.3 * last:
                log(f'lr search: stopped before {sch} x{m:g}: {task.seconds_left():.0f} s left')
                break
            c = copy.copy(cfg)
            c.lr, c.schedule, c.max_steps, c.seconds = (cfg.lr * m, sch, n, float('inf'))
            c.history, c.log_every, c.paused_s, c.eval_at = ([], 10, 0.0, ())
            seen = []

            def tlog(line, _seen=seen):
                mm = pat.match(line)
                if mm:
                    _seen.append((float(mm.group(2)), float(mm.group(3))))
                elif not line.startswith(('qat optimiser', 'compile cache', 'qat done')):
                    log('  [trial] ' + line)
            t = time.time()
            student.train()
            try:
                train(student, t_model, ql, examples, c, log=tlog, cache=cache, clock=clock, teacher_head=t_head, packed=packed)
                overlap_sync()
                student.eval()
                r = ref.r(student)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                r = float('nan')
            student.train()
            kl = tail([b for _, b in seen])
            loss = tail([b + c.ce_weight * a for a, b in seen])
            last = time.time() - t
            res[sch, m] = (r, loss, kl)
            log(f'lr search {sch} x{m:g} (lr {c.lr:.3g}): calibration r {r:.4f}, train tail loss {loss:.4f} (kl {kl:.4f}), {len(seen) * 10} steps, {last:.0f} s')
            restore()

    def picks(pool):
        pool = {math.log10(k): v for k, v in pool.items() if v == v and math.isfinite(v)}
        if not pool:
            return (None, None, None)
        xs = sorted(pool)
        ys = [pool[x] for x in xs]
        i = min(range(len(xs)), key=lambda j: ys[j])
        best = ys[i]
        edge = max((x for x in xs if pool[x] <= best * 1.025))
        vert = None
        if len(xs) >= 3:
            j = min(max(i, 1), len(xs) - 2)
            x3, y3 = (xs[j - 1:j + 2], ys[j - 1:j + 2])
            import numpy as np
            a, b, _ = np.polyfit(x3, y3, 2)
            if a > 0:
                vert = min(max(-b / (2 * a), xs[0] - 0.15), xs[-1] + 0.15)
        f = lambda x: None if x is None else round(10 ** x, 3)
        return (f(xs[i]), f(vert), f(edge))
    out = {}
    for sch in scheds:
        for si, nm in ((0, 'cal'), (1, 'train')):
            pool = {m: v[si] for (s_, m), v in res.items() if s_ == sch}
            a, v, e = picks(pool)
            out[sch, nm] = {'argmin': a, 'vertex': v, 'edge': e}
            log(f'lr search pick {sch}/{nm}: argmin x{a}, vertex x{v}, edge x{e}  | ' + ', '.join((f'x{m:g} {pool[m]:.4f}' for m in sorted(pool))))
    log(f'lr search done in {time.time() - t_all:.0f} s')
    use = os.environ.get('SN56_LRSEARCH_USE', '')
    if use:
        try:
            sch, nm, how = use.split('/')
            m_use = out[sch, nm][how]
            if m_use is not None:
                return float(m_use)
        except (KeyError, ValueError):
            log(f'lr search: SN56_LRSEARCH_USE={use!r} not found; rule lr kept')
    return None

def _lean_plan(student, teacher, ql, examples, cfg, cache, log) -> tuple[int, bool]:
    want = os.environ.get('SN56_QAT_LEAN', '0')
    if want in ('', '0'):
        return (0, False)
    import quantkit.qat as qat_mod
    dev = next(student.parameters()).device
    full = cache is not None and (not (qat_mod._MON_FILE or qat_mod._HO_ROWS > 0 or qat_mod._TSAMP > 0)) and all((i in cache.d for i, e in enumerate(examples) if len(e[0]) <= cfg.batch_tokens))
    if dev.type != 'cuda':
        mode = {'1': 1 if full else 0, '2': 2}.get(want, 0)
        log(f'qat lean ({want}, CPU): mode {mode}, every example cached: {full}')
        return (mode, mode >= 1 and full)
    t_bytes = sum((p.numel() * p.element_size() for p in teacher.parameters())) + sum((b.numel() * b.element_size() for b in teacher.buffers()))
    h = teacher.lm_head.weight
    off = t_bytes - h.numel() * h.element_size() if full else 0
    n_q = sum((q.weight.numel() for q in ql.values()))
    act = 48.0 * cfg.batch_tokens * len(student.model.layers) * student.config.hidden_size
    free, _ = torch.cuda.mem_get_info(dev)
    room = free + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
    margin = float(os.environ.get('SN56_QAT_LEAN_MARGIN_GB', '10')) * 2 ** 30
    need = {0: 12.0 * n_q + act, 1: 12.0 * n_q + act - off, 2: 8.0 * n_q + act - off}
    if want == '1':
        mode = 1 if full else 0
    elif want == '2':
        mode = 2
    else:
        mode = 2
    gb = lambda x: f'{x / 2 ** 30:.1f}'
    log(f"qat lean ({want}): mode {mode}; GPU room {gb(room)} GB, margin {gb(margin)}; needs: as before {gb(need[0])}, teacher on the host {(gb(need[1]) if full else '-')} (teacher {gb(t_bytes)} GB, every example cached: {full}), v32 in-place {gb(need[2])} ({n_q / 1000000000.0:.2f} B quantised weights, activations ~{gb(act)} GB)" + ('; even mode 2 is over the margin' if mode == 2 and need[2] + margin > room else ''))
    return (mode, mode >= 1 and full)

def _to_inplace(student, ql: dict, spec, cfg, seed: int, log):
    import math
    from types import SimpleNamespace
    from quantkit.inplace import Clock, InplaceLinear
    from quantkit.quant import GroupQuant
    dev = next(student.parameters()).device
    ub = int(os.environ.get('SN56_LEAN_UNIT_BITS', '0')) or int(math.floor(math.log2(32767 / (1.3 * ((1 << spec.weight_bits - 1) + 1)))))
    clock = Clock(betas=cfg.betas, accum=cfg.accum, seed=seed, dev=dev)
    clock.gen = torch.Generator(device=dev).manual_seed(seed + 7919)
    clock.defer = True
    mods = dict(student.named_modules())
    t0, a0 = (time.time(), torch.cuda.memory_allocated(dev) if dev.type == 'cuda' else 0)
    for name in list(ql):
        q = ql[name]
        path = name[:-len('.weight')]
        parent, leaf = path.rsplit('.', 1)

        def convert():
            with torch.no_grad():
                gq = GroupQuant(torch.empty(0), q.scale.detach(), q.zero, q.bits, q.group)
                return InplaceLinear(SimpleNamespace(weight=q.weight.detach(), bias=q.bias), gq, q.lo, q.hi, clock, unit_bits=ub, latent=True, v32=True)
        new = _twice(log, f'in-place layer {name}', convert)
        convert = None
        new.lid = __import__('zlib').crc32(name.encode()) & 1048575
        setattr(mods[parent], leaf, new)
        ql[name] = new
        del q
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    log(f"qat lean: {len(ql)} layers in place (v32, latent unit 2^-{ub} step, update after backward with the step's clip) in {time.time() - t0:.1f} s; GPU {torch.cuda.memory_allocated(dev) / 2 ** 30:.1f} GB allocated ({(torch.cuda.memory_allocated(dev) - a0) / 2 ** 30:+.1f})")
    alpha = float(os.environ.get('SN56_LR_PER_LAYER', '0') or 0)
    if alpha:
        per_layer_lr(ql, alpha, dev, log)
    ga = float(os.environ.get('SN56_LR_PER_GROUP', '0') or 0)
    if ga:
        per_group_lr(ql, ga, log)
    rho = float(os.environ.get('SN56_SAM', '0') or 0)
    if rho > 0:
        n_s = 0
        for q in ql.values():
            if hasattr(q, 's0') and q.lattice is None:
                q.sam = rho
                q.sam_l2 = os.environ.get('SN56_SAM_L2', '0') == '1'
                n_s += 1
        if os.environ.get('SN56_SAM_L2', '0') == '1':
            log(f"L2-SAM (SN56_SAM={rho:g}, SN56_SAM_L2=1): forward weights = the levels + {rho:g} step x the layer's gradient / its rms (clamped to +-3) on {n_s} layers (no extra pass; candidates and exports use the clean levels)")
        else:
            log(f'momentum-SAM (SN56_SAM): forward weights = the levels + {rho:g} step x the Adam direction m/sqrt(v) on {n_s} layers (no extra pass; candidates and exports use the clean levels)')
    return clock

def clean_weights(ql: dict) -> None:
    for q in ql.values():
        if getattr(q, 'sam', 0):
            q.requant()

def per_group_lr(ql: dict, alpha: float, log):
    cl = float(os.environ.get('SN56_LR_PER_GROUP_CLAMP', '4') or 4)
    qs = {n: q for n, q in ql.items() if hasattr(q, 's0')}
    if not qs:
        log('per-group lr: no in-place layers; off')
        return
    cm = {n: float(q.col.float().median()) for n, q in qs.items()}
    allv = torch.cat([(q.s0.float() * cm[n]).flatten()[::max(1, q.s0.numel() // 200000)] for n, q in qs.items()])
    ref = float(allv.median())
    lo_n = hi_n = tot = 0
    for n, q in qs.items():
        f = (q.s0.float() * cm[n] / ref).pow(alpha).clamp(1.0 / cl, cl).contiguous()
        q.glr = f
        lo_n += int((f <= 1.0 / cl).sum())
        hi_n += int((f >= cl).sum())
        tot += f.numel()
    fq = torch.cat([q.glr.flatten()[::max(1, q.glr.numel() // 200000)] for q in qs.values()]).float()
    fq = fq[::max(1, fq.numel() // 1000000)]
    p = torch.quantile(fq, torch.tensor([0.1, 0.5, 0.9], device=fq.device))
    log(f'per-group lr: exponent {alpha:g}, median start step {ref:.4g}; factor p10 {p[0]:.3f} median {p[1]:.3f} p90 {p[2]:.3f}; {lo_n + hi_n} of {tot} groups at the clamp')

def per_layer_lr(ql: dict, alpha: float, dev, log):
    import statistics
    cl = float(os.environ.get('SN56_LR_PER_LAYER_CLAMP', '4') or 4)
    step = {n: float(q.s0.float().median()) * float(q.col.float().median()) for n, q in ql.items() if hasattr(q, 's0')}
    if not step:
        log('per-layer lr: no in-place layers; off')
        return
    ref = statistics.median(step.values())
    mult = {n: min(max((s / ref) ** alpha, 1.0 / cl), cl) for n, s in step.items()}
    for n, m in mult.items():
        ql[n].lr_mult = torch.tensor(m, dtype=torch.float32, device=dev)
    kinds = {}
    for n, m in mult.items():
        kinds.setdefault(n.removesuffix('.weight').rsplit('.', 1)[-1], []).append(m)
    ms = sorted(mult.values())
    log(f'per-layer lr: exponent {alpha:g}, median step {ref:.4g}; multiplier min {ms[0]:.3f} median {statistics.median(ms):.3f} max {ms[-1]:.3f}, {sum((m in (cl, 1.0 / cl) for m in ms))} of {len(ms)} at the clamp; by type (median): ' + ', '.join((f'{k} {statistics.median(v):.2f}' for k, v in sorted(kinds.items()))))

def score_rows(model, rows, batch=None, max_tokens=None, chunk=2048):
    import torch.nn.functional as F
    batch = batch or int(os.environ.get('SN56_EVAL_BATCH', '16'))
    max_tokens = max_tokens or int(os.environ.get('SN56_EVAL_TOKENS', '16384'))
    out, pend = ([], [])
    nosync = os.environ.get('SN56_EVAL_NOSYNC', '1') == '1' and torch.cuda.is_available() and next(model.parameters()).is_cuda
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]['input_ids']))
    k = 0
    while k < len(order):
        idx = [order[k]]
        while k + len(idx) < len(order) and len(idx) < batch and ((len(idx) + 1) * len(rows[order[k + len(idx)]]['input_ids']) <= max_tokens):
            idx.append(order[k + len(idx)])
        k += len(idx)
        n = max((len(rows[i]['input_ids']) for i in idx))
        ids = torch.zeros(len(idx), n, dtype=torch.long)
        lab = torch.full((len(idx), n), -100, dtype=torch.long)
        att = torch.zeros(len(idx), n, dtype=torch.long)
        for r, i in enumerate(idx):
            m = len(rows[i]['input_ids'])
            ids[r, :m] = torch.tensor(rows[i]['input_ids'])
            lab[r, :m] = torch.tensor(rows[i]['labels'])
            att[r, :m] = 1
        dv = next(model.parameters()).device
        if nosync:
            pos_c = lab[:, 1:] != -100
            flat_c = pos_c.reshape(-1).nonzero().squeeze(1)
            row_c = flat_c // max(n - 1, 1)
            cnt_c = pos_c.sum(1).clamp_min(1)
            ids_d, att_d = (ids.pin_memory().to(dv, non_blocking=True), att.pin_memory().to(dv, non_blocking=True))
            flat, row, cnt = (x.pin_memory().to(dv, non_blocking=True) for x in (flat_c, row_c, cnt_c))
            with torch.no_grad():
                hs = model.model(input_ids=ids_d, attention_mask=att_d, use_cache=False).last_hidden_state[:, :-1]
                h = hs.reshape(-1, hs.shape[-1]).index_select(0, flat)
                tgt = ids_d[:, 1:].reshape(-1).index_select(0, flat)
                nh = int(flat_c.numel())
                lp = torch.cat([F.log_softmax(head_logits(model, h[a:a + chunk]), -1).gather(1, tgt[a:a + chunk].unsqueeze(1)).squeeze(1) for a in range(0, nh, chunk)]) if nh else h.new_zeros(0).float()
            s = torch.zeros(len(idx), device=dv).index_add_(0, row, -lp) / cnt
            pend.append((idx, s))
            continue
        ids, lab, att = (ids.to(dv), lab.to(dv), att.to(dv))
        pos = lab[:, 1:] != -100
        with torch.no_grad():
            h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1][pos]
            tgt = ids[:, 1:][pos]
            lp = torch.cat([F.log_softmax(head_logits(model, h[a:a + chunk]), -1).gather(1, tgt[a:a + chunk].unsqueeze(1)).squeeze(1) for a in range(0, h.shape[0], chunk)]) if h.shape[0] else h.new_zeros(0).float()
        row = torch.arange(len(idx), device=ids.device).unsqueeze(1).expand_as(pos)[pos]
        s = torch.zeros(len(idx), device=ids.device).index_add_(0, row, -lp) / pos.sum(1).clamp_min(1)
        out += [(i, float(s[r])) for r, i in enumerate(idx)]
    for idx, s in pend:
        out += list(zip(idx, s.tolist()))
    return out

class Reference:

    def __init__(self, teacher, rows, ref: float | None=None):
        from quantkit.heads import check
        self.rows = rows
        if ref is not None:
            self.ref = ref
            return
        dev = next(teacher.parameters()).device
        check(teacher, torch.tensor([rows[0]['input_ids'][:256]], device=dev))
        self.ref = self.mean(teacher)

    def mean(self, model) -> float:
        from quantkit import timeline
        prev = timeline.set_phase('calibration eval')
        try:
            v = [x for _, x in score_rows(model, self.rows)]
        finally:
            timeline.set_phase(prev)
        return sum(v) / len(v)

    def r(self, model) -> float:
        return self.mean(model) / self.ref

@torch.no_grad()
def shrink_init(w, gq, f: float):
    from quantkit.quant import GroupQuant, bf16_round
    o, i = w.shape
    g = gq.group_size
    s = bf16_round(gq.scale.to(w.device).float() * f).clamp_min(1e-08)
    z = gq.zero.to(w.device).float()
    lo, hi = (-(1 << gq.bits - 1), (1 << gq.bits - 1) - 1)
    q = (w.float().view(o, -1, g) / s.unsqueeze(-1) + z.unsqueeze(-1)).round().clamp(lo, hi).view(o, i)
    return GroupQuant(q.to(torch.int8), s.to(torch.bfloat16), gq.zero, gq.bits, g)

@torch.no_grad()
def load_ar_checkpoint(student, names, spec, path, log=print) -> dict:
    import glob
    from safetensors.torch import load_file
    from quantkit.packing import unpack_int32
    from quantkit.quant import GroupQuant
    sd = {}
    for f in sorted(glob.glob(f'{path}/**/*.safetensors', recursive=True)):
        sd.update(load_file(f))
    sp = dict(student.named_parameters())
    inits = {}
    for n in names:
        pre = n[:-len('.weight')]
        o, i = sp[n].shape
        q = unpack_int32(sd[pre + '.weight_packed'], spec.weight_bits, i, packed_dim=1)
        z = unpack_int32(sd[pre + '.weight_zero_point'], spec.weight_bits, o, packed_dim=0) if not spec.symmetric else None
        gq = GroupQuant(q, sd[pre + '.weight_scale'], z, spec.weight_bits, spec.group_size)
        inits[n] = gq
        if os.environ.get('SN56_AR_LOAD_DEQUANT', '0') == '1':
            sp[n].data.copy_(gq.dequant().to(sp[n].dtype).to(sp[n].device))
    copied = 0
    for n, p in sp.items():
        if n not in inits and n in sd:
            p.data.copy_(sd[n].to(p.dtype).to(p.device))
            copied += 1
    log(f'AutoRound start loaded from {path}: {len(inits)} quantised weights, {copied} unquantised tensors')
    return inits
FOLD_INPUTS = ('self_attn.q_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.down_proj')

@torch.no_grad()
def fold_student(student, examples, power: float, seed: int, log=print) -> float:
    from quantkit.autoround import pack_samples
    from quantkit.fold import fold
    dev = next(student.parameters()).device
    ids = pack_samples(examples, 2048, int(os.environ.get('SN56_FOLD_ROWS', '32')), seed + 7)
    mods = {f'model.layers.{i}.{k}.weight': layer.get_submodule(k) for i, layer in enumerate(student.model.layers) for k in FOLD_INPUTS}
    X: dict = {}
    grid = [float(g) for g in os.environ.get('SN56_FOLD_SEARCH', '').split(',') if g.strip()]
    n_s = int(os.environ.get('SN56_FOLD_SEARCH_TOK', '2048'))
    S: dict = {}

    def hook(name):

        def f(_m, args):
            x = args[0].detach().float()
            x2 = x.reshape(-1, x.shape[-1])
            s = x2.pow(2).sum(0)
            X[name] = s if name not in X else X[name] + s
            if grid and name not in S:
                S[name] = x2[torch.linspace(0, x2.shape[0] - 1, min(n_s, x2.shape[0]), device=x2.device).long()].to(torch.bfloat16)
        return f
    hs = [m.register_forward_pre_hook(hook(n)) for n, m in mods.items()]
    ntok = 0
    try:
        for a in range(0, ids.shape[0], 4):
            b = ids[a:a + 4].to(dev)
            student.model(input_ids=b, use_cache=False)
            ntok += b.numel()
    finally:
        for h in hs:
            h.remove()
    X = {n: v / ntok for n, v in X.items()}
    probe = ids[:1, :512].to(dev)
    before = student(input_ids=probe).logits.float()
    ops = tuple((o for o in os.environ.get('SN56_FOLD_OPS', 'qkv,mlp,o,down').split(',') if o))
    if grid:
        power = fold_search(student, X, S, grid, ops, log)
    done = fold(student, X, power, ops=ops)
    after = student(input_ids=probe).logits.float()
    rel = float((after - before).pow(2).mean() / before.pow(2).mean())
    log(f"fold: power {(power if not isinstance(power, dict) else 'searched')}, ops {','.join(ops)}, {len(done)} folds over {len(student.model.layers)} layers from {ntok} tokens; logits relative change {rel:.2e} (bf16 rounding of the scaled tensors)")
    return rel

@torch.no_grad()
def fold_search(student, X, S, grid, ops, log=print) -> dict:
    from quantkit.fold import column_factor
    from quantkit.qat import mse_init
    cfg = student.config
    nh, nkv = (cfg.num_attention_heads, cfg.num_key_value_heads)
    out, hist = ({}, {})
    for i, layer in enumerate(student.model.layers):
        p = f'model.layers.{i}.'
        a, m = (layer.self_attn, layer.mlp)
        groups = {'qkv': ('self_attn.q_proj', (a.q_proj, a.k_proj, a.v_proj)), 'mlp': ('mlp.gate_proj', (m.gate_proj, m.up_proj)), 'o': ('self_attn.o_proj', (a.o_proj,)), 'down': ('mlp.down_proj', (m.down_proj,))}
        for op, (inp, mods) in groups.items():
            if op not in ops:
                continue
            x = S[p + inp + '.weight'].float()
            x2 = X[p + inp + '.weight']
            best = None
            for g in grid:
                if g == 0:
                    c = torch.ones_like(x2)
                elif op == 'o':
                    hd = x2.shape[0] // nh
                    cv = column_factor(x2.view(nkv, nh // nkv, hd).mean(1).reshape(-1), -g)
                    c = cv.view(nkv, 1, hd).expand(nkv, nh // nkv, hd).reshape(-1)
                else:
                    c = column_factor(x2, -g)
                num = den = 0.0
                for mod in mods:
                    W = mod.weight.float()
                    Q = mse_init((W / c).to(torch.bfloat16), 2, 64, zeros=(-1, 0)).dequant().to(W.device).float()
                    y = x @ W.t()
                    num += float((x * c @ Q.t() - y).pow(2).sum())
                    den += float(y.pow(2).sum())
                e = num / max(den, 1e-30)
                if best is None or e < best[0]:
                    best = (e, g)
            out[p + op] = best[1]
            hist.setdefault(op, []).append(best[1])
    log('fold search: ' + '; '.join((f'{op} {sorted(set(v))} mean {sum(v) / len(v):.3f}' for op, v in hist.items())))
    return out

def _stats(teacher, examples, names, seed=1, n_batches=60):
    import random
    from quantkit.qat import batches, collate
    from quantkit.rdq import activation_stats
    import torch.nn.functional as F
    sub = examples[:6000]
    bs = [collate(sub, b, torch.device('cuda')) for b in batches(sub, 2048, random.Random(seed))[:n_batches]]

    def lf(m, ids, lab, att):
        pos = lab[:, 1:] != -100
        h = m.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1][pos][:1500]
        return F.cross_entropy(head_logits(m, h), ids[:, 1:][pos][:1500], reduction='sum')
    return activation_stats(teacher, bs, names, lf)

def effective_size(total_bytes: float, r: float, knee: float=1.04, cap: float=1.08, curvature: float=2500.0) -> float:
    import math
    return float('inf') if r > cap else total_bytes * math.exp(curvature * max(0.0, r - knee) ** 2)
_NO_COMPILE = [False]

def _compile_off(models) -> None:
    from quantkit.qat import uncompile_layers
    from torch import _dynamo as _dyn
    _NO_COMPILE[0] = True
    _dyn.config.disable = True
    _dyn.reset()
    for m in models:
        if m is not None and hasattr(m, 'model') and hasattr(m.model, 'layers'):
            uncompile_layers(m)

def run_qat_freeform(task, base, log, publish, reserve_s: float=150.0, fallback_mb: float=float('inf')) -> bool:
    from transformers import AutoTokenizer
    from quantkit.calib import load_calibration
    from quantkit import e8
    from quantkit.rdq import RDLinear, allocate, entropy_bits, level_bits, rd_init, wrap_embedding
    from quantkit.vocab import keep_mask
    if task.calibration_path is None or not task.calibration_path.exists():
        return False
    seed = int(os.environ.get('SN56_SEED', '0'))
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=token_cap(task), max_len=2048, seed=seed, exclude=task.calibration_path, log=log)
    if len(examples) < 100:
        return False
    teacher, student = (_load(task, teacher=True), _load(task))
    _pad_setup(task, log)
    for p in teacher.parameters():
        p.requires_grad_(False)
    ref = Reference(teacher, load_calibration(task.calibration_path))
    knee = task.target.knee if task.target and task.target.knee else 1.04
    cap = task.target.cap if task.target and task.target.cap else 1.08
    curv = task.target.curvature if task.target and task.target.curvature else 2500.0
    margin = float(os.environ.get('SN56_KNEE_MARGIN', '0.005'))
    goal = knee - margin
    names = [n for n, p in student.named_parameters() if n.startswith('model.layers.') and is_quantised_weight(n, list(p.shape))]
    ps = dict(student.named_parameters())
    lr_base = float(os.environ.get('SN56_LR', '1e-4'))
    X, D = _stats(teacher, examples, names)
    for p in teacher.parameters():
        p.requires_grad_(False)
    bits0 = float(os.environ.get('SN56_BITS', '1.75'))
    ws = {n: ps[n].data for n in names}
    steps, cols, _ = allocate(ws, X, D, bits0)
    orig = {n: ws[n].clone() for n in names}
    inits = {n: rd_init(ws[n], 1.0) for n in names}
    ql = wrap(student, inits, lambda l, g: RDLinear(l, g))
    for q in ql.values():
        if e8.wanted(tuple(q.weight.shape)):
            q.lattice = 'e8'
    with torch.no_grad():
        for n, q in ql.items():
            q.col = cols[n]
            q.weight.copy_(orig[n].float())
            q.scale.copy_(steps[n].unsqueeze(1))
    if os.environ.get('SN56_FF_E8_GPTQ', '0') == '1' and any((getattr(q, 'lattice', None) == 'e8' for q in ql.values())):
        from quantkit.ddp import block_samples
        from quantkit.gptq import e8_teacher_start
        t_s = time.time()
        smp, _ = block_samples(examples, seed)
        e8q = {n: q for n, q in ql.items() if getattr(q, 'lattice', None) == 'e8'}
        starts = e8_teacher_start(teacher, [x.to(next(teacher.parameters()).device) for x in smp[:int(os.environ.get('SN56_GPTQ_SAMPLES', '128'))]], lambda n: e8q[n]._steps() if n in e8q else None, log=lambda m: None, robust=10.0)
        with torch.no_grad():
            for n, w in starts.items():
                e8q[n].weight.copy_(w.to(e8q[n].weight.device))
        log(f'E8 error-feedback start: {len(starts)} tensors in {time.time() - t_s:.0f} s')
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
        log(f'script mask unavailable ({type(e).__name__}); keeping all unused rows')
        keep = None
    tmap = wrap_embedding(student, seen.cuda(), 0.35, keep=keep)
    tables = list(tmap.values())
    qset = {id(p) for q in ql.values() for p in (q.weight, q.scale)} | {id(p) for t in tables for p in (t.latent, t.step)}
    log(f'freeform: start calibration r {ref.r(student):.4f}, goal {goal:.4f}, {task.seconds_left():.0f} s left')
    shares = [float(x) for x in os.environ.get('SN56_CYCLES', '0.6,0.22,0.18').split(',')]
    from quantkit.e2e_run import host_gb_available
    best, cache = ((fallback_mb, 1.0, None), TeacherCache(max(QATConfig.cache_teacher_gb, min(48.0, host_gb_available() - 30))))
    total = task.seconds_left() - reserve_s
    hist, applied = ([], 0.0)
    for i, sh in enumerate(shares):
        sec = min(total * sh, task.seconds_left() - reserve_s)
        if sec < 45:
            break
        lr = lr_base if i == 0 else 0.4 * lr_base
        bt = int(os.environ.get('SN56_QAT_BATCH', '4096'))
        qcfg = QATConfig(seconds=sec, seed=seed + i, lr=lr, warmup=0.02 if i == 0 else 0.05, compile_layers=not _NO_COMPILE[0], batch_tokens=bt, accum=max(1, 8192 // bt), prompt_kl=float(os.environ.get('SN56_PKL', '0.3')), ce_weight=float(os.environ.get('SN56_CE', '0.1')))
        if not _NO_COMPILE[0]:
            import shutil
            if shutil.which(os.environ.get('CXX', 'g++')) is None and shutil.which('c++') is None:
                log('freeform QAT: no C++ compiler found: torch.compile off (eager)')
                _compile_off((student, teacher))
        if _NO_COMPILE[0]:
            qcfg.compile, qcfg.compile_layers = (False, False)
        try:
            train(student, teacher, ql, examples, qcfg, log=log, tables=tables, cache=cache)
        except Exception as e:
            if _NO_COMPILE[0] or not any((k in f'{type(e).__name__} {e}' for k in ('Inductor', 'Cxx', 'C++ compiler', 'torch._dynamo'))):
                raise
            log(f'freeform QAT: torch.compile failed ({type(e).__name__}: {str(e)[:120]}); this cycle again without compile')
            _compile_off((student, teacher))
            qcfg.compile, qcfg.compile_layers = (False, False)
            train(student, teacher, ql, examples, qcfg, log=log, tables=tables, cache=cache)
        r = ref.r(student)
        mb = (sum((level_bits(q) for q in ql.values())) + sum((t.rate_bits() for t in tables))) / 8000000.0
        s_eff = effective_size(mb, r + 0.002, knee, cap, curv)
        log(f'cycle {i + 1}: calibration r {r:.4f}, about {mb:.1f} MB, effective {s_eff:.1f}')
        if s_eff < best[0]:
            extra = {n: p.detach() for n, p in student.named_parameters() if id(p) not in qset and (not n.startswith('model.embed_tokens')) and (not n.startswith('lm_head'))}
            size = publish(ql, tmap, extra)
            best = (s_eff, r, size)
        hist.append((applied, r))
        if i + 1 < len(shares):
            slope = 0.12
            if os.environ.get('SN56_CTRL_SECANT', '0') == '1' and len(hist) >= 2 and (abs(hist[-1][0] - hist[-2][0]) > 0.05):
                slope = min(0.3, max(0.03, (hist[-2][1] - hist[-1][1]) / (hist[-1][0] - hist[-2][0])))
            up = float(os.environ.get('SN56_CTRL_UP', '0.4'))
            dbits = max(-0.4, min(up, (r - 0.012 - goal) / slope))
            applied += dbits
            m = 2.0 ** (-dbits)
            log(f'steps x {m:.3f} for the next cycle ({dbits:+.2f} bits; slope {slope:.3f} r per bit)')
            with torch.no_grad():
                for q in ql.values():
                    q.scale.mul_(m)
    return best[2] is not None
