import os
import random
import time
import torch

def _env(k, d):
    return os.environ.get(k, d)

def gen_on() -> bool:
    return _env('SEP_R3_GEN', '0') == '1'

def train_frac() -> float:
    return float(_env('SEP_R3_TRAIN_FRAC', '1') or '1')

def gen_seconds(window: float) -> float:
    return max(0.0, min(float(_env('SEP_R3_GEN_S', '240')), float(_env('SEP_R3_GEN_MAX_SHARE', '0.25')) * max(0.0, window)))

def gen_seconds_rank1() -> float:
    return max(0.0, float(_env('SEP_R3_GEN_S1', '900')))

def subset(rows: list, seed: int) -> list:
    f = train_frac()
    if not 0.0 < f < 1.0 or not rows:
        return rows
    k = max(1, int(round(len(rows) * f)))
    keep = sorted(random.Random(seed * 7919 + 4243).sample(range(len(rows)), k))
    return [rows[i] for i in keep]

def r3_rows(rows: list, gen: list, seed: int) -> list:
    out = subset(rows, seed)
    if gen:
        out = list(out) + list(gen)
    return out

def special_ids(model) -> tuple:
    cfg = getattr(model, 'generation_config', None)
    eos = getattr(cfg, 'eos_token_id', None) if cfg is not None else None
    if eos is None:
        eos = getattr(model.config, 'eos_token_id', None)
    pad = getattr(cfg, 'pad_token_id', None) if cfg is not None else None
    if pad is None:
        pad = eos[0] if isinstance(eos, (list, tuple)) else eos if eos is not None else 0
    return (eos, pad)

@torch.no_grad()
def sample_rows(model, rows: list, seconds: float, seed: int, log=print, stop=None, who: str='', max_len: int=2048) -> list:
    from quantkit_r3 import gen
    if seconds <= 0 or not rows:
        return []
    t0 = time.time()
    pool = gen.prompts_of(rows, int(_env('SEP_R3_GEN_MAX_PROMPT', '1024')))
    if not pool:
        log(f'sep R3 gen{who}: no prompts (no row has a supervised label after a prompt)')
        return []
    batch = max(1, int(_env('SEP_R3_GEN_BATCH', '64')))
    max_new = int(_env('SEP_R3_GEN_NEW', '256'))
    temp, top_p = (float(_env('SEP_R3_GEN_TEMP', '1.0')), float(_env('SEP_R3_GEN_TOP_P', '0.95')))
    cap_tok = int(_env('SEP_R3_GEN_MAX_TOKENS', '0'))
    rng = random.Random(seed * 1000003 + 17)
    order = list(range(len(pool)))
    rng.shuffle(order)
    dev = next(model.parameters()).device
    eos, pad = special_ids(model)
    was_training = model.training
    model.eval()
    out, toks, k, nb, why = ([], 0, 0, 0, 'time')
    try:
        while True:
            if time.time() - t0 >= seconds:
                break
            if stop is not None and stop():
                why = 'stopped'
                break
            if cap_tok and toks >= cap_tok:
                why = 'token cap'
                break
            idx = [order[(k + j) % len(order)] for j in range(min(batch, len(order)))]
            picked = sorted((pool[i] for i in idx), key=len)
            try:
                devs = [dev.index if dev.index is not None else 0] if dev.type == 'cuda' else []
                with torch.random.fork_rng(devices=devs):
                    torch.manual_seed(seed * 1000003 + 7 * nb + 1)
                    new = gen.sample(model, picked, max_new, temp, top_p, eos, pad)
            except torch.OutOfMemoryError:
                if dev.type == 'cuda':
                    torch.cuda.empty_cache()
                batch //= 2
                log(f'sep R3 gen{who}: out of memory, batch -> {batch}')
                if batch < 4:
                    why = 'out of memory'
                    break
                continue
            k += len(idx)
            nb += 1
            for ids, lab in new:
                if len(ids) <= max_len:
                    out.append((ids, lab))
                    toks += sum((1 for v in lab if v != -100))
    except Exception as e:
        why = f'failed ({type(e).__name__}: {e})'
    finally:
        if was_training:
            model.train()
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    dt = time.time() - t0
    log(f'sep R3 gen{who}: {len(out)} teacher rows, {toks} sampled tokens in {nb} batches of <= {batch}, {dt:.0f} s ({toks / max(dt, 1e-09):.0f} tok/s; {why}); prompts from {len(pool)} rows')
    return out
