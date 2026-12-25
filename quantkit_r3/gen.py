import random
import time
import torch
from quantkit_r3.qat import _hidden, collate

def prompts_of(examples, max_prompt: int=1024):
    out = []
    for ids, lab in examples:
        k = next((i for i, l in enumerate(lab) if l != -100), None)
        if k and k <= max_prompt:
            out.append(ids[:k])
    return out

@torch.no_grad()
def sample(model, prompts, max_new: int, temperature: float, top_p: float, eos, pad: int):
    dev = next(model.parameters()).device
    L = max((len(p) for p in prompts))
    ids = torch.full((len(prompts), L), pad, dtype=torch.long)
    att = torch.zeros(len(prompts), L, dtype=torch.long)
    for r, p in enumerate(prompts):
        ids[r, L - len(p):] = torch.tensor(p)
        att[r, L - len(p):] = 1
    out = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), do_sample=True, temperature=temperature, top_p=top_p, max_new_tokens=max_new, pad_token_id=pad, eos_token_id=eos)
    res = []
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos]) if eos is not None else set()
    for r, p in enumerate(prompts):
        cont = out[r, L:].tolist()
        for j, t in enumerate(cont):
            if t in stops:
                cont = cont[:j + 1]
                break
        if len(cont) < 8:
            continue
        res.append((list(p) + cont, [-100] * len(p) + cont))
    return res

@torch.no_grad()
def grow(model, cache, examples, seconds: float, stop=None, batch: int=32, max_new: int=256, temperature: float=1.0, top_p: float=0.95, seed: int=0, prompts_kl: bool=True, log=print):
    cfg = model.generation_config
    eos = cfg.eos_token_id if cfg.eos_token_id is not None else model.config.eos_token_id
    pad = cfg.pad_token_id if cfg.pad_token_id is not None else eos[0] if isinstance(eos, (list, tuple)) else eos or 0
    pool = prompts_of(examples)
    if not pool:
        return 0
    rng, t0, added, toks = (random.Random(seed), time.time(), 0, 0)
    dev = next(model.parameters()).device
    d_bytes = model.config.hidden_size * 2
    full = False
    while time.time() - t0 < seconds and (not (stop is not None and stop.is_set())) and (not full):
        picked = sorted(rng.sample(pool, min(batch, len(pool))), key=len)
        new = sample(model, picked, max_new, temperature, top_p, eos, pad)
        for ex in new:
            examples.append(ex)
            i = len(examples) - 1
            ids, lab, att = collate(examples, [i], dev)
            pos = att[:, 1:].bool() if prompts_kl else lab[:, 1:] != -100
            if int(pos.sum()) * d_bytes > cache.room:
                examples.pop()
                full = True
                break
            cache.put([i], [int(pos.sum())], _hidden(model, ids, att, pos))
            added += 1
            toks += sum((1 for l in ex[1] if l != -100))
    log(f'teacher samples: {added} new examples, {toks} sampled tokens, {time.time() - t0:.0f} s')
    return added

@torch.no_grad()
def unseen(model, examples, seconds: float, batch: int=256, max_new: int=320, cut=(0.3, 0.6), temperature: float=1.0, top_p: float=0.95, seed: int=0, log=print):
    cfg = model.generation_config
    eos = cfg.eos_token_id if cfg.eos_token_id is not None else model.config.eos_token_id
    pad = cfg.pad_token_id if cfg.pad_token_id is not None else eos[0] if isinstance(eos, (list, tuple)) else eos or 0
    pool = [p for p in prompts_of(examples) if len(p) >= 16]
    if not pool:
        return []
    rng, t0, out, toks, ended = (random.Random(seed), time.time(), [], 0, 0)
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos]) if eos is not None else set()
    while time.time() - t0 < seconds:
        picked = [p[:max(8, int(len(p) * rng.uniform(*cut)))] for p in rng.sample(pool, min(batch, len(pool)))]
        picked.sort(key=len)
        for k in range(0, len(picked), batch):
            new = sample(model, picked[k:k + batch], max_new, temperature, top_p, eos, pad)
            out += new
            toks += sum((1 for ex in new for l in ex[1] if l != -100))
            ended += sum((1 for ex in new if ex[0][-1] in stops))
    dt = time.time() - t0
    log(f'teacher rows on cut prompts: {len(out)} rows, {toks} sampled tokens in {dt:.0f} s ({toks / max(dt, 1e-09):.0f} tok/s), {ended / max(len(out), 1):.0%} ended with EOS')
    return out
