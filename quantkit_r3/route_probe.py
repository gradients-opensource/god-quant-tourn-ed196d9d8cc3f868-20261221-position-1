import os
import sys

def template_nll(model, examples, special: set[int], nll: float, n_examples: int=96, chunk: int=2048, seed: int=0):
    import random
    import torch
    import torch.nn.functional as F
    from quantkit_r3.heads import logits as head_logits
    dev = next(model.parameters()).device
    sp = torch.tensor(sorted(special), device=dev, dtype=torch.long)
    pick = random.Random(seed).sample(range(len(examples)), min(n_examples, len(examples)))
    hit = tot = t_hit = t_n = 0
    for k in pick:
        ids, lab = examples[k]
        x = torch.tensor([ids], device=dev)
        y = torch.tensor(lab[1:], device=dev)
        pos = (y != -100).nonzero().squeeze(1)
        if pos.numel() == 0:
            continue
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, :-1].index_select(0, pos)
        tgt = y.index_select(0, pos)
        for a in range(0, tgt.numel(), chunk):
            t = tgt[a:a + chunk]
            bad = F.cross_entropy(head_logits(model, h[a:a + chunk]).float(), t, reduction='none') > nll
            is_t = torch.isin(t, sp)
            hit += int(bad.sum())
            t_hit += int((bad & is_t).sum())
            t_n += int(is_t.sum())
        tot += int(tgt.numel())
    return (hit / max(tot, 1), t_hit, t_n)

def main(argv: list[str] | None=None) -> int:
    import torch
    from quantkit_r3.data import supervised_examples
    from quantkit_r3.e2e_run import _holdout
    from quantkit_r3.qat_run import _load
    from quantkit_r3.task import load_task
    from transformers import AutoTokenizer
    task = load_task(argv)
    seed = int(os.environ.get('SN56_SEED', '0'))
    tok = AutoTokenizer.from_pretrained(str(task.model_dir))
    examples = supervised_examples(task.dataset_path, task.dataset_type, tok, max_tokens=None, max_len=2048, seed=seed, exclude=task.calibration_path, log=lambda m: None)
    examples, _ = _holdout(examples, lambda m: None)
    model = _load(task)
    for p in model.parameters():
        p.requires_grad_(False)
    nll = float(os.environ.get('SN56_LABEL_NLL', '8'))
    special = set(tok.all_special_ids) | {int(i) for i in getattr(tok, 'added_tokens_decoder', {}).keys()}
    with torch.no_grad():
        share, wrong, n = template_nll(model, examples, special, nll)
    print(f'SHARE {share:.6f} of {len(examples)} examples', flush=True)
    print(f'TEMPLATE {wrong / max(n, 1):.6f} {wrong} {n}', flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main())
