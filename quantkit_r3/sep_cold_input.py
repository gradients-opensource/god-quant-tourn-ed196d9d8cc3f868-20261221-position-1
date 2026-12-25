"""Keep observed input embeddings exact while widening the E8 grid on other rows."""

import json
import math

import torch

from quantkit_r3 import e8
from quantkit_r3.data import instruct_text, read_training_rows


def editable_rows(task, tokenizer, examples, size, has_time):
    protected = torch.zeros(size, dtype=torch.bool)

    def protect(ids):
        ids = torch.as_tensor(ids, dtype=torch.long)
        if ids.numel():
            if int(ids.min()) < 0 or int(ids.max()) >= size:
                raise ValueError('input token is outside the embedding vocabulary')
            protected[ids] = True

    protect(tokenizer.all_special_ids)
    protect([key for key, token in tokenizer.added_tokens_decoder.items() if token.special])
    for ids, _ in examples:
        protect(ids)
    calibration = json.loads(task.calibration_path.read_text())
    for row in calibration['examples']:
        protect(row['input_ids'])

    rows = read_training_rows(task.dataset_path)
    for start in range(0, len(rows), 128):
        if not has_time():
            return None
        texts = []
        for row in rows[start:start + 128]:
            if not isinstance(row, dict):
                continue
            answer = str(row.get(task.dataset_type.get('field_output') or 'output') or '')
            formatted = instruct_text(row, task.dataset_type)
            if answer and formatted and formatted.endswith(answer):
                prompt = formatted[:-len(answer)]
                texts.extend((prompt, answer, formatted, prompt + '\n' + answer))
        if texts:
            token_batches = tokenizer(texts, add_special_tokens=False)['input_ids']
            protect([token for ids in token_batches for token in ids])
    return ~protected


def project_partial_stripes(target, original, editable):
    old = original.reshape(-1, 8, original.shape[1])
    target = target.reshape(old.shape).clamp(-(e8.K - 1), e8.K - 1)
    edit = editable.reshape(-1, 8, 1)
    parity = old[:, :1] & 1
    # Preserve which side of the half-step a near-zero coordinate occupies.
    labels = target.double() - parity * .5
    rounded = torch.where(edit, labels.round(), (old - parity) // 2)
    residual = labels - rounded
    index = residual.abs().masked_fill(~edit, -torch.inf).argmax(dim=1, keepdim=True)
    chosen = rounded.gather(1, index)
    direction = torch.where(residual.gather(1, index) >= 0, 1., -1.)
    rounded.scatter_(1, index, chosen + direction * rounded.sum(1, keepdim=True).remainder(2))
    updated = (2 * rounded + parity).to(original.dtype)
    all_cold = edit.all(dim=1).flatten()
    if bool(all_cold.any()):
        dense = target[all_cold].reshape(-1, original.shape[1])
        updated[all_cold] = (2 * e8.nearest(dense)).to(original.dtype).reshape(-1, 8, original.shape[1])
    result = updated.reshape_as(original)
    if not torch.equal(result[~editable], original[~editable]):
        raise ValueError('projection changed a protected embedding row')
    if bool(((updated & 1) != (updated[:, :1] & 1)).any() or (updated.sum(1) % 4 != 0).any()):
        raise ValueError('projection produced an invalid E8 stripe')
    return result


@torch.no_grad()
def widen(record, teacher, editable, multiplier, has_time, *, full_scale=None):
    if (not math.isfinite(multiplier) or multiplier <= 1.
            or any(key in record for key in ('rot', 'keep', 'fill', 'tcq', 'sc'))):
        return None
    codes = record['p2'].detach().cpu()
    if (codes.ndim != 2 or codes.shape != teacher.shape or codes.shape[0] % 8
            or codes.dtype not in (torch.int8, torch.int16) or 2 * e8.K > torch.iinfo(codes.dtype).max):
        return None
    rows = record['row'].detach().cpu()
    columns = record['col'].detach().cpu().float()
    if rows.shape != editable.shape or columns.numel() != codes.shape[1] or not bool(editable.any()):
        return None
    widened = rows.clone()
    widened[editable] = (rows[editable].float() * multiplier).to(torch.bfloat16).to(rows.dtype)
    if full_scale is not None:
        if not math.isfinite(full_scale) or not multiplier <= full_scale <= 4.:
            return None
        full = editable.reshape(-1, 8).all(1).repeat_interleave(8)
        widened[full] = (rows[full].float() * full_scale).to(torch.bfloat16).to(rows.dtype)
    if not bool((torch.isfinite(widened) & (widened > 0)).all() and (torch.isfinite(columns) & (columns > 0)).all()):
        return None
    result = codes.clone()
    for start in range(0, codes.shape[0], 512):
        if not has_time():
            return None
        block = slice(start, start + 512)
        if bool(editable[block].any()):
            target = teacher[block].detach().to(device='cpu', dtype=torch.float32)
            unit = widened[block].float()[:, None] * columns[None, :]
            result[block] = project_partial_stripes(target / unit, codes[block], editable[block])
    return dict(record, p2=result, row=widened)


def publication_transform(task, base, name, tokenizer, examples, scale, remaining, log, *, full_scale=None):
    """Prepare one input mask per task, then project each trained snapshot independently."""
    try:
        scale = float(scale)
        if full_scale is not None:
            full_scale = float(full_scale)
            if not math.isfinite(full_scale) or not scale <= full_scale <= 4.:
                return None
        if (not math.isfinite(scale) or not 1. < scale <= 4. or base.tied
                or task.target is None or task.target.budget_nats is None
                or task.target.budget_nats <= 0. or remaining() < 900.):
            return None
        teacher = base.get(name)
        if teacher.ndim != 2 or teacher.shape[0] % 8 or teacher.dtype != torch.bfloat16:
            return None
        mask = editable_rows(task, tokenizer, examples, teacher.shape[0], lambda: remaining() > 840.)
        if mask is None or not bool(mask.any()) or bool(mask.all()):
            return None
    except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        log(f'sep input mask unavailable ({type(exc).__name__}: {exc})')
        return None
    count = int(mask.sum())

    def transform(snapshot, reserve, label):
        if name not in snapshot or remaining() <= reserve:
            return snapshot
        try:
            candidate = widen(snapshot[name], teacher, mask, scale, lambda: remaining() > reserve, full_scale=full_scale)
            if candidate is not None and remaining() > reserve:
                suffix = '' if full_scale is None else f', x{full_scale:g} for fully unobserved stripes'
                log(f'sep input embedding {label}: x{scale:g} on {count} unobserved rows{suffix}')
                return {**snapshot, name: candidate}
        except (IndexError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            log(f'sep input embedding retained ({type(exc).__name__}: {exc})')
        return snapshot
    return transform
