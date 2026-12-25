import os
from contextlib import contextmanager
from functools import partial
from itertools import islice
import torch
_BACKEND = 'sn56_qat_packed_sdpa'
_FA3_BACKEND = 'sn56_qat_packed_fa3'
_MAPPING = {'full_attention': None, 'sliding_attention': None}
_MASK_MODE = {}
_PACKED = [False]

def _packed_mask(*args, **kwargs):
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    if _PACKED[0]:
        return None
    return ALL_MASK_ATTENTION_FUNCTIONS['sdpa'](*args, **kwargs)

class PackedBatch(list):
    __slots__ = ('split',)

    def __init__(self, first, second):
        super().__init__(first + second)
        self.split = len(first)

def pack_epochs(draw):
    carry = []

    def packed():
        nonlocal carry
        pending = carry
        while len(pending) < 2:
            epoch = draw()
            if not epoch:
                raise ValueError('Cannot pack an empty QAT epoch')
            pending = pending + list(reversed(epoch))
        paired = len(pending) - len(pending) % 2
        carry = pending[paired:]
        return [PackedBatch(pending[i], pending[i + 1]) for i in range(paired - 2, -1, -2)]
    return packed

def _packed_attention(module, query, key, value, attention_mask, *, sn56_offsets=None, sn56_max_len=None, varlen_op=None, **kwargs):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if sn56_offsets is None:
        return ALL_ATTENTION_FUNCTIONS['sdpa'](module, query, key, value, attention_mask, **kwargs)
    if varlen_op is None:
        from torch.nn.attention.varlen import varlen_attn as varlen_op
    causal = kwargs.get('is_causal')
    if causal is None:
        causal = getattr(module, 'is_causal', True)
    if attention_mask is not None or not causal or kwargs.get('dropout', 0.0) or (kwargs.get('position_bias') is not None) or (query.size(0) != 1) or (query.dtype != torch.bfloat16) or (key.dtype != query.dtype) or (value.dtype != query.dtype):
        raise ValueError('Packed QAT requires causal, dropout-free BF16 SDPA without an additive attention bias')
    window = kwargs.get('sliding_window')
    left = -1 if window is None else window - 1
    q, k, v = (tensor.squeeze(0).transpose(0, 1) for tensor in (query, key, value))
    out = varlen_op(q, k, v, sn56_offsets, sn56_offsets, sn56_max_len, sn56_max_len, scale=kwargs.get('scaling'), window_size=(left, 0))
    return (out.unsqueeze(0), None)

def _fa3_varlen(q, k, v, cu_q, cu_k, max_q, max_k, *, scale, window_size):
    from flash_attn_interface import flash_attn_varlen_func
    causal = window_size[1] == 0
    window = (-1, -1) if window_size == (-1, 0) else window_size
    return flash_attn_varlen_func(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=scale, causal=causal, window_size=window)

def packed_hidden(model, ids, pos, lengths):
    frame = ids.shape[1]
    flat, positions, offsets = ([], [], [0])
    for row, length in enumerate(lengths):
        flat.extend(range(row * frame, row * frame + length))
        positions.extend(range(length))
        offsets.append(offsets[-1] + length)

    def upload(values, dtype):
        return torch.tensor(values, dtype=dtype, pin_memory=True).to(ids.device, non_blocking=True)
    packed = ids.flatten().index_select(0, upload(flat, torch.long)).unsqueeze(0)
    offsets = upload(offsets, torch.int32)
    row_ids = pos.div(frame, rounding_mode='floor')
    packed_pos = offsets.index_select(0, row_ids).long() + pos.remainder(frame)
    max_len = 1 << (max(lengths) - 1).bit_length()
    kwargs = dict(input_ids=packed, position_ids=upload(positions, torch.long).unsqueeze(0), use_cache=False, sn56_offsets=offsets, sn56_max_len=max_len)
    kind = type(model.model)
    mode = _MASK_MODE.get(kind)
    if mode is None:
        try:
            hidden = model.model(attention_mask=_MAPPING, **kwargs).last_hidden_state
            _MASK_MODE[kind] = 'mapping'
        except (AttributeError, TypeError):
            hidden = _unmasked(model, kwargs)
            _MASK_MODE[kind] = 'none'
    elif mode == 'mapping':
        hidden = model.model(attention_mask=_MAPPING, **kwargs).last_hidden_state
    else:
        hidden = _unmasked(model, kwargs)
    return hidden[0].index_select(0, packed_pos)

def _unmasked(model, kwargs):
    _PACKED[0] = True
    try:
        return model.model(attention_mask=None, **kwargs).last_hidden_state
    finally:
        _PACKED[0] = False

def teacher_full(teacher, ids, att, pos, counts, idx, examples):
    from quantkit_r3.qat import _hidden, frame_len
    output = []
    offset = 0
    for start, end in ((0, idx.split), (idx.split, len(idx))):
        length = frame_len((len(examples[i][0]) for i in idx[start:end]))
        stop = offset + sum(counts[start:end])
        selected = pos[offset:stop]
        frame = ids.shape[1]
        rows = selected.div(frame, rounding_mode='floor') - start
        restored = rows * length + selected.remainder(frame)
        output.append(_hidden(teacher, ids[start:end, :length].contiguous(), att[start:end, :length].contiguous(), restored))
        offset = stop
    return torch.cat(output)

def teacher_missing(teacher, examples, idx, missing, prompts, device):
    from quantkit_r3.qat import _hidden, collate, positions
    wanted = set(missing)
    states = {}
    for batch in (idx[:idx.split], idx[idx.split:]):
        selected = [i for i in batch if i in wanted]
        if not selected:
            continue
        ids, _, att = collate(examples, selected, device)
        pos, _, counts = positions(examples, selected, prompts, device)
        states.update(zip(selected, _hidden(teacher, ids, att, pos).split(counts), strict=True))
    return states

def normalize_packed_weights(weights, pos, frame, split):
    first = pos.div(frame, rounding_mode='floor') < split
    left = torch.where(first, weights, 0.0).sum().clamp_min(1e-12)
    right = torch.where(first, 0.0, weights).sum().clamp_min(1e-12)
    return 0.5 * weights / torch.where(first, left, right)

@contextmanager
def prepare(model, examples, log, *, microbatches=2):
    from quantkit_r3.qat import _hidden, collate, positions
    config = model.config
    dev = next(model.parameters()).device
    previous = getattr(config, '_attn_implementation', None)
    dropout = any((getattr(config, key, 0.0) for key in ('attention_dropout', 'attn_pdrop', 'hidden_dropout', 'hidden_dropout_prob', 'resid_pdrop')))
    sample = list(islice((i for i, (ids, _) in enumerate(examples) if 8 <= len(ids) <= 512), 5))
    if dev.type != 'cuda' or previous != 'sdpa' or dropout or (len(sample) < 2):
        log('qat packed SDPA uses standard QAT for this attention configuration')
        yield False
        return
    try:
        from torch.nn.attention.varlen import varlen_attn
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except ImportError:
        yield False
        return
    backends = [(_BACKEND, _packed_attention, 'PyTorch')]
    if os.environ.get('SN56_QAT_FA3', '0') == '1' and torch.cuda.get_device_capability(dev)[0] == 9:
        try:
            from flash_attn_interface import flash_attn_varlen_func
        except (ImportError, OSError, RuntimeError) as exc:
            log(f'qat FA3 unavailable ({exc})')
        else:
            backends.insert(0, (_FA3_BACKEND, partial(_packed_attention, varlen_op=_fa3_varlen), 'FA3'))
    was_training = model.training
    supported = False
    try:
        try:
            model.eval()
            with torch.no_grad():
                ids, _, att = collate(examples, sample, dev)
                pos, _, _ = positions(examples, sample, True, dev)
                reference = _hidden(model, ids, att, pos)
                lengths = [len(examples[i][0]) for i in sample]
                for backend, attention, label in backends:
                    ALL_ATTENTION_FUNCTIONS.register(backend, attention)
                    ALL_MASK_ATTENTION_FUNCTIONS.register(backend, _packed_mask)
                    config._attn_implementation = backend
                    try:
                        result = packed_hidden(model, ids, pos, lengths)
                        relative = float((reference.float() - result.float()).norm() / reference.float().norm().clamp_min(0.0001))
                        supported = 0.0 <= relative < 0.015
                        log(f"qat packed SDPA: reference relative L2 {relative:.6f} ({label}), {('enabled' if supported else 'failed compatibility check')}")
                    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
                        log(f'qat packed SDPA unavailable ({label}: {exc})')
                    if supported:
                        break
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            log(f'qat packed SDPA unavailable ({exc})')
        finally:
            model.train(was_training)
        if not supported:
            config._attn_implementation = previous
        if supported:
            log(f'qat packed SDPA: {microbatches} microbatch(es) per packed forward')
        yield (microbatches if supported else 0)
    finally:
        config._attn_implementation = previous
