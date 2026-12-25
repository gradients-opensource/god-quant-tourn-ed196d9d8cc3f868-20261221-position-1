from contextlib import contextmanager
import torch

@contextmanager
def use_fa3(student, log):
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from flash_attn_interface import flash_attn_func
    config = student.config
    original = config._attn_implementation
    if original != 'sdpa' or torch.cuda.get_device_capability(student.device)[0] != 9:
        log(f'AutoRound FA3 unavailable for {original}')
        yield
        return

    def attention(module, query, key, value, attention_mask, **kwargs):
        causal = kwargs.get('is_causal')
        if causal is None:
            causal = getattr(module, 'is_causal', True)
        window = kwargs.get('sliding_window')
        if attention_mask is not None or not causal or kwargs.get('dropout', 0.0) or (kwargs.get('position_bias') is not None) or (kwargs.get('alibi') is not None) or kwargs.get('softcap', 0.0) or (window is not None and window < query.size(-2)) or (query.size(-2) != key.size(-2)) or (query.dtype != torch.bfloat16) or (key.dtype != query.dtype) or (value.dtype != query.dtype) or (query.size(-1) not in (64, 96, 128, 192, 256)) or (query.size(-1) != key.size(-1)) or (query.size(-1) != value.size(-1)):
            return ALL_ATTENTION_FUNCTIONS['sdpa'](module, query, key, value, attention_mask, **kwargs)
        q, k, v = (tensor.transpose(1, 2) for tensor in (query, key, value))
        out = flash_attn_func(q, k, v, softmax_scale=kwargs.get('scaling'), causal=True, deterministic=True)
        return (out, None)
    name = 'sn56_ar_experiment_fa3'
    ALL_ATTENTION_FUNCTIONS.register(name, attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS['sdpa'])
    config._attn_implementation = name
    try:
        log('AutoRound enabled dense FA3 for supported BF16 causal attention')
        yield
    finally:
        config._attn_implementation = original
