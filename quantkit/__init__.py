import os
import sys
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

def setup_torch() -> None:
    import torch
    torch.backends.cuda.enable_cudnn_sdp(False)
    _window_skip()

def _window_skip() -> None:
    if os.environ.get('SN56_WINDOW_SKIP', '1') != '1':
        return
    try:
        import transformers.masking_utils as mu
    except ImportError:
        return
    f = getattr(mu, '_ignore_causal_mask_sdpa', None)
    if f is None or getattr(f, '_sn56_window', False):
        return

    def skip(padding_mask, q_length, kv_length, q_offset, kv_offset, local_attention_size=None):
        if local_attention_size is not None and kv_length == local_attention_size and (q_offset == 0) and (kv_offset == 0):
            local_attention_size = None
        return f(padding_mask, q_length, kv_length, q_offset, kv_offset, local_attention_size)
    skip._sn56_window = True
    mu._ignore_causal_mask_sdpa = skip
_KEEPER = 'quantkit.cli' in getattr(sys, 'orig_argv', [])[:4] and os.environ.get('SN56_KEEPER', '1') == '1'
if not _KEEPER:
    setup_torch()
