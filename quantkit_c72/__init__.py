import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before CUDA starts: variable batch shapes fragment otherwise


def setup_torch() -> None:
    """Import torch and set what every quantkit_c72 run needs (idempotent)."""
    import torch

    # PyTorch prefers cuDNN attention on H100-class GPUs and recompiles it for every new batch shape (0.4 s forward,
    # over 1 s forward + backward). The other kernels are equally fast once warm and have no such cost.
    torch.backends.cuda.enable_cudnn_sdp(False)


# The container entry (python -m quantkit.cli) is the keeper: a parent that never imports torch (it stays small for the
# OOM killer and sets the thread variables before any numerical library starts); its worker calls setup_torch itself.
_KEEPER = "quantkit.cli" in getattr(sys, "orig_argv", [])[:4] and os.environ.get("SN56_KEEPER", "1") == "1"
if not _KEEPER:
    setup_torch()
