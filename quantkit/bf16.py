import torch

def bf16_round(x: torch.Tensor) -> torch.Tensor:
    b = x.detach().float().contiguous().view(torch.int32)
    return (b + (32767 + (b >> 16 & 1)) & -65536).view(torch.float32).view(x.shape)

def bf16_round_ste(x: torch.Tensor) -> torch.Tensor:
    return x + (bf16_round(x) - x).detach()
