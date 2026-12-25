import os
import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
ON = os.environ.get('SEP_WBUILD', '1') == '1'
TILE = tuple((int(x) for x in os.environ.get('SEP_WBUILD_TILE', '8,256,4').split(',')))
if triton is not None:

    @triton.jit
    def _wbuild_kernel(P2, RA, CB, OUT, n_cols, BR: tl.constexpr, BC: tl.constexpr):
        ri = tl.program_id(0) * BR + tl.arange(0, BR)
        ci = tl.program_id(1) * BC + tl.arange(0, BC)
        cm = ci < n_cols
        off = ri[:, None].to(tl.int64) * n_cols + ci[None, :]
        p = tl.load(P2 + off, mask=cm[None, :], other=0).to(tl.float32)
        ra = tl.load(RA + ri)
        cb = tl.load(CB + ci, mask=cm, other=0.0)
        w = p * 0.5 * ra[:, None] * cb[None, :]
        b = w.to(tl.uint32, bitcast=True)
        b = b + 32767 + (b >> 16 & 1) & 4294901760
        tl.store(OUT + off, b.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=cm[None, :])

def build_ref(p2: torch.Tensor, ra: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
    return (p2.float() * 0.5 * ra[:, None] * cb[None, :]).to(torch.bfloat16)

def _kernel_ok(p2: torch.Tensor) -> bool:
    if triton is None or not ON:
        return False
    if os.environ.get('TRITON_INTERPRET', '0') == '1':
        return True
    return p2.is_cuda

def build(p2: torch.Tensor, ra: torch.Tensor, cb: torch.Tensor, out: torch.Tensor | None=None, tile: tuple | None=None) -> torch.Tensor:
    o, i = p2.shape
    BR, BC, NW = tile or TILE
    if not _kernel_ok(p2) or o % BR or p2.dtype != torch.int16 or (not p2.is_contiguous()):
        w = build_ref(p2, ra, cb)
        if out is not None:
            out.copy_(w)
            return out
        return w
    ra = ra.float().contiguous()
    cb = cb.float().contiguous()
    if out is None:
        out = torch.empty((o, i), device=p2.device, dtype=torch.bfloat16)
    _wbuild_kernel[o // BR, triton.cdiv(i, BC)](p2, ra, cb, out, i, BR=BR, BC=BC, num_warps=NW)
    return out
