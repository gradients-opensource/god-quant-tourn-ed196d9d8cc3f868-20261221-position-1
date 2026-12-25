"""Dense int32 bit packing in the compressed-tensors `pack-quantized` layout that vLLM 0.31 loads.

Convention (compressed_tensors.compressors.pack_quantized.helpers.pack_to_int32, >= 0.18):
- inputs are signed integers in [-2^(b-1), 2^(b-1) - 1]; they are stored with an offset of 2^(b-1);
- element j of a packed row starts at bit j*b of a little-endian bitstream of 32-bit words, with no
  padding bits, so a value may straddle two words;
- weights are packed along dim 1 (input features), zero points along dim 0 (output features).
"""

import math

import torch

WORD_BITS = 32
_ROW_CHUNK = 4096


def packed_words(n: int, bits: int) -> int:
    return math.ceil(n * bits / WORD_BITS)


def _pack_rows(values: torch.Tensor, bits: int) -> torch.Tensor:
    """values: int64 [rows, cols], already offset to unsigned [0, 2^b). Returns int64 words [rows, n_words]."""
    rows, cols = values.shape
    n_words = packed_words(cols, bits)
    starts = torch.arange(cols, device=values.device, dtype=torch.int64) * bits
    word = starts // WORD_BITS
    shift = starts % WORD_BITS
    out = torch.zeros(rows, n_words + 1, dtype=torch.int64, device=values.device)
    low = (values << shift) & 0xFFFFFFFF
    out.scatter_add_(1, word.expand(rows, -1), low)
    spill = shift + bits > WORD_BITS
    if bool(spill.any()):
        high = values[:, spill] >> (WORD_BITS - shift[spill])
        out.scatter_add_(1, (word[spill] + 1).expand(rows, -1), high)
    return out[:, :n_words]


def _to_int32(words: torch.Tensor) -> torch.Tensor:
    """Reinterpret unsigned 32-bit values held in int64 as int32 (two's complement)."""
    words = torch.where(words >= 1 << 31, words - (1 << 32), words)
    return words.to(torch.int32)


def pack_int32(q: torch.Tensor, bits: int, packed_dim: int = 1) -> torch.Tensor:
    """Pack signed q (any int dtype, 2-D) into int32 words along packed_dim."""
    if q.dim() != 2:
        raise ValueError(f"pack_int32 expects a 2-D tensor, got {tuple(q.shape)}")
    if not 1 <= bits <= 8:
        raise ValueError(f"bits must be in [1, 8], got {bits}")
    offset = 1 << (bits - 1)
    v = q.to(torch.int64) + offset
    if int(v.min()) < 0 or int(v.max()) >= 1 << bits:
        raise ValueError(f"values outside the signed {bits}-bit range")
    if packed_dim == 0:
        v = v.t()
    chunks = [_pack_rows(v[i : i + _ROW_CHUNK].contiguous(), bits) for i in range(0, v.shape[0], _ROW_CHUNK)]
    out = _to_int32(torch.cat(chunks, 0))
    if packed_dim == 0:
        out = out.t()
    return out.contiguous()


def unpack_int32(packed: torch.Tensor, bits: int, n: int, packed_dim: int = 1) -> torch.Tensor:
    """Inverse of pack_int32: n is the unpacked length along packed_dim. Returns signed int8."""
    if packed_dim == 0:
        packed = packed.t()
    words = packed.to(torch.int64) & 0xFFFFFFFF
    starts = torch.arange(n, device=packed.device, dtype=torch.int64) * bits
    word = starts // WORD_BITS
    shift = starts % WORD_BITS
    mask = (1 << bits) - 1
    padded = torch.cat([words, torch.zeros(words.shape[0], 1, dtype=torch.int64, device=words.device)], 1)
    lo = padded[:, word] >> shift
    hi = padded[:, word + 1] << (WORD_BITS - shift)
    v = (lo | torch.where(shift + bits > WORD_BITS, hi, torch.zeros_like(hi))) & mask
    out = (v - (1 << (bits - 1))).to(torch.int8)
    if packed_dim == 0:
        out = out.t()
    return out.contiguous()
