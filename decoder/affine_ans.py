"""Reversible coding of affine integer codes conditioned on their BF16 parameters."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
import struct

import numpy as np
import zstandard

if __package__:
    from .bf16_ans import SYMBOLS, U8, U16, _cumulative, _decompress, _probabilities, _tables
else:
    from bf16_ans import SYMBOLS, U8, U16, _cumulative, _decompress, _probabilities, _tables


BLOCK_GROUPS = 16384
BLOCK = struct.Struct('<II')
FREQUENCY_BYTES = 2 * SYMBOLS * SYMBOLS
I8 = ctypes.POINTER(ctypes.c_int8)


@lru_cache(maxsize=2)
def _functions(library):
    encode, decode = library.encode_affine_ans, library.decode_affine_ans
    dimensions = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint]
    encode.argtypes = [I8, I8, U8, *dimensions, U16, U16, U8]
    encode.restype = ctypes.c_size_t
    decode.argtypes = [U8, ctypes.c_size_t, I8, I8, U8, *dimensions, U16, U16, U8]
    decode.restype = ctypes.c_int
    return encode, decode


def _arrays(side):
    groups = len(side) // 4
    exponent, mantissa = np.frombuffer(side, dtype=np.uint8, count=2 * groups).reshape(2, groups)
    mantissa = mantissa.astype('<u2')
    scale_words = (exponent.astype('<u2') << 7) | (mantissa & 127) | ((mantissa & 128) << 8)
    offset_words = np.frombuffer(side, dtype='<u2', count=groups, offset=2 * groups)
    scales = (scale_words.astype('<u4') << 16).view('<f4')
    offsets = (offset_words.astype('<u4') << 16).view('<f4')
    if not np.isfinite(scales).all() or not (scales > 0).all() or not np.isfinite(offsets).all():
        raise ValueError('Invalid BF16 parameters for affine range coding')
    centers = np.rint(np.clip(-offsets.astype(np.float64) / scales.astype(np.float64), -128, 127)).astype(np.int8)
    classes = ((scale_words >> 5) & 255).astype(np.uint8)
    return centers, classes


def _encode_block(codes, side, bits, library):
    groups, group_size = codes.shape
    centers, classes = _arrays(side)
    zero = 1 << (bits - 1)
    if codes.min() < -zero or codes.max() >= zero:
        raise ValueError('Affine codes exceed the declared precision')
    shifted = ((codes.astype(np.int16) - centers[:, None]) & (2 * zero - 1)).astype(np.uint8).reshape(-1)
    frequency = _probabilities(np.repeat(classes, group_size), shifted)
    cumulative = _cumulative(frequency)
    metadata = zstandard.ZstdCompressor(level=1).compress(frequency.tobytes() + side)
    out = np.empty(2 * codes.size + 4, dtype=np.uint8)
    end = ctypes.cast(out.ctypes.data + out.size, U8)
    encode, _ = _functions(library)
    length = encode(codes.ctypes.data_as(I8), centers.ctypes.data_as(I8), classes.ctypes.data_as(U8),
                    groups, group_size, bits, frequency.ctypes.data_as(U16), cumulative.ctypes.data_as(U16), end)
    if not 4 <= length <= out.size:
        raise ValueError('Invalid encoded affine range stream length')
    return BLOCK.pack(len(metadata), length) + metadata + out[-length:].tobytes()


def encode_affine_codes(codes, scale_planes, offsets, group_size, bits, library):
    """Encode the signed integers alongside their unchanged scale and offset bytes."""
    if bits not in (5, 6, 7, 8) or group_size not in (64, 128, 256):
        raise ValueError('Invalid affine group precision or size')
    code_rows = np.frombuffer(codes, dtype=np.int8).reshape(-1, group_size)
    groups = len(code_rows)
    if not groups or len(scale_planes) != 2 * groups or len(offsets) != 2 * groups:
        raise ValueError('Invalid affine code or BF16 parameter length')
    _functions(library)

    def encode(start):
        end = min(start + BLOCK_GROUPS, groups)
        side = scale_planes[start:end] + scale_planes[groups + start:groups + end] + offsets[2 * start:2 * end]
        return _encode_block(code_rows[start:end], side, bits, library)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return b''.join(pool.map(encode, range(0, groups, BLOCK_GROUPS)))


def _decode_block(table_and_side, stream, codes, bits, library):
    groups, group_size = codes.shape
    info = _decompress(table_and_side, FREQUENCY_BYTES + 4 * groups)
    side = info[FREQUENCY_BYTES:]
    centers, classes = _arrays(side)
    frequency = np.frombuffer(info, dtype='<u2', count=SYMBOLS**2).reshape(SYMBOLS, SYMBOLS)
    table, cumulative, symbols = _tables(frequency)
    packed = np.frombuffer(stream, dtype=np.uint8)
    _, decode = _functions(library)
    status = decode(packed.ctypes.data_as(U8), packed.size, codes.ctypes.data_as(I8), centers.ctypes.data_as(I8),
                    classes.ctypes.data_as(U8), groups, group_size, bits, table,
                    cumulative.ctypes.data_as(U16), symbols.ctypes.data_as(U8))
    if status:
        raise ValueError('Invalid affine range stream')
    return side


def decode_affine_codes(frame, groups, group_size, bits, library):
    """Restore the original code plane, scale planes, and affine offsets."""
    if groups <= 0 or bits not in (5, 6, 7, 8) or group_size not in (64, 128, 256):
        raise ValueError('Invalid affine group count, size, or precision')
    count = groups * group_size
    output = np.empty(count + 4 * groups, dtype=np.uint8)
    codes = output[:count].view(np.int8).reshape(groups, group_size)
    scales, offsets = output[count:count + 2 * groups], output[count + 2 * groups:]
    position = 0
    for begin in range(0, groups, BLOCK_GROUPS):
        end = min(begin + BLOCK_GROUPS, groups)
        size = end - begin
        if position + BLOCK.size > len(frame):
            raise ValueError('Missing affine range header')
        side_size, stream_size = BLOCK.unpack_from(frame, position)
        position += BLOCK.size
        split = position + side_size
        stop = split + stream_size
        if not side_size or stream_size < 4 or stop > len(frame):
            raise ValueError('Incomplete affine range block')
        side = _decode_block(frame[position:split], frame[split:stop], codes[begin:end], bits, library)
        values = np.frombuffer(side, np.uint8)
        scales[begin:end] = values[:size]
        scales[groups + begin:groups + end] = values[size:2 * size]
        offsets[2 * begin:2 * end] = values[2 * size:]
        position = stop
    if position != len(frame):
        raise ValueError('Unexpected bytes after the last affine range block')
    return output
