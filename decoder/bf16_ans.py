"""Lossless block coding for large BF16 matrices."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
import struct

import numpy as np
import zstandard


BLOCK_ROWS = 2048
PRECISION = 4096
SYMBOLS = 256
BLOCK = struct.Struct('<BII')
TABLE_BYTES = 2 * SYMBOLS * SYMBOLS * 2
U8 = ctypes.POINTER(ctypes.c_uint8)
U16 = ctypes.POINTER(ctypes.c_uint16)


@lru_cache(maxsize=2)
def _functions(library):
    encode, decode = library.encode_bf16_ans, library.decode_bf16_ans
    encode.argtypes = [U8, U8, U8, ctypes.c_size_t, U16, U16, U16, U16, U8]
    encode.restype = ctypes.c_size_t
    decode.argtypes = [U8, ctypes.c_size_t, U8, U8, U8, ctypes.c_size_t, U16, U16, U8, U16, U16, U8]
    decode.restype = ctypes.c_int
    return encode, decode


def _probabilities(classes, values):
    counts = np.bincount((classes.astype(np.int32) << 8) + values, minlength=SYMBOLS**2).reshape(SYMBOLS, SYMBOLS)
    frequency = np.zeros((SYMBOLS, SYMBOLS), dtype='<u2')
    for context in np.flatnonzero(counts.sum(axis=1)):
        row = counts[context]
        active = np.flatnonzero(row)
        scaled = row[active] * ((PRECISION - active.size) / row.sum())
        whole = np.floor(scaled).astype(np.uint16)
        frequency[context, active] = whole + 1
        remaining = PRECISION - int(frequency[context].sum())
        if remaining:
            top = np.argsort(scaled - whole, kind='stable')[-remaining:]
            frequency[context, active[top]] += 1
    return frequency


def _cumulative(frequency):
    cumulative = np.zeros_like(frequency)
    cumulative[:, 1:] = np.cumsum(frequency[:, :-1], axis=1, dtype=np.uint16)
    return cumulative


def _tables(frequency):
    sums = frequency.sum(axis=1)
    if ((sums != 0) & (sums != PRECISION)).any():
        raise ValueError('Invalid BF16 ANS probability table')
    lookup = np.zeros((SYMBOLS, PRECISION), dtype=np.uint8)
    symbols = np.arange(SYMBOLS, dtype=np.uint8)
    for context in np.flatnonzero(sums):
        lookup[context] = np.repeat(symbols, frequency[context])
    return frequency.ctypes.data_as(U16), _cumulative(frequency), lookup


def _classes(row_bias, column_bias):
    center = int(np.rint(column_bias.mean()))
    return np.clip(row_bias[:, None].astype(np.int16) + column_bias - center, 0, 255).astype(np.uint8).reshape(-1)


def _encode_block(words, library):
    rows, cols = words.shape
    exponent = ((words >> 7) & 255).astype(np.uint8)
    mantissa = ((words & 127) | ((words >> 8) & 128)).astype(np.uint8).reshape(-1)
    compressor = zstandard.ZstdCompressor(level=1)
    exponent_bytes = exponent.tobytes()
    planes = compressor.compress(exponent_bytes + mantissa.tobytes())
    sign = np.packbits(mantissa >> 7, bitorder='little')
    separated = compressor.compress(exponent_bytes + (mantissa & 127).tobytes() + sign.tobytes())
    mode, packed = (1, separated) if len(separated) < len(planes) else (0, planes)

    row_bias = np.rint(exponent.mean(axis=1)).astype(np.uint8)
    column_bias = np.rint(exponent.mean(axis=0)).astype(np.uint8)
    classes = _classes(row_bias, column_bias)
    exponent = exponent.reshape(-1)
    freq_e = _probabilities(classes, exponent)
    freq_m = _probabilities(exponent, mantissa)
    cdf_e, cdf_m = _cumulative(freq_e), _cumulative(freq_m)
    side = compressor.compress(freq_e.tobytes() + freq_m.tobytes() + row_bias.tobytes() + column_bias.tobytes())
    out = np.empty(4 * rows * cols + 4, dtype=np.uint8)
    end = ctypes.cast(out.ctypes.data + out.size, U8)
    encode, _ = _functions(library)
    size = encode(exponent.ctypes.data_as(U8), mantissa.ctypes.data_as(U8), classes.ctypes.data_as(U8), rows * cols,
                  freq_e.ctypes.data_as(U16), cdf_e.ctypes.data_as(U16),
                  freq_m.ctypes.data_as(U16), cdf_m.ctypes.data_as(U16), end)
    if not 4 <= size <= out.size:
        raise ValueError('Invalid BF16 ANS encoded length')
    if size + len(side) < len(packed):
        return BLOCK.pack(2, len(side), size) + side + out[-size:].tobytes()
    return BLOCK.pack(mode, 0, len(packed)) + packed


def encode_bf16_matrix(words, library):
    """Write independent row ranges using the smallest exact representation for each."""
    _functions(library)
    blocks = (words[start:start + BLOCK_ROWS] for start in range(0, words.shape[0], BLOCK_ROWS))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return b''.join(pool.map(lambda block: _encode_block(block, library), blocks))


def _decompress(frame, count):
    if zstandard.frame_content_size(frame) != count:
        raise ValueError('Invalid BF16 block content size')
    return zstandard.ZstdDecompressor().decompress(frame)


def _decode_ans_block(side, code, rows, cols, library):
    raw = _decompress(side, TABLE_BYTES + rows + cols)
    freq_e, freq_m = np.frombuffer(raw, '<u2', count=TABLE_BYTES // 2).reshape(2, SYMBOLS, SYMBOLS)
    classes = _classes(np.frombuffer(raw, np.uint8, count=rows, offset=TABLE_BYTES),
                       np.frombuffer(raw, np.uint8, count=cols, offset=TABLE_BYTES + rows))
    e, cdf_e, lookup_e = _tables(freq_e)
    m, cdf_m, lookup_m = _tables(freq_m)
    data = np.frombuffer(code, dtype=np.uint8)
    exponent = np.empty(rows * cols, dtype=np.uint8)
    mantissa = np.empty_like(exponent)
    _, decode = _functions(library)
    status = decode(data.ctypes.data_as(U8), data.size, exponent.ctypes.data_as(U8), mantissa.ctypes.data_as(U8),
                    classes.ctypes.data_as(U8), exponent.size, e, cdf_e.ctypes.data_as(U16), lookup_e.ctypes.data_as(U8),
                    m, cdf_m.ctypes.data_as(U16), lookup_m.ctypes.data_as(U8))
    if status != 0:
        raise ValueError('Invalid BF16 ANS range stream')
    return exponent, mantissa


def decode_bf16_matrix(frame, shape, library):
    """Restore BF16 words, including unusual bit patterns, from the row ranges."""
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError('Invalid shape for BF16 block coding')
    rows, cols = shape
    restored = np.empty(shape, dtype='<u2')
    offset = 0
    for start in range(0, rows, BLOCK_ROWS):
        height = min(BLOCK_ROWS, rows - start)
        count = height * cols
        if offset + BLOCK.size > len(frame):
            raise ValueError('Missing BF16 block header')
        mode, side_size, size = BLOCK.unpack_from(frame, offset)
        offset += BLOCK.size
        end = offset + side_size + size
        if end > len(frame) or not size:
            raise ValueError('Incomplete BF16 block')
        data = frame[offset + side_size:end]
        if mode == 2 and side_size:
            exponent, mantissa = _decode_ans_block(frame[offset:offset + side_size], data, height, cols, library)
        elif mode in (0, 1) and not side_size:
            raw = _decompress(data, 2 * count + ((count + 7) // 8 if mode else 0))
            exponent = np.frombuffer(raw, np.uint8, count=count)
            mantissa = np.frombuffer(raw, np.uint8, count=count, offset=count)
            if mode:
                signs = np.unpackbits(np.frombuffer(raw, np.uint8, offset=2 * count), count=count, bitorder='little')
                mantissa = mantissa | (signs << 7)
        else:
            raise ValueError('Unknown BF16 row range coding')
        exp, sm = exponent.astype('<u2'), mantissa.astype('<u2')
        restored[start:start + height] = ((exp << 7) | (sm & 127) | ((sm & 128) << 8)).reshape(height, cols)
        offset = end
    if offset != len(frame):
        raise ValueError('Unexpected bytes after the last BF16 block')
    return restored
