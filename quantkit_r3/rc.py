import ctypes
import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np
_LIB = None
SRC = Path(__file__).resolve().parents[1] / 'decoder' / 'q.c'

def lib():
    global _LIB
    if _LIB is None:
        out = os.path.join(tempfile.mkdtemp(), 'q.so')
        source = SRC.with_name('bf16_ans.c')
        subprocess.run(['gcc', '-O3', '-shared', '-fPIC', '-o', out, str(SRC), str(source)], check=True)
        _LIB = ctypes.CDLL(out)
        _LIB.q_enc.restype = _LIB.q_mem.restype = _LIB.q8_enc.restype = _LIB.q8_mem.restype = _LIB.q8w_enc.restype = _LIB.q8x_enc.restype = _LIB.q8x_mem.restype = ctypes.c_size_t
        _LIB.q8x_abs_enc.restype = ctypes.c_size_t
        _LIB.qt_enc.restype = _LIB.qt_mem.restype = ctypes.c_size_t
    return _LIB

def classes(levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.abs(levels.astype(np.int16)).astype(np.float32)
    mean = max(float(a.mean()), 1e-06)

    def cls(x):
        return np.clip(np.round(8 + 4 * np.log2(np.maximum(x / mean, 0.001))), 0, 15).astype(np.uint8)
    return (cls(a.mean(1)), cls(a.mean(0)))

def _ptr(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))

def encode(levels: np.ndarray, rcl: np.ndarray, ccl: np.ndarray) -> bytes:
    L = lib()
    lv = np.ascontiguousarray(levels, dtype=np.int8)
    out = np.empty(lv.size * 3 + 1024, dtype=np.uint8)
    mem = ctypes.create_string_buffer(L.q_mem())
    n = L.q_enc(_ptr(lv, ctypes.c_int8), ctypes.c_long(lv.shape[0]), ctypes.c_long(lv.shape[1]), _ptr(rcl, ctypes.c_uint8), _ptr(ccl, ctypes.c_uint8), _ptr(out, ctypes.c_uint8), mem)
    return out[:n].tobytes()

def decode(data: bytes, rows: int, cols: int, rcl: np.ndarray, ccl: np.ndarray) -> np.ndarray:
    L = lib()
    buf = np.frombuffer(data, dtype=np.uint8)
    lv = np.empty((rows, cols), dtype=np.int8)
    mem = ctypes.create_string_buffer(L.q_mem())
    L.q_dec(_ptr(buf, ctypes.c_uint8), ctypes.c_size_t(len(data)), _ptr(lv, ctypes.c_int8), ctypes.c_long(rows), ctypes.c_long(cols), _ptr(rcl, ctypes.c_uint8), _ptr(ccl, ctypes.c_uint8), mem)
    return lv

def encode8(D: np.ndarray, rcl: np.ndarray, ccl: np.ndarray) -> bytes:
    L = lib()
    d = np.ascontiguousarray(D, dtype=np.int8)
    out = np.empty(d.size * 3 + 1024, dtype=np.uint8)
    mem = ctypes.create_string_buffer(L.q8_mem())
    n = L.q8_enc(_ptr(d, ctypes.c_int8), ctypes.c_long(d.shape[0]), ctypes.c_long(d.shape[1]), _ptr(rcl, ctypes.c_uint8), _ptr(ccl, ctypes.c_uint8), _ptr(out, ctypes.c_uint8), mem)
    return out[:n].tobytes()

def decode8(data: bytes, rows: int, cols: int, rcl: np.ndarray, ccl: np.ndarray) -> np.ndarray:
    L = lib()
    buf = np.frombuffer(data, dtype=np.uint8)
    d = np.empty((rows, cols), dtype=np.int8)
    mem = ctypes.create_string_buffer(L.q8_mem())
    L.q8_dec(_ptr(buf, ctypes.c_uint8), ctypes.c_size_t(len(data)), _ptr(d, ctypes.c_int8), ctypes.c_long(rows), ctypes.c_long(cols), _ptr(rcl, ctypes.c_uint8), _ptr(ccl, ctypes.c_uint8), mem)
    return d

def encode8w(D: np.ndarray, rcl: np.ndarray, ccl: np.ndarray) -> bytes:
    L = lib()
    d = np.ascontiguousarray(D, dtype=np.int16)
    out = np.empty(d.size * 6 + 1024, dtype=np.uint8)
    mem = ctypes.create_string_buffer(L.q8_mem())
    n = L.q8w_enc(_ptr(d, ctypes.c_int16), ctypes.c_long(d.shape[0]), ctypes.c_long(d.shape[1]), _ptr(rcl, ctypes.c_uint8), _ptr(ccl, ctypes.c_uint8), _ptr(out, ctypes.c_uint8), mem)
    return out[:n].tobytes()

def decode8w(data: bytes, rows: int, cols: int, rcl: np.ndarray, ccl: np.ndarray) -> np.ndarray:
    L = lib()
    buf = np.frombuffer(data, dtype=np.uint8)
    d = np.empty((rows, cols), dtype=np.int16)
    mem = ctypes.create_string_buffer(L.q8_mem())
    L.q8w_dec(_ptr(buf, ctypes.c_uint8), ctypes.c_size_t(len(buf)), _ptr(d, ctypes.c_int16), ctypes.c_long(rows), ctypes.c_long(cols), _ptr(rcl, ctypes.c_uint8), _ptr(ccl, ctypes.c_uint8), mem)
    return d

def encode8x(D: np.ndarray, rcl: np.ndarray, ccl: np.ndarray, *, odd_abs: bool = False) -> bytes:
    L = lib()
    d = np.ascontiguousarray(D, dtype=np.int16)
    out = np.empty(d.size * 6 + 1024, dtype=np.uint8)
    mem = ctypes.create_string_buffer(L.q8x_mem())
    encode = L.q8x_abs_enc if odd_abs else L.q8x_enc
    n = encode(_ptr(d, ctypes.c_int16), ctypes.c_long(d.shape[0]), ctypes.c_long(d.shape[1]), _ptr(rcl, ctypes.c_uint8), _ptr(ccl, ctypes.c_uint8), _ptr(out, ctypes.c_uint8), mem)
    return out[:n].tobytes()

def decode8x(data: bytes, rows: int, cols: int, rcl: np.ndarray, ccl: np.ndarray, *, odd_abs: bool = False) -> np.ndarray:
    L = lib()
    buf = np.frombuffer(data, dtype=np.uint8)
    d = np.empty((rows, cols), dtype=np.int16)
    mem = ctypes.create_string_buffer(L.q8x_mem())
    decode = L.q8x_abs_dec if odd_abs else L.q8x_dec
    decode(_ptr(buf, ctypes.c_uint8), ctypes.c_size_t(len(buf)), _ptr(d, ctypes.c_int16), ctypes.c_long(rows), ctypes.c_long(cols), _ptr(rcl, ctypes.c_uint8), _ptr(ccl, ctypes.c_uint8), mem)
    return d

def encode_tcq(D: np.ndarray, rcl: np.ndarray, ccl: np.ndarray, seg: int) -> bytes:
    L = lib()
    d = np.ascontiguousarray(D, dtype=np.int16)
    out = np.empty(d.size * 6 + 1024, dtype=np.uint8)
    mem = ctypes.create_string_buffer(L.qt_mem())
    n = L.qt_enc(_ptr(d, ctypes.c_int16), ctypes.c_long(d.shape[0]), ctypes.c_long(d.shape[1]), _ptr(rcl, ctypes.c_uint8), _ptr(ccl, ctypes.c_uint8), ctypes.c_long(seg), _ptr(out, ctypes.c_uint8), mem)
    if n == 0:
        raise ValueError('encode_tcq: not a TCQ code sequence')
    return out[:n].tobytes()

def decode_tcq(data: bytes, rows: int, cols: int, rcl: np.ndarray, ccl: np.ndarray, seg: int) -> np.ndarray:
    L = lib()
    buf = np.frombuffer(data, dtype=np.uint8)
    d = np.empty((rows, cols), dtype=np.int16)
    mem = ctypes.create_string_buffer(L.qt_mem())
    L.qt_dec(_ptr(buf, ctypes.c_uint8), ctypes.c_size_t(len(buf)), _ptr(d, ctypes.c_int16), ctypes.c_long(rows), ctypes.c_long(cols), _ptr(rcl, ctypes.c_uint8), _ptr(ccl, ctypes.c_uint8), ctypes.c_long(seg), mem)
    return d
