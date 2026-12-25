"""Project 24-row stripes on the current torch stream, compiling from source offline."""

import ctypes as C
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from decoder.l241 import cpu

ptr = C.c_void_p
cpu.encode_matrix.argtypes = [ptr, C.c_int, C.c_int, C.c_int, ptr]
cpu.encode_matrix.restype = C.c_size_t


def check(code):
    if code:
        raise RuntimeError(f"Leech CUDA error {code}")


@lru_cache(maxsize=1)
def kernel():
    # The runtime image ships NVRTC but no nvcc or CUDA headers.
    rtc = C.CDLL("libnvrtc.so.12")
    driver = C.CDLL("libcuda.so.1")
    source = Path(__file__).with_name("leech.cu").read_bytes()
    prog = ptr()
    check(rtc.nvrtcCreateProgram(C.byref(prog), source, b"leech.cu", 0, None, None))
    arch = "{}{}".format(*torch.cuda.get_device_capability())
    opts = (C.c_char_p * 2)(
        b"--fmad=false", b"--gpu-architecture=compute_" + arch.encode()
    )
    try:
        size = C.c_size_t()
        if rtc.nvrtcCompileProgram(prog, len(opts), opts):
            check(rtc.nvrtcGetProgramLogSize(prog, C.byref(size)))
            log = C.create_string_buffer(size.value)
            check(rtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.value.decode())
        check(rtc.nvrtcGetPTXSize(prog, C.byref(size)))
        ptx = C.create_string_buffer(size.value)
        check(rtc.nvrtcGetPTX(prog, ptx))
    finally:
        rtc.nvrtcDestroyProgram(C.byref(prog))
    mod, init, fn = ptr(), ptr(), ptr()
    check(driver.cuModuleLoadData(C.byref(mod), ptx))
    check(driver.cuModuleGetFunction(C.byref(init), mod, b"make_words"))
    check(driver.cuModuleGetFunction(C.byref(fn), mod, b"leech24"))
    check(
        driver.cuLaunchKernel(
            init,
            16,
            1,
            1,
            256,
            1,
            1,
            0,
            ptr(torch.cuda.current_stream().cuda_stream),
            None,
            None,
        )
    )
    return driver, fn


def quant(w, d):
    assert (
        w.is_cuda
        and w.dtype == torch.float32
        and w.ndim == 2
        and d == 24
        and w.shape[0] % 24 == 0
    )
    x = w.contiguous()
    y = torch.empty_like(x, dtype=torch.int16)
    driver, fn = kernel()
    args = (ptr(x.data_ptr()), ptr(y.data_ptr()), C.c_int(x.shape[1]))
    addresses = (ptr * 3)(*(C.addressof(x) for x in args))
    check(
        driver.cuLaunchKernel(
            fn,
            x.numel() // 24,
            1,
            1,
            64,
            1,
            1,
            0,
            ptr(torch.cuda.current_stream().cuda_stream),
            addresses,
            None,
        )
    )
    return y


def encode(q, d, check=False):
    assert q.flags.c_contiguous and q.dtype == np.int16 and q.shape[0] % d == 0
    buf = np.empty(q.size * 6 + 128, dtype=np.uint8)
    n = cpu.encode_matrix(q.ctypes.data, *q.shape, d, buf.ctypes.data)
    assert n <= buf.size
    if check:
        out = np.empty_like(q)
        cpu.decode_matrix(buf.ctypes.data, n, out.ctypes.data, *q.shape, d)
        if not np.array_equal(out, q):
            raise ValueError("coordinate stream round trip")
    return buf[:n].tobytes()


def fit(x, d, target):
    lo, hi = (0.16, 7.0) if d == 24 else (0.05, 3.0)
    best = None
    for j in range(10):
        s = (lo * hi) ** 0.5
        q = quant(x / s, d)
        bpw = 8 * len(encode(q.cpu().numpy(), d)) / q.numel()
        if best is None or abs(target - bpw) < abs(target - best[0]):
            best = (bpw, s)
        if bpw > target:
            lo = s
        else:
            hi = s
    return best
