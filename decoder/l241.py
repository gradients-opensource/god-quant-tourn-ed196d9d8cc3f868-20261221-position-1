"""Decoder for L241 files. Load tensors into the matching BF16 architecture."""

import ctypes as C
import json
import os
import struct
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import zstandard as zstd

cpu = C.CDLL(os.getenv("CELLS_SO", "/build/cells.so"))
cpu.init_codec()
cpu.decode_matrix.argtypes = [
    C.c_void_p,
    C.c_int,
    C.c_void_p,
    C.c_int,
    C.c_int,
    C.c_int,
]
cpu.decode_matrix.restype = None


def slices(n, i, d):
    step = max(d, (6000000 // i // d) * d)
    for j in range(0, n, step):
        yield j, min(n - j, step)


def decode(payload, n, i, d):
    buf = np.frombuffer(payload, dtype=np.uint8)
    q = np.empty((n, i), dtype=np.int16)
    cpu.decode_matrix(buf.ctypes.data, len(payload), q.ctypes.data, n, i, d)
    return q


def readn(f, n):
    p = f.read(n)
    if len(p) != n:
        raise EOFError()
    return p


def read_header(f):
    magic, n = struct.unpack("<4sI", readn(f, 8))
    if magic != b"L241":
        raise ValueError("format")
    data = zstd.ZstdDecompressor().decompress(readn(f, n))
    l = struct.unpack("<I", data[:4])[0]
    return json.loads(data[4 : 4 + l]), bytearray(data[4 + l :])


def split(meta):
    at = 0
    for item in meta["records"]:
        n = (
            2 * (item["padded"] + item["shape"][1])
            if "padded" in item
            else item["bytes"]
        )
        yield item, at, n
        at += n


@torch.no_grad()
def restore(path):
    start = time.monotonic()
    with path.open("rb") as f, ThreadPoolExecutor(12) as pool:
        meta, values = read_header(f)
        d = meta["d"]
        if d != 24:
            raise ValueError("unsupported stripe width")
        tensors = {}
        keys = set()
        todo = deque()
        count = 0

        def consume():
            key, j, v = todo.popleft()
            if isinstance(v, tuple):
                future, rows, cols = v
                q = torch.from_numpy(future.result()[: len(rows)])
                v = (q.float().mul_(0.25).mul_(rows[:, None]).mul_(cols)).bfloat16()
            if not torch.isfinite(v).all():
                raise ValueError(key)
            if j is None:
                tensors[key].copy_(v)
            else:
                tensors[key][j : j + len(v)].copy_(v)

        for item, offset, n in split(meta):
            key = item["key"]
            assert key not in keys
            keys.add(key)
            shape = item["shape"]
            count += int(np.prod(shape))
            tensors[key] = torch.empty(shape, dtype=torch.bfloat16)
            v = torch.frombuffer(
                values, offset=offset, count=n // 2, dtype=torch.bfloat16
            )
            if "padded" not in item:
                todo.append((key, None, v.reshape(shape)))
            else:
                o, i = shape
                pad = item["padded"]
                a, b = v[:pad].float(), v[pad:].float()
                assert 0 <= pad - o < d and pad % d == 0
                for j, l in slices(pad, i, d):
                    data = readn(f, struct.unpack("<I", readn(f, 4))[0])
                    job = pool.submit(decode, data, l, i, d)
                    todo.append((key, j, (job, a[j : min(j + l, o)], b)))
                    while len(todo) >= 32:
                        consume()
        while todo:
            consume()
        assert offset + n == len(values) and not f.read(1)

        print(
            "RESTORED",
            path.parent.parent.parent.name,
            path.parent.name,
            count,
            round(time.monotonic() - start, 1),
            flush=True,
        )
        return tensors
