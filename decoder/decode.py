import os as _os, sys as _sys
if __name__ == "__main__":
    for _f in sorted(_os.listdir(_sys.argv[1])):
        if _f.endswith(".bin") and open(_os.path.join(_sys.argv[1], _f), "rb").read(4) == b"PRS1":
            _os.execv(_sys.executable, [_sys.executable, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "prs1.py"), *_sys.argv[1:]])
import ctypes, json, math, os, struct, sys
import numpy as np, torch, zstandard
from concurrent.futures import ThreadPoolExecutor
from safetensors.torch import save_file

Z = lambda b: zstandard.ZstdDecompressor().decompress(b)  # one per call: the object is not thread-safe
L = ctypes.CDLL("/build/q.so" if os.path.exists("/build/q.so") else os.environ["QSO"])
L.q_mem.restype = L.q8_mem.restype = L.q8x_mem.restype = L.qt_mem.restype = ctypes.c_size_t
U8, I8, LG = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.c_long


def ptr(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


def levels(mm, r, o, i, e8=False, wide=False, x=False, sg=None):
    g = lambda k: np.frombuffer(bytes(mm[r[k][0]:r[k][0] + r[k][1]]), np.uint8)
    nb = lambda k, n: np.stack([g(k) & 15, g(k) >> 4], 1).reshape(-1)[:n].astype(np.uint8)
    if x:  # e8x: classes one byte each, zstd
        rc, cc = (np.frombuffer(Z(bytes(mm[r[k][0]:r[k][0] + r[k][1]])), np.uint8)[:n].copy() for k, n in (("r", o), ("c", i)))
        assert len(rc) == o and len(cc) == i
    else:
        rc, cc = nb("r", o), nb("c", i)
    odd_abs = r.get("odd_abs", 0)
    if odd_abs not in (0, 1) or (odd_abs and (not x or sg is not None)):
        raise ValueError("invalid E8 odd-magnitude coding mode")
    swap = None
    if "last_row" in r:
        choices = np.frombuffer(Z(g("last_row").tobytes()), np.uint8)
        if not x or sg is not None or o % 8 or len(choices) != o // 8 or (choices > 7).any():
            raise ValueError("invalid E8 last-row permutation")
        starts = np.arange(len(choices)) * 8
        last, selected = starts + 7, starts + choices
        rc[last], rc[selected] = rc[selected], rc[last]
        swap = last, selected
    buf = np.frombuffer(bytes(mm[r["l"][0]:r["l"][0] + r["l"][1]]), np.uint8)
    out = np.empty((o, i), np.int16 if wide or x else np.int8)
    if sg is not None:  # tcq: D int16, the trellis restarting every sg rows
        mem = ctypes.create_string_buffer(L.qt_mem())
        L.qt_dec(ptr(buf, ctypes.c_uint8), ctypes.c_size_t(len(buf)), ptr(out, ctypes.c_int16), LG(o), LG(i), ptr(rc, ctypes.c_uint8), ptr(cc, ctypes.c_uint8), LG(sg), mem)
        return out
    mem = ctypes.create_string_buffer(L.q8x_mem() if x else L.q8_mem() if e8 else L.q_mem())
    decode = L.q8x_abs_dec if odd_abs else L.q8x_dec if x else L.q8w_dec if wide else L.q8_dec if e8 else L.q_dec
    decode(ptr(buf, ctypes.c_uint8), ctypes.c_size_t(len(buf)), ptr(out, ctypes.c_int16 if x or wide else ctypes.c_int8), LG(o), LG(i), ptr(rc, ctypes.c_uint8), ptr(cc, ctypes.c_uint8), mem)
    if swap is not None:
        last, selected = swap
        out[last], out[selected] = out[selected], out[last]
    return out


def bf(mm, r, z=False):
    b = bytes(mm[r[0]:r[0] + r[1]])
    if z:  # zstd(byte planes): all high bytes, then all low bytes
        p = np.frombuffer(Z(b), np.uint8)
        n = len(p) // 2
        u = np.empty(2 * n, np.uint8)
        u[1::2], u[0::2] = p[:n], p[n:]
        b = u.tobytes()
    a = np.frombuffer(b, np.int16).copy()
    return torch.from_numpy(a).view(torch.bfloat16)


def rd(mm, r, o, i):
    z = bool(r.get("z"))
    t = torch.from_numpy(levels(mm, r, o, i)).float() * bf(mm, r["t"], z).float().unsqueeze(1)
    if "q" in r:
        t = t * bf(mm, r["q"], z).float()
    return t.to(torch.bfloat16)


def e8(mm, r, o, i, wide=False, x=False, sg=None):
    """E8 points P = D / 2 (q8_dec; q8w_dec for the wide kind, q8x_dec for e8x), then the rd dequantisation."""
    z = bool(r.get("z"))
    t = torch.from_numpy(levels(mm, r, -(-o // 8) * 8, i, e8=True, wide=wide, x=x, sg=sg)[:o].astype(np.float32) * 0.5) * bf(mm, r["t"], z).float().unsqueeze(1)
    if "q" in r:
        t = t * bf(mm, r["q"], z).float()
    return t.to(torch.bfloat16)


def fwht_blocks(x, bs):
    """Orthonormal Walsh-Hadamard transform of every block of bs along the last dim, float32 butterflies (as quantkit.sep)."""
    sh = x.shape
    y = x.float().reshape(-1, sh[-1] // bs, bs)
    h = 1
    while h < bs:
        y = y.reshape(y.shape[0], y.shape[1], bs // (2 * h), 2, h)
        a, b = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = torch.stack((a + b, a - b), 3)
        h *= 2
    return (y.reshape(sh) * torch.tensor(1.0 / math.sqrt(bs), dtype=torch.float32)).reshape(sh)


def unrot(t, rot):
    seed, bs = rot
    s = torch.from_numpy((np.random.RandomState(seed).randint(0, 2, t.shape[-1]) * 2 - 1).astype(np.float32))
    return (fwht_blocks(t.float(), bs) * s).to(torch.bfloat16)


def tensor(mm, r):
    t = tensor0(mm, r)
    return unrot(t, r["rot"]) if "rot" in r else t


def bf16_words_from_exponent_planes(payload, count):
    exponent, sign_mantissa = np.frombuffer(payload, np.uint8).reshape(2, count)
    mantissa = sign_mantissa.astype('<u2')
    return (exponent.astype('<u2') << 7) | (mantissa & 127) | ((mantissa & 128) << 8)


def grouped_bf16(mm, record):
    shape = record['s']
    group_size = record['group_size']
    bits = record['bits']
    affine = record['k'] == 'bf16_group_affine'
    scale_planes = record.get('scale_planes', False)
    code_ans = record.get('code_ans', False)
    if (len(shape) != 2 or min(shape) <= 0 or type(group_size) is not int
            or group_size not in (64, 128, 256) or shape[-1] % group_size
            or type(bits) is not int or bits not in (5, 6, 7, 8) or type(scale_planes) is not bool
            or type(code_ans) is not bool or (code_ans and not (affine and scale_planes))):
        raise ValueError(f"invalid grouped BF16 shape or settings for {record['n']}")
    count = math.prod(shape)
    groups = count // group_size
    offset, size = record['o']
    frame = memoryview(mm)[offset:offset + size]
    param_bytes = (4 if affine else 2) * groups
    if len(frame) != size:
        raise ValueError(f"invalid grouped BF16 frame size for {record['n']}")
    if code_ans:
        try:
            from affine_ans import decode_affine_codes
        except ModuleNotFoundError as error:
            if error.name != "affine_ans":
                raise
            from decoder.affine_ans import decode_affine_codes
        payload = decode_affine_codes(frame, groups, group_size, bits, L)
    else:
        if zstandard.frame_content_size(frame) != count + param_bytes:
            raise ValueError(f"invalid grouped BF16 frame size for {record['n']}")
        payload = Z(frame)
    codes = np.frombuffer(payload, np.int8, count=count).reshape(groups, group_size)
    if scale_planes:
        scale_words = bf16_words_from_exponent_planes(memoryview(payload)[count:count + 2 * groups], groups)
    else:
        scale_words = np.frombuffer(payload, '<u2', count=groups, offset=count)
    scales = (scale_words.astype('<u4') << 16).view('<f4')
    if not np.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError(f"invalid grouped BF16 scale for {record['n']}")
    if affine:
        offset_words = np.frombuffer(payload, '<u2', count=groups, offset=count + 2 * groups)
        offsets = (offset_words.astype('<u4') << 16).view('<f4')
        if not np.isfinite(offsets).all():
            raise ValueError(f"invalid grouped BF16 offset for {record['n']}")
    words = np.empty((groups, group_size), dtype='<u2')
    rows_per_chunk = (4 * 1024 ** 2) // group_size
    maximum = float(torch.finfo(torch.bfloat16).max)
    for start in range(0, groups, rows_per_chunk):
        rows = slice(start, start + rows_per_chunk)
        with np.errstate(over='ignore'):
            value = codes[rows] * scales[rows, None]
            if affine:
                value += offsets[rows, None]
        np.clip(value, -maximum, maximum, out=value)
        binary = value.view('<u4')
        words[rows] = (binary + 0x7fff + ((binary >> 16) & 1)) >> 16
    return torch.from_numpy(words.view('<i2')).view(torch.bfloat16).reshape(shape)


def tensor0(mm, r):
    s, k = r["s"], r["k"]
    if k == "zero":
        return torch.zeros(s, dtype=torch.bfloat16)
    if k == "raw":
        return torch.from_numpy(np.frombuffer(Z(bytes(mm[r["o"][0]:r["o"][0] + r["o"][1]])), np.int16).copy()).view(torch.bfloat16).reshape(s)
    if k == "bf16_exp":
        count = math.prod(s)
        offset, size = r["o"]
        frame = bytes(mm[offset:offset + size])
        if len(frame) != size or zstandard.frame_content_size(frame) != 2 * count:
            raise ValueError(f"invalid BF16 frame size for {r['n']}")
        words = bf16_words_from_exponent_planes(Z(frame), count)
        return torch.from_numpy(words.view(np.int16)).view(torch.bfloat16).reshape(s)
    if k == "bf16_ans":
        try:
            from bf16_ans import decode_bf16_matrix
        except ModuleNotFoundError as error:
            if error.name != "bf16_ans":
                raise
            from decoder.bf16_ans import decode_bf16_matrix

        offset, size = r["o"]
        frame = memoryview(mm)[offset:offset + size]
        if len(frame) != size:
            raise ValueError(f"invalid BF16 range frame size for {r['n']}")
        words = decode_bf16_matrix(frame, s, L)
        return torch.from_numpy(words.view(np.int16)).view(torch.bfloat16)
    if k in ("bf16_group", "bf16_group_affine"):
        return grouped_bf16(mm, r)
    if k == "rd":
        return rd(mm, r, *s)
    if k == "e8":
        return e8(mm, r, *s)
    if k == "e8w":
        return e8(mm, r, *s, wide=True)
    if k == "e8x":
        return e8(mm, r, *s, x=True)
    if k == "tcq":  # D = trellis reconstructions, dequantised as e8x
        return e8(mm, r, *s, x=True, sg=r["sg"])
    if k in ("e8m", "e8mw", "e8mx"):  # coded rows (as e8 / e8w / e8x) + one fill row for the others
        v, d = s
        keep = np.unpackbits(np.frombuffer(Z(bytes(mm[r["b"][0]:r["b"][0] + r["b"][1]])), np.uint8))[:v].astype(bool)
        t = bf(mm, r["mu"]).reshape(1, d).repeat(v, 1)
        t[torch.from_numpy(keep)] = e8(mm, r, int(keep.sum()), d, wide=k == "e8mw", x=k == "e8mx")
        return t
    v, d = s
    seen = np.unpackbits(np.frombuffer(Z(bytes(mm[r["b"][0]:r["b"][0] + r["b"][1]])), np.uint8))[:v].astype(bool)
    t = torch.empty(v, d, dtype=torch.bfloat16)
    t[torch.from_numpy(seen)] = rd(mm, r, int(seen.sum()), d)
    mu, mag = bf(mm, r["mu"]).float(), bf(mm, r["mag"]).float()
    kept = np.unpackbits(np.frombuffer(Z(bytes(mm[r["h"][0]:r["h"][0] + r["h"][1]])), np.uint8))[:v].astype(bool)
    n = int(kept.sum())
    sg = np.unpackbits(np.frombuffer(bytes(mm[r["g"][0]:r["g"][0] + r["g"][1]]), np.uint8))[:n * d].reshape(n, d)
    t[torch.from_numpy(~seen)] = mu.to(torch.bfloat16)
    t[torch.from_numpy(kept)] = (mu + (torch.from_numpy(sg.astype(np.float32)) * 2 - 1) * mag.unsqueeze(1)).to(torch.bfloat16)
    return t


def restore_qkf(path):
    mm = np.memmap(path, np.uint8, mode="r")
    assert bytes(mm[:4]) == b"QKF2"
    hl = struct.unpack("<I", bytes(mm[4:8]))[0]
    h = json.loads(Z(bytes(mm[8:8 + hl])))
    b = 8 + hl
    for r in h["t"]:
        for k in ("o", "l", "r", "c", "t", "q", "b", "h", "mu", "mag", "g", "last_row"):
            if k in r:
                r[k] = [r[k][0] + b, r[k][1]]
    ties = {j: r["src"] for j, r in enumerate(h["t"]) if r["k"] == "tie"}  # tied head: a copy of the decoded embedding, 0 bytes
    n, todo = 0, sorted((j for j in range(len(h["t"])) if j not in ties), key=lambda j: -np.prod(h["t"][j]["s"] or [1]))
    with ThreadPoolExecutor(int(os.environ.get("QDEC_POOL", "8"))) as ex:  # 8 on the validator; the miner's check may use more
        res = dict(zip(todo, ex.map(lambda j: tensor(mm, h["t"][j]), todo)))
    by_name = {h["t"][j]["n"]: j for j in todo}
    for j, src in ties.items():
        res[j] = res[by_name[src]].clone()
        assert list(res[j].shape) == list(h["t"][j]["s"]), (h["t"][j]["n"], src)
    return {r["n"]: res.pop(j) for j, r in enumerate(h["t"])}


def main(art, out):
    if os.path.isfile(os.path.join(art, "weights.l241")):
        from pathlib import Path
        if __package__:
            from .l241 import restore
        else:
            from l241 import restore
        save_file(restore(Path(art) / "weights.l241"), os.path.join(out, "model.safetensors"))
        return
    names = [f for f in sorted(os.listdir(art)) if f.endswith(".qkf")]
    path = os.path.join(art, names[-1])
    with open(path, 'rb') as source:
        magic = source.read(4)
    if magic == b'QKF4':
        if __package__:
            from . import q4
        else:
            import q4
        return q4.main(art, out)
    if magic != b'QKF2':
        raise ValueError(f'Unknown QKF format {magic!r}')
    tensors = restore_qkf(path)
    shard, size = {}, 0
    n = 0
    for key in list(tensors):
        x = tensors.pop(key)
        shard[key] = x.contiguous()
        size += x.numel() * 2
        if size >= 1 << 30:
            n += 1
            save_file(shard, os.path.join(out, f"model-{n:05d}.safetensors"))
            shard, size = {}, 0
    if shard:
        save_file(shard, os.path.join(out, f"model-{n + 1:05d}.safetensors"))


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    main(sys.argv[1], sys.argv[2])
