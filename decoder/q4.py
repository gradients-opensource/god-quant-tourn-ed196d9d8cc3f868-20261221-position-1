import ctypes, json, math, os, struct, sys
import numpy as np, torch, zstandard
from concurrent.futures import ThreadPoolExecutor
from safetensors.torch import save_file

Z = lambda b: zstandard.ZstdDecompressor().decompress(b)  # one per call: the object is not thread-safe
L = ctypes.CDLL("/build/q4.so" if os.path.exists("/build/q4.so") else os.environ["QSO"])
L.q_mem.restype = L.q8_mem.restype = L.q8x_mem.restype = ctypes.c_size_t
U8, I8, LG = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.c_long


def ptr(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


def levels(mm, r, o, i, e8=False, wide=False, x=False):
    g = lambda k: np.frombuffer(bytes(mm[r[k][0]:r[k][0] + r[k][1]]), np.uint8)
    nb = lambda k, n: np.stack([g(k) & 15, g(k) >> 4], 1).reshape(-1)[:n].astype(np.uint8)
    if x:  # e8x: classes one byte each, zstd
        rc, cc = (np.frombuffer(Z(bytes(mm[r[k][0]:r[k][0] + r[k][1]])), np.uint8)[:n].copy() for k, n in (("r", o), ("c", i)))
        assert len(rc) == o and len(cc) == i
    else:
        rc, cc = nb("r", o), nb("c", i)
    buf = np.frombuffer(bytes(mm[r["l"][0]:r["l"][0] + r["l"][1]]), np.uint8)
    out = np.empty((o, i), np.int16 if wide or x else np.int8)
    mem = ctypes.create_string_buffer(L.q8x_mem() if x else L.q8_mem() if e8 else L.q_mem())
    (L.q8x_dec if x else L.q8w_dec if wide else L.q8_dec if e8 else L.q_dec)(ptr(buf, ctypes.c_uint8), ctypes.c_size_t(len(buf)), ptr(out, ctypes.c_int16 if wide else ctypes.c_int8), LG(o), LG(i), ptr(rc, ctypes.c_uint8), ptr(cc, ctypes.c_uint8), mem)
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


def e8(mm, r, o, i, wide=False, x=False):
    """E8 points P = D / 2 (q8_dec; q8w_dec for the wide kind, q8x_dec for e8x), then the rd dequantisation."""
    z = bool(r.get("z"))
    t = torch.from_numpy(levels(mm, r, o, i, e8=True, wide=wide, x=x).astype(np.float32) * 0.5) * bf(mm, r["t"], z).float().unsqueeze(1)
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


def tensor0(mm, r):
    s, k = r["s"], r["k"]
    if k == "zero":
        return torch.zeros(s, dtype=torch.bfloat16)
    if k == "raw":
        return torch.from_numpy(np.frombuffer(Z(bytes(mm[r["o"][0]:r["o"][0] + r["o"][1]])), np.int16).copy()).view(torch.bfloat16).reshape(s)
    if k == "rd":
        return rd(mm, r, *s)
    if k == "e8":
        return e8(mm, r, *s)
    if k == "e8w":
        return e8(mm, r, *s, wide=True)
    if k == "e8x":
        return e8(mm, r, *s, x=True)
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


def main(art, out):
    names = [f for f in sorted(os.listdir(art)) if f.endswith(".qkf")]
    mm = np.memmap(os.path.join(art, names[-1]), np.uint8, mode="r")
    magic = bytes(mm[:4])
    hl = struct.unpack("<I", bytes(mm[4:8]))[0]
    h = json.loads(Z(bytes(mm[8:8 + hl])))
    if magic != b"QKF4" and (magic != b"QKF2" or any(r["k"] in ("e8x","e8mx") for r in h["t"])):
        raise ValueError("incompatible E8 codec")
    b = 8 + hl
    for r in h["t"]:
        for k in ("o", "l", "r", "c", "t", "q", "b", "h", "mu", "mag", "g"):
            if k in r:
                r[k] = [r[k][0] + b, r[k][1]]
    ties = {j: r["src"] for j, r in enumerate(h["t"]) if r["k"] == "tie"}  # tied head: a copy of the decoded embedding, 0 bytes
    n, todo = 0, sorted((j for j in range(len(h["t"])) if j not in ties), key=lambda j: -np.prod(h["t"][j]["s"] or [1]))
    with ThreadPoolExecutor(8) as ex:
        res = dict(zip(todo, ex.map(lambda j: tensor(mm, h["t"][j]), todo)))
    by_name = {h["t"][j]["n"]: j for j in todo}
    for j, src in ties.items():
        res[j] = res[by_name[src]].clone()
        assert list(res[j].shape) == list(h["t"][j]["s"]), (h["t"][j]["n"], src)
    shard, size = {}, 0
    for j, r in enumerate(h["t"]):
        x = res.pop(j)
        shard[r["n"]] = x.contiguous()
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
