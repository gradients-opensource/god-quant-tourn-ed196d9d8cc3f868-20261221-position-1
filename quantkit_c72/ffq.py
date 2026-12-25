"""QKF4: the freeform file for trained levels. Records in the base model's tensor order:
  raw  bf16 bytes, zstd               zero  nothing (an inert tied lm_head)
  rd   levels l [o, i] (range coded by decoder/q4.c), one bf16 step per row and optionally one per column: w = (l * step * col).to(bf16)
  emb  a vocabulary table: seen-row bitmap, rd levels + steps for seen rows, mean + sign * magnitude for the others
  e8   E8 lattice points P [o, i] (quantkit_c72.e8): D = 2 P in the coder's E8 mode (l, r, c), steps as rd:
       w = ((P * step) * col).to(bf16)
  e8w  as e8, D int16 (q8w); e8x as e8, D int16 in the counting-model E8 mode (q8x), the one the writer makes
  e8mx (L5) only the rows in the bitmap "b" coded, as e8x (their D and row steps); the others decode to the bf16 row "mu"
       (e8m / e8mw: the same over e8 / e8w, written by the dev flow only; the decoder reads all three). "rot" (L2, dev
       only): the decoder applies the inverse block-Hadamard rotation to the decoded tensor
Row and column classes (contexts of the coder) are 4 bits each, packed two per byte; in e8x records one byte each,
zstd (their entropy is ~2.6 bits). Records with "z": 1 keep their
steps t and column steps q as zstd(byte planes of the bf16 values) (ffq.planes). Offsets are relative to the blob
section. decoder/q4.py mirrors dequant_rd / dequant_emb exactly."""

import json
import os
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import zstandard

from quantkit_c72.modelio import LM_HEAD
from quantkit_c72.modelio import BaseModel
from quantkit_c72.modelio import is_embedding
from quantkit_c72.rc import classes, encode, encode8x, lib

MAGIC = b"QKF4"
WORKERS = min(16, len(os.sched_getaffinity(0)))


def nibbles(a: np.ndarray) -> bytes:
    b = a if len(a) % 2 == 0 else np.append(a, 0).astype(np.uint8)
    return (b[0::2] | (b[1::2] << 4)).astype(np.uint8).tobytes()


def bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().tobytes()


def planes(b: bytes) -> bytes:
    """bf16 bytes as two planes (all high bytes, then all low bytes): steps share exponents, so zstd then halves them."""
    a = np.frombuffer(b, np.uint8)
    return a[1::2].tobytes() + a[0::2].tobytes()


class FFWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        lib()  # compile the coder before threads use it
        self.blob = self.path.with_suffix(".blob.tmp")
        self.f = open(self.blob, "wb")
        self.off, self.rec = 0, []
        self.cz = zstandard.ZstdCompressor(level=19)  # main thread only (compressor objects are not thread-safe)
        self.pool, self.pending = ThreadPoolExecutor(WORKERS), []
        self.fast = zstandard.ZstdCompressor(level=3, threads=-1)  # large raw tensors: level 19 costs minutes for under 2%

    def put(self, data: bytes) -> list[int]:
        self.f.write(data)
        ref = [self.off, len(data)]
        self.off += len(data)
        return ref

    @staticmethod
    def _code(levels: np.ndarray, pre: str = "") -> dict:
        r, c = classes(levels)
        return {pre + "l": encode(levels, r, c), pre + "r": nibbles(r), pre + "c": nibbles(c)}

    @staticmethod
    def _code_e8(D: np.ndarray) -> dict:
        r, c = classes(D)
        z = zstandard.ZstdCompressor(level=19)  # one per call: worker threads
        return {"l": encode8x(D, r, c), "r": z.compress(r.tobytes()), "c": z.compress(c.tobytes())}

    def _drain(self, keep: int) -> None:
        """Write finished tensors in submission order until at most `keep` are in flight."""
        while len(self.pending) > keep:
            fut, rec, step, extra = self.pending.pop(0)
            rec.update({k: self.put(v) for k, v in fut.result().items()})
            rec["t"] = self.put(self.cz.compress(planes(step)))
            rec["z"] = 1  # t and q are zstd(byte planes(bf16))
            rec.update({k: self.put(v) for k, v in extra.items()})

    def rd(self, rec: dict, levels: np.ndarray, step: torch.Tensor, **extra: bytes) -> None:
        """Codes the levels in a worker thread; rec gets its references when the result is written."""
        self.rec.append(rec)
        self.pending.append((self.pool.submit(self._code, levels), rec, bf16_bytes(step), extra))
        self._drain(2 * WORKERS)

    def add_e8(self, name, P: torch.Tensor, step: torch.Tensor, col: torch.Tensor | None = None, D: torch.Tensor | None = None,
               keep: torch.Tensor | None = None, fill: torch.Tensor | None = None, rot=None):
        """E8 points P (or D = 2P directly): kind "e8x" (int16 D, q8x, any width). keep (bool [rows], a multiple of 8
        kept) + fill (bf16 [cols]): kind "e8mx": only the kept rows are coded (their D and row steps, as e8x), the others
        decode to `fill` (L5: tokens absent from the task's data). rot (seed, block): the decoder applies R^T (L2)."""
        if D is None:
            D = torch.round(P.float() * 2)
        if float(D.abs().max()) > 32767:
            raise ValueError(f"{name}: |2P| beyond int16")
        shape = list(D.shape)
        extra_rec = {}
        if keep is not None:
            keep = keep.bool().cpu()
            assert keep.numel() == shape[0] and fill is not None and fill.numel() == shape[1], "keep [rows] and fill [cols]"
            assert int(keep.sum()) % 8 == 0 and int(keep.sum()) > 0, "kept rows must be a non-zero multiple of 8 (E8 stripes)"
            D, step = D.cpu()[keep], step.cpu()[keep]
            st = D.long().reshape(-1, 8, D.shape[1])  # the kept rows must form E8 stripes of their own
            odd = st % 2 != 0
            assert bool((odd.all(1) | (~odd).all(1)).all()) and bool(((st.sum(1) // 2) % 2 == 0).all()), "kept rows are not E8 stripes"
            extra_rec = {"b": self.put(self.cz.compress(np.packbits(keep.numpy()).tobytes())),
                         "mu": self.put(bf16_bytes(fill.to(torch.bfloat16).reshape(-1)))}
        D = D.to(torch.int16)
        rec = {"n": name, "s": shape, "k": "e8mx" if keep is not None else "e8x", **extra_rec}
        if rot is not None:
            rec["rot"] = [int(rot[0]), int(rot[1])]
        if col is not None:
            rec["q"] = self.put(self.cz.compress(planes(bf16_bytes(col))))
        self.rec.append(rec)
        self.pending.append((self.pool.submit(self._code_e8, D.cpu().numpy()), rec, bf16_bytes(step), {}))
        self._drain(2 * WORKERS)

    def add_raw(self, name, t):
        self.rec.append({"n": name, "s": list(t.shape), "k": "raw", "o": self.put((self.cz if t.numel() < 1_000_000 else self.fast).compress(bf16_bytes(t)))})

    def add_zero(self, name, shape):
        self.rec.append({"n": name, "s": list(shape), "k": "zero"})

    def add_tie(self, name, shape, src):
        """0 bytes: the decoder writes a copy of the decoded tensor `src` (a tied base's stored lm_head = its embedding)."""
        self.rec.append({"n": name, "s": list(shape), "k": "tie", "src": src})

    def add_rd(self, name, levels: np.ndarray, step: torch.Tensor, col: torch.Tensor | None = None):
        self.rd({"n": name, "s": list(levels.shape), "k": "rd"}, levels, step, **({} if col is None else {"q": self.cz.compress(planes(bf16_bytes(col)))}))

    def add_emb(self, name, vocab, dim, seen: np.ndarray, kept: np.ndarray, levels, step, mu, mag, signs: np.ndarray):
        rec = {"n": name, "s": [vocab, dim], "k": "emb", "b": self.put(self.cz.compress(np.packbits(seen).tobytes())), "h": self.put(self.cz.compress(np.packbits(kept).tobytes())),
               "mu": self.put(bf16_bytes(mu)), "mag": self.put(bf16_bytes(mag)), "g": self.put(np.packbits(signs.reshape(-1)).tobytes())}
        self.rd(rec, levels, step)

    def close(self) -> int:
        self._drain(0)
        self.pool.shutdown()
        self.f.close()
        head = self.cz.compress(json.dumps({"v": 4, "t": self.rec}, separators=(",", ":")).encode())
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "wb") as out:
            out.write(MAGIC + struct.pack("<I", len(head)) + head)
            with open(self.blob, "rb") as src:
                shutil.copyfileobj(src, out, 64 << 20)
        os.remove(self.blob)
        os.replace(tmp, self.path)
        os.chmod(self.path, 0o644)
        return self.path.stat().st_size


from quantkit_c72.timeline import tagged as _tagged  # noqa: E402


def tied_src(base) -> str:
    """The embedding a tied base's lm_head aliases."""
    names = [n for n in base.names if is_embedding(n)]
    if len(names) != 1:
        raise ValueError(f"tied base with {len(names)} embeddings: {names}")
    return names[0]


@_tagged("publish")
def write(path: Path, base: BaseModel, linears, tables: dict | None = None, extra: dict | None = None) -> int:
    """linears: {name: RDLinear}; tables: {name: RDEmbedding}; extra: trained values for other tensors."""
    tables = tables or {}
    extra = extra or {}
    w = FFWriter(path)
    for name in base.names:
        shape = base.shape(name)
        if name == LM_HEAD and base.tied:
            # A tied base may store a redundant lm_head.weight (pR, the 11-30 Llama-3.2-1B winner). The validator needs the
            # decoded names to equal the base's (p9_pR without it: "missing ['lm_head.weight']" -> rejected), and vLLM 0.31's
            # LlamaForCausalLM loads a stored head INTO the tied embedding (no lm_head skip), so the old zero head scored
            # loss 11.7618 = ln(128256) on p6_pR. Tied: the head is a 0-byte copy of the decoded embedding.
            w.add_tie(name, shape, tied_src(base))
        elif name in tables:
            table = tables[name]
            sb = table.step.to(torch.bfloat16).float().unsqueeze(1)
            lv = (table.latent / sb).round().clamp(-table.k, table.k).to(torch.int8).detach().cpu().numpy()
            signs = (table.base[table._un].float() - table.mu.float() >= 0).cpu().numpy()
            w.add_emb(name, table.vocab, table.dim, table.seen.cpu().numpy(), table.kept.cpu().numpy(), lv, table.step.detach(), table.mu, table.mag, signs)
        elif name in linears:
            q = linears[name]
            if getattr(q, "lattice", None) == "e8":
                w.add_e8(name, q.points().cpu(), q.scale.detach().reshape(-1), q.col)
            else:
                w.add_rd(name, q.levels().cpu().numpy(), q.scale.detach().reshape(-1), q.col)
        else:
            w.add_raw(name, extra.get(name, base.get(name)).to(torch.bfloat16))
    return w.close()


class _Lazy:
    """Levels of one untrained tensor (uniform step = alpha x row rms), made on demand so nothing is held in memory."""

    def __init__(self, w: torch.Tensor, alpha: float, dev: str, k: int = 63):  # 20 clipped outliers: r 1.29 instead of 1.01
        self.w, self.alpha, self.dev, self.k, self.col = w, alpha, dev, k, None

    @property
    def scale(self):
        w = self.w.to(self.dev).float()
        return (w.pow(2).mean(1).sqrt() * self.alpha).to(torch.bfloat16).float().clamp_min(1e-8).unsqueeze(1)

    def levels(self):
        w = self.w.to(self.dev).float()
        return (w / self.scale).round().clamp(-self.k, self.k).to(torch.int8)


class LazyTensors(dict):
    def __init__(self, base, names, alpha, dev):
        super().__init__({n: None for n in names})
        self.base, self.alpha, self.dev = base, alpha, dev

    def __getitem__(self, n):
        return _Lazy(self.base.get(n), self.alpha, self.dev)


@_tagged("publish")
def write_fallback(path: Path, base: BaseModel, dev: str, alpha: float = 0.2) -> int:
    """A safe first output: fine uniform levels for every 2-D weight (rows with 20 levels either side), nothing trained."""
    from quantkit_c72.modelio import is_embedding

    names = [n for n in base.names if len(base.shape(n)) == 2 and n.endswith(".weight") and not is_embedding(n) and n != LM_HEAD]
    return write(path, base, LazyTensors(base, names, alpha, dev))
