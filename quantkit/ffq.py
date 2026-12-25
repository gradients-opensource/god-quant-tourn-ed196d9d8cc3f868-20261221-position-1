import json
import os
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import zstandard
from quantkit.modelio import LM_HEAD
from quantkit.modelio import BaseModel
from quantkit.rc import classes, encode, encode8x, encode_tcq, lib
MAGIC = b'QKF2'
WORKERS = int(os.environ.get('SN56_ENC_WORKERS', '0')) or min(32, len(os.sched_getaffinity(0)))

def nibbles(a: np.ndarray) -> bytes:
    b = a if len(a) % 2 == 0 else np.append(a, 0).astype(np.uint8)
    return (b[0::2] | b[1::2] << 4).astype(np.uint8).tobytes()

def bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().tobytes()

def planes(b: bytes) -> bytes:
    a = np.frombuffer(b, np.uint8)
    return a[1::2].tobytes() + a[0::2].tobytes()

class FFWriter:

    def __init__(self, path: Path, workers: int | None=None):
        self.path = Path(path)
        self.workers = workers or WORKERS
        lib()
        self.blob = self.path.with_suffix('.blob.tmp')
        self.f = open(self.blob, 'wb')
        self.off, self.rec = (0, [])
        self.cz = zstandard.ZstdCompressor(level=19)
        self.pool, self.pending = (ThreadPoolExecutor(self.workers), [])
        self.fast = zstandard.ZstdCompressor(level=3, threads=-1)

    def put(self, data: bytes) -> list[int]:
        self.f.write(data)
        ref = [self.off, len(data)]
        self.off += len(data)
        return ref

    @staticmethod
    def _code(levels: np.ndarray, pre: str='') -> dict:
        r, c = classes(levels)
        return {pre + 'l': encode(levels, r, c), pre + 'r': nibbles(r), pre + 'c': nibbles(c)}

    @staticmethod
    def _code_e8(D: np.ndarray) -> dict:
        r, c = classes(D)
        z = zstandard.ZstdCompressor(level=19)
        return {'l': encode8x(D, r, c), 'r': z.compress(r.tobytes()), 'c': z.compress(c.tobytes())}

    @staticmethod
    def _code_tcq(D: np.ndarray, seg: int) -> dict:
        r, c = classes(D)
        z = zstandard.ZstdCompressor(level=19)
        return {'l': encode_tcq(D, r, c, seg), 'r': z.compress(r.tobytes()), 'c': z.compress(c.tobytes())}

    def _drain(self, keep: int) -> None:
        while len(self.pending) > keep:
            fut, rec, step, extra = self.pending.pop(0)
            rec.update({k: self.put(v) for k, v in fut.result().items()})
            rec['t'] = self.put(self.cz.compress(planes(step)))
            rec['z'] = 1
            rec.update({k: self.put(v) for k, v in extra.items()})

    def rd(self, rec: dict, levels: np.ndarray, step: torch.Tensor, **extra: bytes) -> None:
        self.rec.append(rec)
        self.pending.append((self.pool.submit(self._code, levels), rec, bf16_bytes(step), extra))
        self._drain(2 * self.workers)

    def add_e8(self, name, P: torch.Tensor, step: torch.Tensor, col: torch.Tensor | None=None, D: torch.Tensor | None=None, keep: torch.Tensor | None=None, fill: torch.Tensor | None=None, rot=None):
        if D is None:
            D = torch.round(P.float() * 2)
        if float(D.abs().max()) > 32767:
            raise ValueError(f'{name}: |2P| beyond int16')
        shape = list(D.shape)
        extra_rec = {}
        if keep is not None:
            keep = keep.bool().cpu()
            assert keep.numel() == shape[0] and fill is not None and (fill.numel() == shape[1]), 'keep [rows] and fill [cols]'
            assert int(keep.sum()) % 8 == 0 and int(keep.sum()) > 0, 'kept rows must be a non-zero multiple of 8 (E8 stripes)'
            D, step = (D.cpu()[keep], step.cpu()[keep])
            st = D.long().reshape(-1, 8, D.shape[1])
            odd = st % 2 != 0
            assert bool((odd.all(1) | (~odd).all(1)).all()) and bool((st.sum(1) // 2 % 2 == 0).all()), 'kept rows are not E8 stripes'
            extra_rec = {'b': self.put(self.cz.compress(np.packbits(keep.numpy()).tobytes())), 'mu': self.put(bf16_bytes(fill.to(torch.bfloat16).reshape(-1)))}
        elif shape[0] % 8:
            from quantkit.e8 import complete8
            D = complete8(D.cpu())
        D = D.to(torch.int16)
        rec = {'n': name, 's': shape, 'k': 'e8mx' if keep is not None else 'e8x', **extra_rec}
        if rot is not None:
            rec['rot'] = [int(rot[0]), int(rot[1])]
        if col is not None:
            rec['q'] = self.put(self.cz.compress(planes(bf16_bytes(col))))
        self.rec.append(rec)
        self.pending.append((self.pool.submit(self._code_e8, D.cpu().numpy()), rec, bf16_bytes(step), {}))
        self._drain(2 * self.workers)

    def add_tcq(self, name, D: torch.Tensor, step: torch.Tensor, col: torch.Tensor | None, seg: int, rot=None):
        if float(D.abs().max()) > 32767:
            raise ValueError(f'{name}: |D| beyond int16')
        rec = {'n': name, 's': list(D.shape), 'k': 'tcq', 'sg': int(seg)}
        if rot is not None:
            rec['rot'] = [int(rot[0]), int(rot[1])]
        if col is not None:
            rec['q'] = self.put(self.cz.compress(planes(bf16_bytes(col))))
        self.rec.append(rec)
        self.pending.append((self.pool.submit(self._code_tcq, D.to(torch.int16).cpu().numpy(), int(seg)), rec, bf16_bytes(step), {}))
        self._drain(2 * self.workers)

    def add_raw(self, name, t):
        self.rec.append({'n': name, 's': list(t.shape), 'k': 'raw', 'o': self.put((self.cz if t.numel() < 1000000 else self.fast).compress(bf16_bytes(t)))})

    def add_zero(self, name, shape):
        self.rec.append({'n': name, 's': list(shape), 'k': 'zero'})

    def add_rd(self, name, levels: np.ndarray, step: torch.Tensor, col: torch.Tensor | None=None):
        self.rd({'n': name, 's': list(levels.shape), 'k': 'rd'}, levels, step, **{} if col is None else {'q': self.cz.compress(planes(bf16_bytes(col)))})

    def add_emb(self, name, vocab, dim, seen: np.ndarray, kept: np.ndarray, levels, step, mu, mag, signs: np.ndarray):
        rec = {'n': name, 's': [vocab, dim], 'k': 'emb', 'b': self.put(self.cz.compress(np.packbits(seen).tobytes())), 'h': self.put(self.cz.compress(np.packbits(kept).tobytes())), 'mu': self.put(bf16_bytes(mu)), 'mag': self.put(bf16_bytes(mag)), 'g': self.put(np.packbits(signs.reshape(-1)).tobytes())}
        self.rd(rec, levels, step)

    def close(self) -> int:
        self._drain(0)
        self.pool.shutdown()
        self.f.close()
        head = self.cz.compress(json.dumps({'v': 2, 't': self.rec}, separators=(',', ':')).encode())
        tmp = self.path.with_suffix('.tmp')
        with open(tmp, 'wb') as out:
            out.write(MAGIC + struct.pack('<I', len(head)) + head)
            with open(self.blob, 'rb') as src:
                shutil.copyfileobj(src, out, 64 << 20)
        os.remove(self.blob)
        os.replace(tmp, self.path)
        os.chmod(self.path, 420)
        return self.path.stat().st_size
from quantkit.timeline import tagged as _tagged

@_tagged('publish')
def write(path: Path, base: BaseModel, linears, tables: dict | None=None, extra: dict | None=None) -> int:
    tables = tables or {}
    extra = extra or {}
    w = FFWriter(path)
    for name in base.names:
        shape = base.shape(name)
        if name == LM_HEAD and base.tied:
            w.add_zero(name, shape)
        elif name in tables:
            table = tables[name]
            sb = table.step.to(torch.bfloat16).float().unsqueeze(1)
            lv = (table.latent / sb).round().clamp(-table.k, table.k).to(torch.int8).detach().cpu().numpy()
            signs = (table.base[table._un].float() - table.mu.float() >= 0).cpu().numpy()
            w.add_emb(name, table.vocab, table.dim, table.seen.cpu().numpy(), table.kept.cpu().numpy(), lv, table.step.detach(), table.mu, table.mag, signs)
        elif name in linears:
            q = linears[name]
            if getattr(q, 'lattice', None) == 'e8':
                w.add_e8(name, q.points().cpu(), q.scale.detach().reshape(-1), q.col)
            else:
                w.add_rd(name, q.levels().cpu().numpy(), q.scale.detach().reshape(-1), q.col)
        else:
            w.add_raw(name, extra.get(name, base.get(name)).to(torch.bfloat16))
    return w.close()

class _Lazy:

    def __init__(self, w: torch.Tensor, alpha: float, dev: str, k: int=63):
        self.w, self.alpha, self.dev, self.k, self.col = (w, alpha, dev, k, None)

    @property
    def scale(self):
        w = self.w.to(self.dev).float()
        s = torch.maximum(w.pow(2).mean(1).sqrt() * self.alpha, w.abs().amax(1) / self.k)
        s = s.to(torch.bfloat16).float()
        s = torch.where(s * self.k < w.abs().amax(1), s * (1 + 2 ** (-7)), s)
        return s.clamp_min(1e-08).unsqueeze(1)

    def levels(self):
        w = self.w.to(self.dev).float()
        return (w / self.scale).round().clamp(-self.k, self.k).to(torch.int8)

class LazyTensors(dict):

    def __init__(self, base, names, alpha, dev):
        super().__init__({n: None for n in names})
        self.base, self.alpha, self.dev = (base, alpha, dev)

    def __getitem__(self, n):
        return _Lazy(self.base.get(n), self.alpha, self.dev)

@_tagged('publish')
def write_fallback(path: Path, base: BaseModel, dev: str, alpha: float=0.2) -> int:
    from quantkit.modelio import is_embedding
    names = [n for n in base.names if len(base.shape(n)) == 2 and n.endswith('.weight') and (not is_embedding(n)) and (n != LM_HEAD)]
    return write(path, base, LazyTensors(base, names, alpha, dev))
