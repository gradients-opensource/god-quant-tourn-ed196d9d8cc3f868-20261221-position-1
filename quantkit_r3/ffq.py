import json
import os
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import zstandard
from quantkit_r3.modelio import BaseModel, LM_HEAD, is_quantised_weight
from quantkit_r3.rc import classes, encode, encode8x, encode_tcq, lib
MAGIC = b'QKF2'
WORKERS = int(os.environ.get('SN56_ENC_WORKERS', '0')) or min(32, len(os.sched_getaffinity(0)))
GROUPED_LINEAR_BITS = (5, 6, 7, 8)
GROUPED_LINEAR_SIZES = (64, 128, 256)

def nibbles(a: np.ndarray) -> bytes:
    b = a if len(a) % 2 == 0 else np.append(a, 0).astype(np.uint8)
    return (b[0::2] | b[1::2] << 4).astype(np.uint8).tobytes()

def bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().tobytes()

def planes(b: bytes) -> bytes:
    a = np.frombuffer(b, np.uint8)
    return a[1::2].tobytes() + a[0::2].tobytes()


def bf16_exponent_planes(words: np.ndarray) -> bytes:
    exponent = ((words >> 7) & 255).astype(np.uint8)
    sign_mantissa = ((words & 127) | ((words >> 8) & 128)).astype(np.uint8)
    return exponent.tobytes() + sign_mantissa.tobytes()


def round_bf16_mantissa(words: np.ndarray, kept: int) -> np.ndarray:
    """Round finite BF16 words to nearest, ties to even; retain sign and special-value bits."""
    if type(kept) is not int or not 0 <= kept <= 7:
        raise ValueError('BF16 mantissa bits must be an integer from zero through seven')
    if kept == 7:
        return words
    shift = 7 - kept
    low_mask = (1 << shift) - 1
    midpoint = 1 << (shift - 1)
    magnitude = words & 0x7fff
    lower = magnitude >> shift
    tail = magnitude & low_mask
    rounded = lower + ((tail > midpoint) | ((tail == midpoint) & ((lower & 1) != 0)))
    # At the finite upper end choose the highest finite value on the reduced grid.
    finite = (np.minimum(rounded, 0x7f7f >> shift) << shift) | (words & 0x8000)
    return np.where(magnitude < 0x7f80, finite, words).astype('<u2', copy=False)

def grouped_bf16_components(tensor, bits, group_size, *, affine):
    """Quantize one matrix using the exact BF16 scales and offsets stored in a QKF frame."""
    if not tensor.numel() or tensor.shape[-1] % group_size:
        return None
    groups = tensor.to(dtype=torch.float32, copy=True).reshape(-1, group_size)
    bound = (1 << (bits - 1)) - 1
    minimum_code = -bound
    center = None
    if affine:
        minimum_code -= 1
        minimum, maximum = torch.aminmax(groups, dim=1)
        reciprocal_width = 1.0 / (bound - minimum_code)
        scale = maximum * reciprocal_width - minimum * reciprocal_width
        center = (minimum / 2 + maximum / 2 + scale / 2).to(torch.bfloat16)
        if not torch.isfinite(center).all():
            return None
        groups.sub_(center.float()[:, None])
    else:
        scale = groups.abs().amax(dim=1) / bound
    if not torch.isfinite(scale).all():
        return None
    scales = scale.clamp_min(torch.finfo(torch.float32).tiny).to(torch.bfloat16)
    codes = groups.div_(scales.float()[:, None]).round_().clamp_(minimum_code, bound).to(torch.int8)
    return codes, scales, center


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
    def _code_e8(D: np.ndarray, odd_abs: bool | None = None) -> dict:
        if odd_abs is None:
            odd_abs = os.environ.get('SN56_E8_ODD_ABS') == '1'
        r, c = classes(D)
        z = zstandard.ZstdCompressor(level=19)
        frames = {'r': z.compress(r.tobytes()), 'c': z.compress(c.tobytes())}
        mode = os.environ.get('SN56_E8_LAST_ROW')
        if mode not in ('1', 'compare'):
            return dict(l=encode8x(D, r, c, odd_abs=odd_abs), **frames)
        energies = np.abs(D).sum(axis=1).reshape(-1, 8)
        choices = (7 - np.argmax(energies[:, ::-1], axis=1)).astype(np.uint8)
        if (choices == 7).all():
            return dict(l=encode8x(D, r, c, odd_abs=odd_abs), **frames)
        starts = np.arange(len(choices)) * 8
        last, selected = starts + 7, starts + choices
        ordered = D.copy()
        ordered[last], ordered[selected] = D[selected], D[last]
        labels = r.copy()
        labels[last], labels[selected] = r[selected], r[last]
        candidate = encode8x(ordered, labels, c, odd_abs=odd_abs)
        choice_frame = z.compress(choices.tobytes())
        if mode == '1':
            return dict(l=candidate, **frames, last_row=choice_frame)
        original = encode8x(D, r, c, odd_abs=odd_abs)
        if len(candidate) + len(choice_frame) < len(original):
            return dict(l=candidate, **frames, last_row=choice_frame)
        return dict(l=original, **frames)

    @staticmethod
    def _code_e8_auto(D: np.ndarray) -> tuple[dict, dict]:
        """Select odd-magnitude coding on evenly spaced complete stripes."""
        stripes = D.shape[0] // 8
        count = min(stripes, max(4, min(16, stripes // 64)))
        sample = D
        if count < stripes:
            indices = np.linspace(0, stripes - 1, count, dtype=np.int64)
            sample = D.reshape(stripes, 8, D.shape[1])[indices].reshape(-1, D.shape[1])
        original = FFWriter._code_e8(sample, False)
        candidate = FFWriter._code_e8(sample, True)
        odd = sum(map(len, candidate.values())) < sum(map(len, original.values()))
        flags = {'odd_abs': 1} if odd else {}
        if sample is D:
            return (candidate if odd else original), flags
        return FFWriter._code_e8(D, odd), flags

    @staticmethod
    def _code_tcq(D: np.ndarray, seg: int) -> dict:
        r, c = classes(D)
        z = zstandard.ZstdCompressor(level=19)
        return {'l': encode_tcq(D, r, c, seg), 'r': z.compress(r.tobytes()), 'c': z.compress(c.tobytes())}

    def _drain(self, keep: int) -> None:
        while len(self.pending) > keep:
            fut, rec, step, extra = self.pending.pop(0)
            frames = fut.result()
            if isinstance(frames, tuple):
                frames, flags = frames
                rec.update(flags)
            rec.update({k: self.put(v) for k, v in frames.items()})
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
            from quantkit_r3.e8 import complete8
            D = complete8(D.cpu())
        D = D.to(torch.int16)
        rec = {'n': name, 's': shape, 'k': 'e8mx' if keep is not None else 'e8x', **extra_rec}
        if rot is not None:
            rec['rot'] = [int(rot[0]), int(rot[1])]
        if col is not None:
            rec['q'] = self.put(self.cz.compress(planes(bf16_bytes(col))))
        mode = os.environ.get('SN56_E8_ODD_ABS')
        codes = D.cpu().numpy()
        if mode == 'auto':
            future = self.pool.submit(self._code_e8_auto, codes)
        else:
            odd = mode == '1'
            if odd:
                rec['odd_abs'] = 1
            future = self.pool.submit(self._code_e8, codes, odd)
        self.rec.append(rec)
        self.pending.append((future, rec, bf16_bytes(step), {}))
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

    def add_bf16_exponent_planes(self, name: str, tensor: torch.Tensor, compressor, mantissa_bits: int = 7) -> None:
        """Encode BF16 bits using separate exponent and sign/mantissa planes."""
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f'{name}: BF16 planes mode does not cast input dtype {tensor.dtype}')
        words = np.frombuffer(bf16_bytes(tensor), dtype='<u2')
        words = round_bf16_mantissa(words, mantissa_bits)
        frame = compressor.compress(bf16_exponent_planes(words))
        kind = 'bf16_exp'
        embedding_or_head = name == LM_HEAD or name.endswith('.embed_tokens.weight')
        expand_linears = (os.environ.get('SN56_BF16_ANS_LINEARS') == '1'
                          and is_quantised_weight(name, list(tensor.shape)))
        if (os.environ.get('SN56_BF16_ANS') == '1' and mantissa_bits == 7 and tensor.ndim == 2
                and tensor.numel() > 0 and (embedding_or_head or expand_linears)):
            from decoder.bf16_ans import encode_bf16_matrix

            candidate = encode_bf16_matrix(words.reshape(tensor.shape), lib())
            if len(candidate) < len(frame):
                kind, frame = 'bf16_ans', candidate
        self.rec.append({'n': name, 's': list(tensor.shape), 'k': kind, 'o': self.put(frame)})

    def add_grouped_bf16(self, name: str, tensor: torch.Tensor, compressor, bits: int, group_size: int,
                         *, affine: bool = False, scale_planes: bool = False) -> None:
        """Store signed codes with BF16 scales and optional BF16 offsets."""
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f'{name}: grouped BF16 mode requires BF16 input')
        components = grouped_bf16_components(tensor.cpu(), bits, group_size, affine=affine)
        if components is None:
            self.add_bf16_exponent_planes(name, tensor, compressor)
            return
        quantized, scales, center = components
        codes = quantized.numpy().tobytes()
        offsets = bf16_bytes(center) if center is not None else b''
        scale_bytes = bf16_bytes(scales)
        if scale_planes:
            scale_bytes = bf16_exponent_planes(np.frombuffer(scale_bytes, '<u2'))
        frame = compressor.compress(codes + scale_bytes + offsets)
        code_ans = False
        if affine and scale_planes and os.environ.get('SN56_AFFINE_ANS') == '1':
            from decoder.affine_ans import encode_affine_codes

            candidate = encode_affine_codes(codes, scale_bytes, offsets, group_size, bits, lib())
            if len(candidate) < len(frame):
                frame, code_ans = candidate, True
        kind = 'bf16_group_affine' if affine else 'bf16_group'
        record = {'n': name, 's': list(tensor.shape), 'k': kind, 'o': self.put(frame),
                  'group_size': group_size, 'bits': bits}
        if scale_planes:
            record['scale_planes'] = True
        if code_ans:
            record['code_ans'] = True
        self.rec.append(record)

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
from quantkit_r3.timeline import tagged as _tagged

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
    from quantkit_r3.modelio import is_embedding
    names = [n for n in base.names if len(base.shape(n)) == 2 and n.endswith('.weight') and (not is_embedding(n)) and (n != LM_HEAD)]
    return write(path, base, LazyTensors(base, names, alpha, dev))


@_tagged('publish')
def write_bf16_planes(path: Path, base: BaseModel, *, linear_mantissa_bits: int = 7,
                      linear_group_quant: tuple[int, int] | None = None, linear_group_affine: bool = False,
                      linear_group_scale_planes: bool = False) -> int:
    """Preserve all stored tensors, with optional rounding on eligible linear matrices."""
    if type(linear_mantissa_bits) is not int or not 0 <= linear_mantissa_bits <= 7:
        raise ValueError('linear_mantissa_bits must be an integer from zero through seven')
    if linear_group_quant is not None:
        bits, group_size = linear_group_quant
        if linear_mantissa_bits != 7 or bits not in GROUPED_LINEAR_BITS or group_size not in GROUPED_LINEAR_SIZES:
            raise ValueError('grouped BF16 requires 5–8 bits, group size 64/128/256 and no mantissa rounding')
    elif linear_group_affine:
        raise ValueError('affine BF16 requires grouped quantization')
    elif linear_group_scale_planes:
        raise ValueError('BF16 scale planes require grouped quantization')
    writer = FFWriter(path, workers=1)
    compressor = zstandard.ZstdCompressor(level=1, threads=2)
    try:
        for name in base.names:
            linear = is_quantised_weight(name, base.shape(name))
            tensor = base.get(name)
            if linear and linear_group_quant is not None:
                writer.add_grouped_bf16(name, tensor, compressor, *linear_group_quant,
                                        affine=linear_group_affine, scale_planes=linear_group_scale_planes)
            else:
                mantissa_bits = linear_mantissa_bits if linear else 7
                writer.add_bf16_exponent_planes(name, tensor, compressor, mantissa_bits)
        return writer.close()
    except BaseException:
        writer.pool.shutdown(wait=True, cancel_futures=True)
        writer.f.close()
        writer.blob.unlink(missing_ok=True)
        writer.path.with_suffix('.tmp').unlink(missing_ok=True)
        raise


def write_lossless_bf16(path: Path, base: BaseModel) -> int:
    """Encode every stored tensor, including a physically present head on a tied model, unchanged."""
    return write_bf16_planes(path, base)
