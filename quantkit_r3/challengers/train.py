"""Full-weight end-to-end QAT rehearsal. Quantize every distinct matrix, including tied embeddings.
Use only the supervised training samples and the public calibration split, never hidden test rows.
"""

import json
import math
import random
import struct
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
import zstandard
from transformers import AutoTokenizer

from decoder.l241 import slices
from quantkit_p45.data import CalibrationIndex, supervised_examples
from quantkit_p45.heads import logits, transform
from quantkit_p45.sep import CalibBatches

from .projection import encode, fit, quant


def block_rows(i, d):
    return max(d, (12_000_000 // i // d) * d)


def round_bf(x):
    return x.bfloat16().float()


def blocks(n, width, d):
    step = block_rows(width, d)
    for a in range(0, n, step):
        yield slice(a, min(a + step, n))


def pad(x, d):
    k = (-x.shape[0]) % d
    return F.pad(x, (0, 0, 0, k)) if k else x


def target_for(name):
    if "embed_tokens" in name or "lm_head" in name:
        return 3.35
    if ".q_proj" in name or ".k_proj" in name:
        return 3.0
    return 2.48


class Layer:
    @torch.no_grad()
    def __init__(self, name, w, d):
        self.name = name
        self.w = w
        self.d = d
        o, i = w.shape
        assert i % 32 == 0
        self.n = o + (-o) % d
        self.i = i
        self.a = torch.zeros(self.n, device="cuda")
        b = torch.zeros(i, device="cuda")
        for s in blocks(o, i, d):
            u = w[s].float()
            a = round_bf(u.square().mean(1).sqrt().clamp_min(1.0e-7))
            self.a[s] = a
            b.add_((u / a[:, None]).square().sum(0))
        self.a[o:] = 1
        self.b = round_bf((b / o).clamp_min(1.0e-8).pow(0.25))
        # Sample complete output stripes; account for the exact padded shape.
        groups = torch.linspace(
            0, o // d - 1, min(o // d, 384 // d), device="cuda"
        ).long()
        js = torch.linspace(0, i - 1, min(i, 256), device="cuda").long()
        ix = (groups[:, None] * d + torch.arange(d, device="cuda")).flatten()
        x = w[ix[:, None], js].float() / self.a[ix, None] / self.b[js]
        target = (target_for(name) * w.numel() - 16 * (self.n + i)) / (self.n * i)
        _bpw, fac = fit(x, d, target)
        self.a = round_bf(self.a * fac)
        self.base_a = self.a.clone()
        self.base_b = self.b.clone()
        self.mom = [torch.zeros_like(t) for t in [self.a, self.a, self.b, self.b]]
        self.latent = torch.empty(self.n, i, device=w.device, dtype=torch.float16)
        self.maximum = torch.zeros((), device="cuda")
        for s in blocks(o, i, d):
            z = pad((w[s].float() / self.a[s][: s.stop - s.start, None]) / self.b, d)
            self.maximum = torch.maximum(self.maximum, z.abs().amax())
            self.latent[s.start : s.start + len(z)] = z
        self.logscale = [torch.zeros_like(self.a), torch.zeros_like(self.b)]
        self.render()
        w.requires_grad_(True)

    @torch.no_grad()
    def render(self):
        for s in blocks(self.n, self.i, self.d):
            z = self.latent[s].float()
            p = quant(z, self.d)
            length = min(s.stop, len(self.w)) - s.start
            self.w[s].copy_(
                ((p[:length].float() * 0.25) * self.a[s][:length, None]) * self.b
            )

    @torch.no_grad()
    def update(self, step, eta, lr):
        g = self.w.grad
        if g is None:
            raise RuntimeError(self.name + " missing grad")
        ra = torch.zeros_like(self.a)
        cb = torch.zeros_like(self.b)
        # A single float16 master per weight in lattice units. Use a scale-normalized
        # straight-through step, clipped at 2 row RMS. Adam on log channel scales.
        unit = 2**-0.5
        for s in blocks(len(self.w), self.i, self.d):
            u = g[s].float()
            part = u * self.w[s].float()
            ra[s] = part.sum(1)
            cb += part.sum(0)
            u.mul_(self.b)
            denom = u.square().mean(1, keepdim=True).sqrt_().clamp_min_(1.0e-18)
            u.div_(denom).clamp_(-2.0, 2.0)
            self.latent[s].add_(u, alpha=-eta * unit)
        self.w.grad = None
        for j, (base, t, v) in enumerate(
            ((self.base_a, self.a, ra), (self.base_b, self.b, cb))
        ):
            m, r = self.mom[2 * j : 2 * j + 2]
            m.lerp_(v, 0.1)
            r.mul_(0.98).addcmul_(v, v, value=0.02)
            shift = (
                m
                / (r.sqrt() + 1.0e-12)
                * (lr * math.sqrt(1 - 0.98**step) / (1 - 0.9**step))
            )
            self.logscale[j].sub_(shift).clamp_(-0.2, 0.2)
            t.copy_(round_bf(base * self.logscale[j].exp()))
        self.render()


@torch.no_grad()
def temperature(model, cal):
    # Equal example weight; cap positions per row only for the fast search.
    grid = [1.0] + [i / 100 for i in range(76, 141, 2) if i != 100]
    scale, cap = transform(model.config)
    loss = torch.zeros(len(grid), device="cuda")
    for b in cal.batches:
        h = model.model(
            input_ids=b["ids"], attention_mask=b["att"], use_cache=False
        ).last_hidden_state[:, :-1][b["pos"]]
        row = b["row"]
        start = torch.cumsum(b["npos"], dim=0) - b["npos"]
        n = torch.minimum(b["npos"], torch.full_like(b["npos"], 20))
        k = torch.arange(20, device=h.device)[None, :]
        ix = (start[:, None] + (k * b["npos"][:, None] // n[:, None]))[k < n[:, None]]
        idx = b["tgt"][ix, None]
        wt = 1.0 / n[row[ix]]
        for a in range(0, len(ix), 128):
            s = slice(a, a + 128)
            x = model.lm_head(h[ix[s]]).float() * scale
            for i, g in enumerate(grid):
                y = x * g
                if cap:
                    y = cap * torch.tanh(y / cap)
                cost = y.logsumexp(1) - y.gather(1, idx[s]).flatten()
                loss[i] += (cost * wt[s]).sum()
    return grid[int(loss.argmin())]


def vocab(key):
    return key.endswith(("embed_tokens.weight", "lm_head.weight"))


def training_data(task, path):
    tok = AutoTokenizer.from_pretrained(task.model_dir, local_files_only=True)
    train = json.loads(task.dataset_path.read_text())
    path.write_text(json.dumps(random.Random(2817).sample(train, min(700, len(train)))))
    exclude = CalibrationIndex(task.calibration_path, tok)

    def examples(tokens, length, seed):
        return supervised_examples(
            path,
            task.dataset_type,
            tok,
            max_tokens=tokens,
            max_len=length,
            seed=seed,
            exclude=exclude,
        )

    distinct = {}
    for x, y in examples(120000, 1024, 20261221):
        if any(v != -100 for v in y[1:]):
            distinct.setdefault(tuple(x), (x, y))
    if len(distinct) < 4:
        raise ValueError("need four independent training examples")
    ids = [v for x, _ in examples(1200000, 2048, 122056) for v in x]
    return list(distinct.values())[:4], ids


@torch.no_grad()
def coarsen(layer, original, ids):
    # Keep the most frequent 32% of stripes at full resolution. Estimate coarser
    # coordinates from the reference weights, preserving learned channel scales.
    hist = np.bincount(ids, minlength=layer.n).reshape(-1, 24).sum(1)
    rank = np.argsort(np.argsort(-hist, kind="stable"), kind="stable")
    use = torch.as_tensor(
        rank >= math.ceil(len(rank) * 0.32), device="cuda"
    ).repeat_interleave(24)
    layer.codes = torch.empty_like(layer.latent, dtype=torch.int16)
    for s in blocks(layer.n, layer.i, 24):
        v = pad(original[s].float(), 24)
        a = round_bf(layer.a[s] * 3.65)
        p = quant((v / layer.b) / a[:, None], 24)
        u = (p.float() * 0.25) * layer.b
        best = (v * u).sum(1) / u.square().sum(1).clamp_min_(1e-16)
        layer.a[s] = torch.where(
            use[s], round_bf(best.clamp(a * 0.6, a * 1.08)), layer.a[s]
        )
        q = torch.where(use[s, None], p, quant(layer.latent[s].float(), 24))
        layer.codes[s] = q
        k = len(v) if s.stop <= len(original) else len(original) - s.start
        layer.w[s].copy_((q[:k].float() * 0.25 * layer.a[s][:k, None]) * layer.b)


def bf(x):
    return x.detach().bfloat16().contiguous().view(torch.uint8).cpu().numpy().tobytes()


@torch.no_grad()
def pack(model, layers, path):
    records = []
    scales = bytearray()
    for key, w in model.named_parameters():
        entry = {"key": key, "shape": list(w.shape)}
        if key in layers:
            layer = layers[key]
            entry["padded"] = layer.n
            scales.extend(bf(layer.a))
            scales.extend(bf(layer.b))
        else:
            raw = bf(w)
            entry["bytes"] = len(raw)
            scales.extend(raw)
        records.append(entry)
    layout = json.dumps({"d": 24, "records": records}, separators=(",", ":")).encode()
    meta = zstandard.ZstdCompressor(level=7).compress(
        struct.pack("<I", len(layout)) + layout + scales
    )
    with path.open("wb") as dest, ThreadPoolExecutor(12) as pool:
        dest.write(struct.pack("<4sI", b"L241", len(meta)) + meta)
        queue = deque()

        def drain():
            data = queue.popleft().result()
            dest.write(struct.pack("<I", len(data)))
            dest.write(data)

        for layer in layers.values():
            for j, n in slices(layer.n, layer.i, 24):
                s = slice(j, j + n)
                q = (
                    layer.codes[s]
                    if hasattr(layer, "codes")
                    else quant(layer.latent[s].float(), 24)
                )
                queue.append(pool.submit(encode, q.cpu().numpy(), 24, True))
                if len(queue) >= 24:
                    drain()
        while queue:
            drain()


def train(task, model, fit_rows, path):
    examples, ids = training_data(task, path.parent / "sample.json")
    matrices = {k: w for k, w in model.named_parameters() if w.ndim == 2}
    originals = {k: w.detach().clone() for k, w in matrices.items() if vocab(k)}
    layers = {k: Layer(k, w, 24) for k, w in matrices.items()}
    if float(torch.stack([l.maximum for l in layers.values()]).max()) >= 8000:
        raise ValueError("coordinate overflow")
    for step, (x, y) in enumerate(examples, 1):
        pos = torch.tensor([j for j, v in enumerate(y[1:]) if v != -100], device="cuda")
        if len(pos) > 96:
            pos = pos[torch.linspace(0, len(pos) - 1, 96, device="cuda").long()]
        batch = torch.tensor([x], device="cuda")
        h = model.model(input_ids=batch, use_cache=False).last_hidden_state[0]
        loss = F.cross_entropy(logits(model, h[pos]), batch[0, pos + 1])
        loss.backward()
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss")
        for layer in reversed(layers.values()):
            layer.update(step, 0.0025, 0.0004)
        print("Leech24 QAT", step, float(loss.detach()), flush=True)
    model.requires_grad_(False)
    for key, w in originals.items():
        coarsen(layers[key], w, ids)
    factor = temperature(
        model, CalibBatches(fit_rows, "cuda", max_tokens=4096, chunk=256)
    )
    norm = model.model.norm.weight
    shift = float(model.config.model_type in ("gemma", "gemma2", "gemma3_text"))
    norm.copy_((norm.float() + shift) * factor - shift)
    print("Leech24 temperature", factor, flush=True)
    pack(model, layers, path)
