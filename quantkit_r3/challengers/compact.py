"""Repack vocabulary tensors in an isolated copy using the original task's QKF2 decoder.
No test data mounted. Only unseen tokens get a shared vector. All observed token rows stay identical.
"""

import json
import shutil
import struct
import time

import numpy as np
import torch
import zstandard
from transformers import AutoTokenizer

from decoder import decode
from quantkit_p45.data import supervised_examples
from quantkit_p45.ffq import FFWriter, bf16_bytes, planes


def compact(task, rows, filepath, out):
    name = task.model
    folder = out.parent
    z = zstandard.ZstdCompressor(level=16)
    uz = zstandard.ZstdDecompressor()
    mm = np.memmap(filepath, mode="r", dtype=np.uint8)
    assert bytes(mm[:4]) == b"QKF2"
    start = 8 + struct.unpack("<I", mm[4:8])[0]
    header = json.loads(uz.decompress(bytes(mm[8:start])))
    mm = mm[start:]
    t = time.monotonic()

    def seen_tokens(n):
        tok = AutoTokenizer.from_pretrained(task.model_dir, local_files_only=True)
        seen = np.zeros(n, dtype=bool)
        train = task.dataset_path
        ex = supervised_examples(train, task.dataset_type, tok, max_len=4096, seed=0)
        for x, y in ex:
            seen[x] = True
        for line in rows:
            seen[line["input_ids"]] = True
        seen[tok.all_special_ids] = True
        seen[:256] = True
        print("SEEN", name, len(ex), seen.sum(), n, flush=True)
        return seen

    kinds = {"o", "l", "r", "c", "t", "q", "b", "h", "mu", "mag", "g", "last_row"}
    seen = None

    def update(r):
        nonlocal seen
        o, i = r["s"]
        k = r["k"]
        assert "rot" not in r
        if k == "emb":

            def unpack(key):
                off, size = r[key]
                return np.unpackbits(
                    np.frombuffer(
                        uz.decompress(bytes(mm[off : off + size])), dtype=np.uint8
                    )
                )[:o].astype(bool)

            mask = unpack("b")
            kept = unpack("h")
            assert not (mask & kept).any()
            # Keep the existing seen bitmap, replacing the other sign vectors by the stored mean.
            print("SIGNS", name, r["n"], int(mask.sum()), int(kept.sum()), flush=True)
            return dict(
                r,
                h=z.compress(np.packbits(np.zeros(o, np.uint8)).tobytes()),
                mag=b"",
                g=b"",
            ), mask
        assert k == "e8x" and r["z"] == 1 and o % 8 == 0
        if seen is None:
            seen = seen_tokens(o)
        keep = seen.reshape(-1, 8).any(1).repeat(8)
        if keep.all():
            return r, keep
        codes = decode.levels(mm, r, o, i, e8=True, x=True)
        step = decode.bf(mm, r["t"], True)
        col = decode.bf(mm, r["q"], True)
        # Use the average of excluded rows, accumulated in bounded chunks.
        mu = torch.zeros(i, dtype=torch.float64)
        for j in range(0, o, 4096):
            a = slice(j, min(o, j + 4096))
            sub = ~keep[a]
            if sub.any():
                v = (torch.from_numpy(codes[a][sub]).float() * 0.5) * step[a][
                    sub, None
                ].float()
                mu.add_((v * col.float()).bfloat16().float().sum(0).double())
        mu /= int((~keep).sum())
        print(
            "STRIPES",
            name,
            r["n"],
            int(keep.sum()),
            o,
            round(time.monotonic() - t, 1),
            flush=True,
        )
        stream = FFWriter._code_e8(codes[keep])
        return dict(
            n=r["n"],
            s=r["s"],
            k="e8mx",
            z=1,
            b=z.compress(np.packbits(keep).tobytes()),
            mu=bf16_bytes(mu),
            q=r["q"],
            t=z.compress(planes(bf16_bytes(step[keep]))),
            **stream,
        ), keep

    records = []

    with (folder / "body.part").open("wb") as body:
        for orig in header["t"]:
            if orig["n"].endswith(("embed_tokens.weight", "lm_head.weight")) and orig[
                "k"
            ] in ("e8x", "emb"):
                rec, _keep = update(orig)

            else:
                rec = orig
            new = {}
            for field, value in rec.items():
                if field not in kinds:
                    new[field] = value
                    continue
                if isinstance(value, bytes):
                    p = value
                else:
                    off, size = value
                    p = memoryview(mm)[off : off + size]
                new[field] = [body.tell(), len(p)]
                body.write(p)
            records.append(new)
    head = z.compress(
        json.dumps(dict(header, t=records), separators=(",", ":")).encode()
    )

    with (folder / "body.part").open("rb") as body, out.open("wb") as f:
        f.write(b"QKF2" + struct.pack("<I", len(head)) + head)
        shutil.copyfileobj(body, f, 8 << 20)
    (folder / "body.part").unlink()
