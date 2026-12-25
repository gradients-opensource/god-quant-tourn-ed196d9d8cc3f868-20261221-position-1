"""Read the input model's safetensors shards tensor by tensor, and its config."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

EMBEDDING_MARKERS = ("embed_tokens",)
LM_HEAD = "lm_head.weight"


class BaseModel:
    def __init__(self, model_dir: Path):
        self.dir = Path(model_dir)
        self.config = json.loads((self.dir / "config.json").read_text())
        self._where: dict[str, Path] = {}
        self._shapes: dict[str, list[int]] = {}
        self._dtypes: dict[str, str] = {}
        files = sorted(self.dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors in {self.dir}")
        for f in files:
            with safe_open(f, "pt") as h:
                for name in h.keys():
                    sl = h.get_slice(name)
                    self._where[name] = f
                    self._shapes[name] = list(sl.get_shape())
                    self._dtypes[name] = sl.get_dtype()
        self._handles: dict[Path, object] = {}

    @property
    def names(self) -> list[str]:
        return list(self._where)

    def shape(self, name: str) -> list[int]:
        return self._shapes[name]

    def get(self, name: str) -> torch.Tensor:
        f = self._where[name]
        h = self._handles.get(f)
        if h is None:
            h = safe_open(f, "pt")
            self._handles[f] = h
        return h.get_tensor(name)

    @property
    def tied(self) -> bool:
        tied = self.config.get("tie_word_embeddings")
        if tied is None:
            tied = LM_HEAD not in self._where
        return bool(tied)

    def n_params(self) -> int:
        n = 0
        for s in self._shapes.values():
            p = 1
            for d in s:
                p *= d
            n += p
        return n

    def bf16_bytes(self) -> int:
        return 2 * self.n_params()


def is_embedding(name: str) -> bool:
    return any(m in name for m in EMBEDDING_MARKERS)


def is_quantised_weight(name: str, shape: list[int]) -> bool:
    """The validator's rule (quant_structure._is_quantised_weight): every 2-D *.weight except embeddings and lm_head."""
    return len(shape) == 2 and name.endswith(".weight") and not is_embedding(name) and name != LM_HEAD
