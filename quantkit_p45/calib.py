"""Estimate a candidate's normalised loss r on the calibration rows, with the validator's loss convention.

validator/evaluation/quant_loss.py: per example, the mean of -log p(token_t | tokens_<t) over supervised positions
t >= 1 (labels != -100, position 0 never scored); the task loss is the flat mean over examples that have one.
We measure the bf16 input model and each candidate with the same HF engine, so r = candidate / reference cancels
most engine differences from the validator's vLLM scorer.
"""

import json
import math
import time
from pathlib import Path

import torch

IGNORE_INDEX = -100


def load_calibration(path: Path, max_examples: int | None = None, max_tokens: int | None = None) -> list[dict]:
    data = json.loads(Path(path).read_text())
    rows = [e for e in data["examples"] if any(l != IGNORE_INDEX for l in e["labels"][1:])]
    out, tokens = [], 0
    for e in rows:
        if max_examples is not None and len(out) >= max_examples:
            break
        if max_tokens is not None and tokens >= max_tokens:
            break
        out.append(e)
        tokens += len(e["input_ids"])
    return out


class CalibScorer:
    def __init__(self, model_dir: Path, examples: list[dict], device_map: str | dict = "auto"):
        from transformers import AutoModelForCausalLM

        self.examples = examples
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, device_map=device_map, trust_remote_code=False
        )
        self.model.eval()
        self.params = dict(self.model.named_parameters())
        self._saved: dict[str, torch.Tensor] = {}
        self.reference = self.loss()

    @torch.no_grad()
    def per_example(self) -> list[float]:
        dev = next(self.model.parameters()).device
        losses = []
        for e in self.examples:
            ids = torch.tensor([e["input_ids"]], device=dev)
            labels = torch.tensor(e["labels"], device=dev)
            logits = self.model(input_ids=ids).logits[0, :-1].float()
            target = ids[0, 1:]
            mask = labels[1:] != IGNORE_INDEX
            lp = torch.log_softmax(logits[mask], -1).gather(1, target[mask].unsqueeze(1)).squeeze(1)
            losses.append(float(-lp.mean()))
        return losses

    def loss(self) -> float:
        v = self.per_example()
        return sum(v) / len(v)

    def set_weight(self, name: str, w: torch.Tensor) -> bool:
        p = self.params.get(name)
        if p is None:
            return False
        if name not in self._saved:
            self._saved[name] = p.detach().to("cpu", copy=True)
        p.data.copy_(w.to(p.device, p.dtype))
        return True

    def restore(self) -> None:
        for name, w in self._saved.items():
            self.params[name].data.copy_(w.to(self.params[name].device))
        self._saved.clear()

    def ratio(self) -> float:
        return self.loss() / self.reference


def timed(fn, *a, **k):
    t = time.time()
    r = fn(*a, **k)
    return r, time.time() - t


def finite(x: float) -> bool:
    return isinstance(x, float) and math.isfinite(x)
