"""Which unused vocabulary rows are worth any bytes: scripts the task's data barely touches are dropped entirely."""

import collections
import unicodedata

import torch


def script_of(s: str) -> str:
    c = collections.Counter()
    for ch in s:
        if ch.isspace() or ch in "0123456789":
            c["num"] += 1
            continue
        try:
            n = unicodedata.name(ch)
        except ValueError:
            n = "?"
        w = n.split(" ")[0]
        c["latin" if w == "LATIN" else "hangul" if "HANGUL" in n else "cjk" if w in ("CJK", "HIRAGANA", "KATAKANA") else "cyrillic" if w == "CYRILLIC"
          else "arabic" if w == "ARABIC" else "symbol" if not ch.isalpha() else "other:" + w] += 1
    return c.most_common(1)[0][0] if c else "empty"


def keep_mask(tokenizer, seen: torch.Tensor, min_share: float = 0.05) -> torch.Tensor:
    """True for tokens whose script class is used by the task (share of its tokens seen in training >= min_share)."""
    v = seen.numel()
    strings = [tokenizer.convert_tokens_to_string([t]) if t is not None else "" for t in tokenizer.convert_ids_to_tokens(list(range(min(v, len(tokenizer)))))]
    strings += [""] * (v - len(strings))
    cls = [script_of(s) for s in strings]
    tot, hit = collections.Counter(cls), collections.Counter()
    for c, s in zip(cls, seen.tolist()):
        hit[c] += s
    ok = {c for c in tot if hit[c] / tot[c] >= min_share}
    return torch.tensor([c in ok for c in cls], dtype=torch.bool)
