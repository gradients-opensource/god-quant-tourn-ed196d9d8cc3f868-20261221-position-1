"""Opt-in continuation of a clean F3 training stream into F4."""
from __future__ import annotations

from array import array
from dataclasses import dataclass
import hashlib
import os
import struct


def enabled() -> bool:
    return os.environ.get("PERAS_POLISH_STREAM_CONTINUE", "0") in ("1", "all")


def all_epochs() -> bool:
    return os.environ.get("PERAS_POLISH_STREAM_CONTINUE", "0") == "all"


@dataclass(frozen=True)
class StreamCursor:
    batches: int
    batch_tokens: int
    seed: int
    pool_fingerprint: str


def fingerprint(examples) -> str:
    digest = hashlib.sha256()
    for example in examples:
        digest.update(struct.pack("<QQ", len(example.input_ids), len(example.labels)))
        digest.update(array("q", example.input_ids).tobytes())
        digest.update(array("q", example.labels).tobytes())
    return digest.hexdigest()


def capture_cursor(examples, config, batches: int, clean: bool) -> StreamCursor | None:
    if not enabled() or not clean or batches <= 0 or not examples:
        return None
    if not _supported_offset(examples, config, batches):
        return None
    return StreamCursor(batches, config.batch_tokens, config.seed, fingerprint(examples))


def continuation_offset(cursor, examples, config, attempt: int = 0) -> int:
    if not enabled() or attempt != 0 or cursor is None or not examples:
        return 0
    if cursor.batch_tokens != config.batch_tokens or cursor.seed != config.seed or cursor.batches <= 0:
        return 0
    if cursor.pool_fingerprint != fingerprint(examples):
        return 0
    return cursor.batches if _supported_offset(examples, config, cursor.batches) else 0


def _supported_offset(examples, config, batches: int) -> bool:
    if all_epochs():
        return True
    from peras.data import batch_indices

    return batches < len(batch_indices(examples, config.batch_tokens, shuffle=True, seed=config.seed))
