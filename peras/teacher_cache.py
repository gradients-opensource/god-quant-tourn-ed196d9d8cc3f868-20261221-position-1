"""Optional bounded CPU teacher hidden states for right-padded fixed-track training batches.

Default off (PERAS_TEACHER_CACHE_GB=0). Payloads own their storage; capacity counts stored tensor bytes,
not process RSS. This is a building block for reusing frozen teacher targets, not a parallel-student runner.
PERAS_TEACHER_CACHE_PARTIAL=1 optionally forwards only missing rows. It preserves frame width but changes
the teacher's batch size; cross-batch GPU numerical and quality effects still require measured validation.
"""
from collections import OrderedDict
import hashlib
import json
import math
import os
import struct

import torch

ATTRIBUTE = '_peras_teacher_hidden_cache'


def limit_bytes():
    try:
        gb = float(os.environ.get('PERAS_TEACHER_CACHE_GB', '0'))
        return int(gb * 2**30) if math.isfinite(gb) and gb > 0 else 0
    except (ValueError, OverflowError):
        return 0


def row_key(ids):
    return hashlib.sha256(struct.pack(f'<{len(ids)}q', *ids)).digest()


class TeacherBatch(tuple):
    """The existing three-tensor batch, with immutable CPU row keys/lengths from its collator."""
    def __new__(cls, batch, rows):
        obj = super().__new__(cls, batch)
        if len(obj) != 3 or len(rows) != batch[0].shape[0]:
            raise ValueError('TeacherBatch metadata does not match the batch')
        obj.teacher_rows = tuple(rows)
        return obj


class TeacherHiddenCache:
    def __init__(self, max_bytes):
        self.max_bytes = max(0, int(max_bytes))
        self.values = OrderedDict()
        self.bytes = self.hits = self.misses = self.forwards = self.evictions = self.invalidations = self.reused_batches = 0
        self.partial_batches = self.forward_rows = self.forward_padded_tokens = 0
        self.width = self.dtype = self.signature = None

    def clear(self):
        self.values.clear()
        self.bytes = 0
        self.width = self.dtype = None

    def bind(self, signature):
        if self.signature is not None and self.signature != signature:
            self.clear()
            self.invalidations += 1
        self.signature = signature

    def get(self, rows, frame_width, device):
        if any(length < 0 or length > frame_width for _, length in rows):
            raise ValueError('Invalid teacher-cache row length')
        found = [self.values.get(key) if length else None for key, length in rows]
        missing = [i for i, ((_, length), value) in enumerate(zip(rows, found))
                   if length and (value is None or value.shape[0] != length)]
        self.hits += sum(length > 0 for _, length in rows) - len(missing)
        self.misses += len(missing)
        if missing or self.width is None or not self.max_bytes:
            return None
        # Make a new padded tensor: callers cannot mutate cache entries via the returned storage.
        output = torch.zeros(len(rows), frame_width, self.width, dtype=self.dtype)
        for i, ((key, length), value) in enumerate(zip(rows, found)):
            if length:
                output[i, :length].copy_(value)
                self.values.move_to_end(key)
        result = output.to(device)
        self.reused_batches += 1
        return result

    def put(self, rows, hidden):
        if hidden.ndim != 3 or len(rows) != hidden.shape[0]:
            raise ValueError('Teacher hidden shape does not match row metadata')
        if any(length < 0 or length > hidden.shape[1] for _, length in rows):
            raise ValueError('Invalid teacher-cache row length')
        if not self.max_bytes:
            return
        if self.width is not None and (self.width != hidden.shape[2] or self.dtype != hidden.dtype):
            self.clear()
        self.width, self.dtype = hidden.shape[2], hidden.dtype
        cpu = hidden.detach().to('cpu')
        for i, (key, length) in enumerate(rows):
            if not length:
                continue
            old = self.values.pop(key, None)
            if old is not None:
                self.bytes -= old.numel() * old.element_size()
            size = length * self.width * hidden.element_size()
            if size > self.max_bytes:
                continue
            while self.values and self.bytes + size > self.max_bytes:
                _, old = self.values.popitem(last=False)
                self.bytes -= old.numel() * old.element_size()
                self.evictions += 1
            # A view would retain the entire batch after eviction and defeat the payload limit.
            value = cpu[i, :length].clone(memory_format=torch.contiguous_format)
            self.values[key] = value
            self.bytes += size

    def get_partial(self, rows, frame_width, device):
        """Own a padded output for cached rows and identify missing rows; preserve the original frame width."""
        if any(length < 0 or length > frame_width for _, length in rows):
            raise ValueError('Invalid teacher-cache row length')
        found = [self.values.get(key) if length else None for key, length in rows]
        missing = [i for i, ((_, length), value) in enumerate(zip(rows, found))
                   if length and (value is None or value.shape[0] != length)]
        hits = sum(length > 0 for _, length in rows) - len(missing)
        self.hits += hits
        self.misses += len(missing)
        if not self.max_bytes or self.width is None or (not hits and missing):
            return None, missing
        output = torch.zeros(len(rows), frame_width, self.width, dtype=self.dtype)
        for i, ((key, length), value) in enumerate(zip(rows, found)):
            if length and i not in missing:
                output[i, :length].copy_(value)
                self.values.move_to_end(key)
        if missing:
            self.partial_batches += 1
        else:
            self.reused_batches += 1
        return output.to(device), missing

    def summary(self):
        return dict(hits=self.hits, misses=self.misses, forwards=self.forwards, bytes=self.bytes,
                    capacity=self.max_bytes, entries=len(self.values), evictions=self.evictions,
                    invalidations=self.invalidations, reused_batches=self.reused_batches,
                    partial_batches=self.partial_batches, forward_rows=self.forward_rows,
                    forward_padded_tokens=self.forward_padded_tokens)


def _static_rope(config):
    def kinds(value):
        if not isinstance(value, dict):
            return False
        return all(v == 'default' if k in ('type', 'rope_type') else kinds(v) if isinstance(v, dict) else True
                   for k, v in value.items())
    for key, value in config.items():
        if key in ('rope_parameters', 'rope_scaling') and value is not None and not kinds(value):
            return False
        if isinstance(value, dict) and not _static_rope(value):
            return False
    return True


def _signature(teacher):
    modules = list(teacher.modules())
    if any(m.training or m._forward_hooks or m._forward_pre_hooks or 'forward' in vars(m) for m in modules):
        return None
    params = list(teacher.parameters())
    if any(p.requires_grad for p in params):
        return None
    cfg = teacher.config.to_dict()
    if not _static_rope(cfg):
        return None  # context-dependent position encodings need a separate cache key/validation
    tensors = params + list(teacher.buffers())
    device_type = params[0].device.type
    execution = (torch.is_autocast_enabled(device_type), str(torch.get_autocast_dtype(device_type)),
                 torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled(),
                 getattr(teacher.config, '_attn_implementation', None))
    return (tuple((id(t), t._version, str(t.device), str(t.dtype), tuple(t.shape)) for t in tensors),
            json.dumps(cfg, sort_keys=True, default=str),
            tuple(id(type(m).forward) for m in modules), execution)


def teacher_logits_cached(teacher, batch):
    """Full teacher logits from cached valid-row hidden states, or None to keep the original forward path.

    The caller supplies the existing no_grad/autocast context. Static, frozen, proven model definitions only;
    padding logits may differ, but the fixed loss excludes those positions. Cross-batch GPU rounding is unproven.
    """
    capacity = limit_bytes()
    rows = getattr(batch, 'teacher_rows', None)
    if not capacity or rows is None:
        return None
    from peras.scoring import output_head
    head = output_head(teacher, enabled=True)
    if head is None:
        return None
    try:
        signature = _signature(teacher)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        signature = None
    if signature is None:
        old = vars(teacher).get(ATTRIBUTE)
        if old is not None:
            if old.signature is not None:
                old.invalidations += 1
            old.clear()
            old.signature = None
        return None
    cache = vars(teacher).get(ATTRIBUTE)
    if cache is None or cache.max_bytes != capacity:
        cache = TeacherHiddenCache(capacity)
        setattr(teacher, ATTRIBUTE, cache)
    cache.bind(signature)
    ids, _, mask = batch
    device = next(teacher.parameters()).device
    partial = os.environ.get('PERAS_TEACHER_CACHE_PARTIAL', '0') == '1'
    if partial:
        hidden, missing = cache.get_partial(rows, ids.shape[1], device)
    else:
        hidden, missing = cache.get(rows, ids.shape[1], device), []
    if hidden is None:
        hidden = head.hidden(ids.to(device), None if mask is None else mask.to(device))
        cache.forwards += 1
        cache.forward_rows += len(rows)
        cache.forward_padded_tokens += len(rows) * ids.shape[1]
        cache.put(rows, hidden)
    elif missing:
        select = torch.tensor(missing, dtype=torch.long, device=ids.device)
        fresh = head.hidden(ids.index_select(0, select).to(device),
                            None if mask is None else mask.index_select(0, select).to(device))
        cache.forwards += 1
        cache.forward_rows += len(missing)
        cache.forward_padded_tokens += len(missing) * ids.shape[1]
        hidden.index_copy_(0, select.to(device), fresh)
        cache.put([rows[i] for i in missing], fresh)
    return head.logits(hidden)
