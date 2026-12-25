"""Measure portable grouped BF16 candidates on the task's calibration rows."""

from dataclasses import dataclass
import math
import statistics
import time

import torch

from quantkit_r3.calib import CalibScorer, load_calibration
from quantkit_r3.ffq import grouped_bf16_components
from quantkit_r3.modelio import is_quantised_weight
from quantkit_r3.sep import Target, Z_CAP, sq_excess


RECIPES = ((7, 128), (6, 64), (8, 64), (5, 64), (6, 128))
SCOUT_ROWS, SCOUT_TOKENS = 40, 12_288
TOTAL_ROWS, TOTAL_TOKENS = 192, 49_152


@dataclass(frozen=True)
class Candidate:
    bits: int
    group_size: int
    extra_nats: float
    standard_error: float
    estimated_bytes: float
    target: Target

    @property
    def sigma(self) -> float:
        return math.hypot(self.standard_error, min(0.001, self.target.cap * 0.1))

    def score(self, archive_bytes: float) -> float:
        if self.extra_nats + Z_CAP * self.sigma > self.target.cap or archive_bytes <= 0:
            return math.inf
        return math.log(archive_bytes) + self.target.curv * sq_excess(self.extra_nats - self.target.knee, self.sigma)

    def optimistic_score(self) -> float:
        """Use a lower loss bound to decide which uncertain results merit more GPU time."""
        lower = self.extra_nats - Z_CAP * self.sigma
        if lower > self.target.cap:
            return math.inf
        return math.log(self.estimated_bytes) + self.target.curv * max(0.0, lower - self.target.knee) ** 2


def _bounded_sample(rows, example_limit, token_limit):
    eligible = [row for row in rows if len(row['input_ids']) <= token_limit]
    count = min(len(eligible), example_limit)
    while count >= 8:
        sample = [eligible[(2 * index + 1) * len(eligible) // (2 * count)] for index in range(count)]
        if sum(len(row['input_ids']) for row in sample) <= token_limit:
            return sample
        count //= 2
    return []


def calibration_samples(path):
    rows = {}
    for row in load_calibration(path):
        rows.setdefault((tuple(row['input_ids']), tuple(row['labels'])), row)
    confirmation_pool = _bounded_sample(list(rows.values()), TOTAL_ROWS, TOTAL_TOKENS)
    scout = _bounded_sample(confirmation_pool, SCOUT_ROWS, SCOUT_TOKENS)
    scout_ids = {id(row) for row in scout}
    confirmation = [row for row in confirmation_pool if id(row) not in scout_ids]
    return scout, confirmation


def paired_candidate(bits, group_size, baseline, losses, estimated_bytes, task_target, *, provisional=False):
    differences = [current - original for original, current in zip(baseline, losses, strict=True)]
    if len(differences) < 2 or not all(map(math.isfinite, differences)):
        return None
    extra_nats = statistics.fmean(differences)
    standard_error = statistics.stdev(differences) / math.sqrt(len(differences))
    target = Target(task_target.budget_nats, task_target.raw['cap_nats'], task_target.raw['penalty_curvature_nats'])
    candidate = Candidate(bits, group_size, extra_nats, standard_error, estimated_bytes, target)
    return candidate if provisional or math.isfinite(candidate.score(estimated_bytes)) else None


def _load_recipe(scorer, base, shapes, recipe, deadline):
    bits, group_size = recipe
    grouped_weights = 0
    for name, shape in shapes.items():
        if time.monotonic() >= deadline:
            return None
        parameter = scorer.params[name]
        original = base.get(name).to(parameter.device)
        components = grouped_bf16_components(original, bits, group_size, affine=True)
        if components is None:
            parameter.copy_(original)
            continue
        codes, scales, offsets = components
        values = codes.float() * scales.float()[:, None] + offsets.float()[:, None]
        parameter.copy_(values.reshape(shape))
        grouped_weights += math.prod(shape)
    return grouped_weights


def _report(log, phase, recipe, rows, candidate):
    bits, group_size = recipe
    detail = 'unmeasurable' if candidate is None else (
        f'extra loss {candidate.extra_nats:+.6f} nats, stderr {candidate.standard_error:.6f}, '
        f'cap {"passed" if math.isfinite(candidate.score(candidate.estimated_bytes)) else "not met"}'
    )
    log(f'grouped calibration {phase}: {bits} bits, group {group_size}, {rows} rows: {detail}')


def _tokens(rows):
    return sum(len(row['input_ids']) for row in rows)


def _confirm(task, base, scorer, shapes, estimates, scout, rows, seconds_per_token, setup_seconds, deadline, log):
    if len(rows) < 8 or not estimates:
        return
    ranked = sorted(estimates, key=lambda recipe: estimates[recipe][0].optimistic_score())
    ranked = [recipe for recipe in ranked if math.isfinite(estimates[recipe][0].optimistic_score())]
    if not ranked:
        return
    estimate = max(0.5, seconds_per_token * _tokens(rows))
    required = 1.5 * (2 * estimate + setup_seconds)
    if time.monotonic() + required >= deadline:
        return
    for name in shapes:
        if time.monotonic() + required >= deadline:
            return
        scorer.params[name].copy_(base.get(name))
    start = time.monotonic()
    baseline = scorer.per_example(rows)
    estimate = max(estimate, time.monotonic() - start)
    for recipe in ranked[:3]:
        if time.monotonic() + 1.5 * (estimate + setup_seconds) >= deadline:
            break
        started = time.monotonic()
        if not _load_recipe(scorer, base, shapes, recipe, deadline):
            break
        setup_seconds = max(setup_seconds, time.monotonic() - started)
        if time.monotonic() + estimate >= deadline:
            break
        start = time.monotonic()
        losses = scorer.per_example(rows)
        estimate = max(estimate, time.monotonic() - start)
        old, scout_losses = estimates.pop(recipe)
        confirmed = paired_candidate(*recipe, [*scorer.reference_losses, *baseline], [*scout_losses, *losses],
                                     old.estimated_bytes, task.target, provisional=True)
        _report(log, 'confirmation', recipe, len(scout) + len(rows), confirmed)
        if confirmed is not None:
            estimates[recipe] = confirmed, scout_losses


@torch.no_grad()
def search(task, base, *, deadline, log):
    """Rank candidates with paired calibration loss before encoding the best option."""
    if task.calibration_path is None or time.monotonic() >= deadline:
        return []
    sample, confirmation = calibration_samples(task.calibration_path)
    if not sample:
        return []
    started = time.monotonic()
    scorer = CalibScorer(task.model_dir, sample)
    elapsed = time.monotonic() - started
    shapes = {name: base.shape(name) for name in base.names if is_quantised_weight(name, base.shape(name))}
    if any(name not in scorer.params or tuple(scorer.params[name].shape) != tuple(shape)
           or scorer.params[name].device.type == 'meta' for name, shape in shapes.items()):
        return []
    total_weights = base.n_params()
    estimates = {}
    setup_seconds, seconds_per_token = 0.0, 0.0
    scout_tokens = _tokens(sample)
    for recipe in RECIPES:
        if time.monotonic() + elapsed > deadline:
            break
        bits, group_size = recipe
        started = time.monotonic()
        grouped_weights = _load_recipe(scorer, base, shapes, recipe, deadline)
        if grouped_weights is None or time.monotonic() >= deadline:
            break
        if grouped_weights == 0:
            continue
        scoring_started = time.monotonic()
        setup_seconds = max(setup_seconds, scoring_started - started)
        losses = scorer.per_example()
        seconds_per_token = max(seconds_per_token, (time.monotonic() - scoring_started) / scout_tokens)
        estimated_bytes = (total_weights - grouped_weights) * 2 + grouped_weights * (bits / 8 + 4 / group_size)
        candidate = paired_candidate(bits, group_size, scorer.reference_losses, losses, estimated_bytes, task.target,
                                     provisional=True)
        if candidate is not None:
            estimates[recipe] = candidate, losses
        _report(log, 'scout', recipe, len(losses), candidate)
        elapsed = time.monotonic() - started
    try:
        _confirm(task, base, scorer, shapes, estimates, sample, confirmation, seconds_per_token, setup_seconds, deadline, log)
    except (RuntimeError, ValueError) as error:
        log(f'grouped calibration confirmation stopped: {type(error).__name__}: {error}')
    candidates = [candidate for candidate, _ in estimates.values() if math.isfinite(candidate.score(candidate.estimated_bytes))]
    return sorted(candidates, key=lambda candidate: candidate.score(candidate.estimated_bytes))
