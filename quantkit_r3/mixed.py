"""Budgeted layer formats for the fixed mixed-precision contract (G.O.D PR1519)."""
import copy
from fractions import Fraction
import heapq
import math
import os
import time
import zlib

import torch

from quantkit_r3.modelio import is_quantised_weight
from quantkit_r3.quant import DEFAULT_CLIP_GRID, quantize_rtn
from quantkit_r3.task import MixedSpec, QuantSpec


def format_key(spec: QuantSpec) -> tuple:
    return spec.weight_bits, spec.group_size, spec.symmetric, spec.activation


def stored_bits(shape, spec: QuantSpec) -> int:
    out, inn = shape
    if inn % spec.group_size:
        raise ValueError(f'{shape} is not divisible by group size {spec.group_size}')
    groups = inn // spec.group_size
    bits = out * ((inn * spec.weight_bits + 31) // 32) * 32 + out * groups * 16
    if not spec.symmetric:
        bits += ((out * spec.weight_bits + 31) // 32) * groups * 32
    return bits


def linear_shapes(base) -> dict:
    return {n: base.shape(n) for n in sorted(base.names) if is_quantised_weight(n, base.shape(n))}


def fused_key(name: str) -> str:
    prefix, leaf, suffix = name.rsplit('.', 2)
    for members, key in ((('q_proj', 'k_proj', 'v_proj'), 'qkv'), (('gate_proj', 'up_proj'), 'gate_up')):
        if leaf in members:
            return f'{prefix}.{key}.{suffix}'
    return name


def groups_for(shapes: dict) -> dict:
    groups = {}
    for name in sorted(shapes):
        groups.setdefault(fused_key(name), []).append(name)
    return groups


def available_formats(spec: MixedSpec, shapes: dict, names: list) -> list:
    choices = [s for s in spec.formats() if all(shapes[n][1] % s.group_size == 0 for n in names)]
    if not choices:
        raise ValueError(f'no allowed format for fused group {names}')
    return choices


def minimum_plan(base, spec: MixedSpec) -> dict:
    shapes, result = linear_shapes(base), {}
    for names in groups_for(shapes).values():
        s = min(available_formats(spec, shapes, names), key=lambda s: (sum(stored_bits(shapes[n], s) for n in names), format_key(s)))
        result.update({n: s for n in names})
    return result


def validate_plan(base, spec: MixedSpec) -> dict:
    shapes = linear_shapes(base)
    if not shapes or spec.layer_specs is None or set(shapes) != set(spec.layer_specs):
        raise ValueError('mixed plan must cover every quantised weight exactly once')
    allowed = {format_key(s) for s in spec.formats()}
    for n, s in spec.layer_specs.items():
        if format_key(s) not in allowed:
            raise ValueError(f'{n}: format is outside the requested mixed spec')
    for names in groups_for(shapes).values():
        if len({format_key(spec.layer_specs[n]) for n in names}) != 1:
            raise ValueError(f'fused layer formats differ: {names}')
    bits = sum(stored_bits(shape, spec.layer_specs[n]) for n, shape in shapes.items())
    weights = sum(math.prod(shape) for shape in shapes.values())
    if bits > Fraction(spec.max_bits_per_weight) * weights:
        raise ValueError(f'mixed plan {bits / weights:.6f} bpw exceeds {spec.max_bits_per_weight}')
    return dict(stored_bits=bits, weights=weights, bits_per_weight=bits / weights)


def pareto(options: list) -> list:
    out = []
    for option in sorted(options, key=lambda o: (o['bits'], o['error'])):
        if not out or option['error'] < out[-1]['error']:
            out.append(option)
    return out


def allocate(options: dict, max_bits: int) -> dict:
    """Spend exact packed-bit costs on fused groups using their error/bit convex envelopes, then fit leftovers."""
    curves = {}
    for group, choices in options.items():
        hull = []
        for option in pareto(choices):
            while len(hull) >= 2:
                a, b = hull[-2:]
                if (b['error'] - a['error']) * (option['bits'] - b['bits']) < (option['error'] - b['error']) * (b['bits'] - a['bits']):
                    break
                hull.pop()
            hull.append(option)
        curves[group] = hull
    selected = {g: c[0] for g, c in curves.items()}
    used = sum(c['bits'] for c in selected.values())
    if used > max_bits:
        raise ValueError('no mixed allocation fits the task budget')
    heap = []

    def push(g, idx):
        c = curves[g]
        if idx + 1 < len(c):
            a, b = c[idx:idx + 2]
            heapq.heappush(heap, (-(a['error'] - b['error']) / (b['bits'] - a['bits']), g, idx + 1))
    for g in sorted(curves):
        push(g, 0)
    while heap:
        _, g, idx = heapq.heappop(heap)
        candidate, current = curves[g][idx], selected[g]
        cost = candidate['bits'] - current['bits']
        if used + cost <= max_bits:
            selected[g] = candidate
            used += cost
            push(g, idx)
    # A convex-envelope jump can be too large for the last few bits. Smaller, non-envelope upgrades may still fit.
    while True:
        fitting = []
        for g, choices in options.items():
            current = selected[g]
            for candidate in pareto(choices):
                cost = candidate['bits'] - current['bits']
                gain = current['error'] - candidate['error']
                if cost > 0 and gain > 0 and used + cost <= max_bits:
                    fitting.append((gain / cost, g, candidate))
        if not fitting:
            break
        _, g, candidate = max(fitting, key=lambda x: (x[0], x[1]))
        used += candidate['bits'] - selected[g]['bits']
        selected[g] = candidate
    return {g: v['spec'] for g, v in selected.items()}


def allocate_dp(options: dict, max_bits: int, max_states: int=100000) -> dict:
    """Exact multiple-choice knapsack on the GCD of stored-bit increments, bounded by a state-count limit."""
    import numpy as np
    groups = sorted(options)
    choices = {g: pareto(options[g]) for g in groups}
    baseline = sum(choices[g][0]['bits'] for g in groups)
    if baseline > max_bits:
        raise ValueError('no mixed allocation fits the task budget')
    unit = 0
    for group in groups:
        for option in choices[group]:
            unit = math.gcd(unit, option['bits'] - choices[group][0]['bits'])
    if unit == 0:
        return {g: choices[g][0]['spec'] for g in groups}
    capacity = (max_bits - baseline) // unit
    if capacity + 1 > max_states:
        raise OverflowError(f'exact mixed allocation needs {capacity + 1} states (limit {max_states})')
    costs = {g: [(o['bits'] - choices[g][0]['bits']) // unit for o in choices[g]] for g in groups}
    dp = np.full(capacity + 1, np.inf, dtype=np.float64)
    dp[0] = 0.0
    trace = np.full((len(groups), capacity + 1), 255, dtype=np.uint8)
    for index, group in enumerate(groups):
        if len(choices[group]) >= 255:
            raise ValueError('too many mixed formats for allocation trace')
        next_dp = np.full_like(dp, np.inf)
        for opt_index, (option, cost) in enumerate(zip(choices[group], costs[group])):
            if cost > capacity:
                continue
            candidate = dp[:capacity + 1 - cost] + option['error']
            better = candidate < next_dp[cost:]
            np.copyto(next_dp[cost:], candidate, where=better)
            trace[index, cost:][better] = opt_index
        dp = next_dp
    position = int(dp.argmin())
    if not math.isfinite(float(dp[position])):
        raise ValueError('no finite mixed allocation')
    selected = {}
    for index in range(len(groups) - 1, -1, -1):
        group = groups[index]
        opt_index = int(trace[index, position])
        selected[group] = choices[group][opt_index]['spec']
        position -= costs[group][opt_index]
    return selected


def prefer_trained(start_r: float | None, end_r: float | None) -> bool:
    return (start_r is not None and end_r is not None and math.isfinite(start_r)
            and math.isfinite(end_r) and end_r < start_r)


@torch.no_grad()
def plan_formats(base, spec: MixedSpec, device: str, log=print, deadline=float('inf'), importance: dict | None=None) -> dict:
    shapes, options = linear_shapes(base), {}
    max_rows = max(1, int(os.environ.get('SN56_MIXED_SAMPLE_ROWS', '128')))
    seed = int(os.environ.get('SN56_SEED', '0'))
    for group, names in groups_for(shapes).items():
        if time.time() >= deadline:
            raise TimeoutError('mixed format search reached its reserve; retaining the valid minimum plan')
        choices = available_formats(spec, shapes, names)
        errors = {format_key(s): 0.0 for s in choices}
        for n in names:
            w = base.get(n)
            if len(w) > max_rows:
                rng = torch.Generator().manual_seed(seed + zlib.crc32(n.encode()))
                w = w[torch.randperm(len(w), generator=rng)[:max_rows]]
            sample = w.to(device).float()
            moment = None if importance is None else importance.get(n)
            if moment is not None:
                moment = moment.to(device=device, dtype=torch.float32)
                if tuple(moment.shape) != (sample.shape[1],) or not bool(torch.isfinite(moment).all()) or bool((moment < 0).any()):
                    raise ValueError(f'invalid input second moments for {n}')
            for s in choices:
                q = quantize_rtn(sample, s.weight_bits, s.group_size, s.symmetric, DEFAULT_CLIP_GRID)
                residual = (q.dequant() - sample).square()
                if moment is not None:
                    residual.mul_(moment)
                error = float(residual.mean()) * math.prod(shapes[n])
                if not math.isfinite(error):
                    raise ValueError(f'non-finite mixed allocation error for {n}')
                errors[format_key(s)] += error
            del sample, w, q
        options[group] = [dict(spec=s, bits=sum(stored_bits(shapes[n], s) for n in names), error=errors[format_key(s)]) for s in choices]
    max_bits = int(Fraction(spec.max_bits_per_weight) * sum(math.prod(s) for s in shapes.values()))
    method = 'greedy'
    if os.environ.get('SN56_MIXED_ALLOCATOR', 'greedy') == 'dp':
        try:
            assignments = allocate_dp(options, max_bits, int(os.environ.get('SN56_MIXED_DP_MAX_STATES', '100000')))
            method = 'exact DP'
        except OverflowError as exc:
            log(f'mixed allocation: {exc}; using greedy')
            assignments = allocate(options, max_bits)
    else:
        assignments = allocate(options, max_bits)
    result = {n: assignments[g] for g, names in groups_for(shapes).items() for n in names}
    candidate = copy.copy(spec)
    candidate.layer_specs = result
    stats = validate_plan(base, candidate)
    log(f"mixed {method} {'activation-weighted' if importance else 'weight'}-error allocation: {len(result)} layers, {stats['bits_per_weight']:.6f}/{spec.max_bits_per_weight} stored bpw")
    return result


def mixed_config(spec: MixedSpec) -> dict:
    from quantkit_r3.fixed import quantization_config
    if not spec.layer_specs:
        raise ValueError('mixed config requires an assigned layer plan')
    groups = {}
    for n, s in sorted(spec.layer_specs.items()):
        groups.setdefault(format_key(s), []).append(n[:-len('.weight')])
    config = dict(quant_method='compressed-tensors', format='pack-quantized', ignore=['lm_head'], kv_cache_scheme=None, config_groups={})
    for key, targets in groups.items():
        bits, group_size, symmetric, activation = key
        for start in range(0, len(targets), 512):
            group = quantization_config(QuantSpec(bits, activation, group_size, symmetric))['config_groups']['group_0']
            group['targets'] = targets[start:start + 512]
            config['config_groups'][f'group_{len(config["config_groups"])}'] = group
    return config


def run_mixed(task, base, log):
    from quantkit_r3 import fixed as fx
    from quantkit_r3.manifest import valid_output, write_manifest
    spec = task.spec
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    spec.layer_specs = minimum_plan(base, spec)
    validate_plan(base, spec)

    def publish_rtn(tag):
        def quantise(n, w):
            s = spec.for_weight(n)
            return quantize_rtn(w.to(device), s.weight_bits, s.group_size, s.symmetric, DEFAULT_CLIP_GRID)
        files = fx.write_checkpoint(base, spec, fx.build_state_dict(base, spec, quantise), task.output_dir)
        write_manifest(task.output_dir, task.task_id, 'fixed', files, stage='v0')
        log(f'mixed {tag} RTN candidate published')

    if int(os.environ.get('SN56_ATTEMPT', '0')) == 0 or not valid_output(task.output_dir):
        publish_rtn('minimum-bit')
    if os.environ.get('SN56_V0_ONLY') == '1':
        return
    try:
        spec.layer_specs = plan_formats(base, spec, device, log, min(time.time() + float(os.environ.get('SN56_MIXED_PLAN_SECONDS', '180')), task.deadline - 180))
        publish_rtn('allocated')
    except (TimeoutError, ValueError) as exc:
        log(f'mixed format search: {exc}; keeping the existing candidate')
    if device == 'cuda' and task.seconds_left() > 300 and os.environ.get('SN56_QAT', '1') == '1':
        from quantkit_r3.e2e_run import run_e2e_fixed
        run_e2e_fixed(task, base, spec, log)
