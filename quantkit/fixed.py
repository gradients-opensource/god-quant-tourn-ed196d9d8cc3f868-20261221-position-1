import copy
import json
import os
from pathlib import Path
from typing import Callable
import torch
from safetensors.torch import save_file
from quantkit.modelio import LM_HEAD
from quantkit.modelio import BaseModel
from quantkit.modelio import is_quantised_weight
from quantkit.packing import pack_int32
from quantkit.quant import GroupQuant
from quantkit.task import QuantSpec
WEIGHTS_FILE = 'model.safetensors'
CONFIG_FILE = 'config.json'
Quantiser = Callable[[str, torch.Tensor], GroupQuant]
ACTIVATION_TYPES = {'fp8': 'float', 'int8': 'int'}

def quantization_config(spec: QuantSpec) -> dict:
    if spec.activation != 'bf16' and spec.activation not in ACTIVATION_TYPES:
        raise NotImplementedError(f'activation {spec.activation} is not supported')
    acts = None
    if spec.activation in ACTIVATION_TYPES:
        acts = {'num_bits': 8, 'type': ACTIVATION_TYPES[spec.activation], 'symmetric': True, 'strategy': 'token', 'dynamic': True, 'group_size': None, 'block_structure': None, 'actorder': None, 'observer': None, 'observer_kwargs': {}}
    weights = {'type': 'int', 'strategy': 'group', 'num_bits': spec.weight_bits, 'group_size': spec.group_size, 'symmetric': spec.symmetric, 'actorder': None, 'scale_dtype': 'torch.bfloat16'}
    return {'quant_method': 'compressed-tensors', 'format': 'pack-quantized', 'ignore': ['lm_head'], 'kv_cache_scheme': None, 'config_groups': {'group_0': {'targets': ['Linear'], 'format': 'pack-quantized', 'weights': weights, 'input_activations': acts, 'output_activations': None}}}

def packed_tensors(prefix: str, gq: GroupQuant, spec: QuantSpec, out_features: int, in_features: int) -> dict:
    t = {f'{prefix}.weight_packed': pack_int32(gq.q, spec.weight_bits, packed_dim=1).cpu(), f'{prefix}.weight_scale': gq.scale.cpu().to(torch.bfloat16).contiguous(), f'{prefix}.weight_shape': torch.tensor([out_features, in_features], dtype=torch.int64)}
    if not spec.symmetric:
        if gq.zero is None:
            raise ValueError(f'{prefix}: asymmetric spec but no zero points')
        t[f'{prefix}.weight_zero_point'] = pack_int32(gq.zero, spec.weight_bits, packed_dim=0).cpu()
    return t

def build_state_dict(base: BaseModel, spec: QuantSpec, quantiser: Quantiser, overrides: dict[str, torch.Tensor] | None=None, weights: bool=True) -> dict[str, torch.Tensor]:
    overrides = overrides or {}
    state: dict[str, torch.Tensor] = {}
    for name in base.names:
        shape = base.shape(name)
        if base.tied and name == LM_HEAD:
            continue
        quantised = is_quantised_weight(name, shape)
        w = base.get(name) if (weights or not quantised) and name not in overrides else None
        if not quantised:
            t = overrides[name] if name in overrides else w
            if list(t.shape) != shape:
                raise ValueError(f'{name}: override shape {list(t.shape)} is not {shape}')
            state[name] = t.to(torch.bfloat16).contiguous()
            continue
        gq = quantiser(name, w)
        if gq.bits != spec.weight_bits or gq.group_size != spec.group_size:
            raise ValueError(f'{name}: quantiser returned W{gq.bits} g{gq.group_size}, spec is {spec}')
        state.update(packed_tensors(name[:-len('.weight')], gq, spec, shape[0], shape[1]))
    return state
from quantkit.timeline import tagged as _tagged

@_tagged('publish')
def write_checkpoint(base: BaseModel, spec: QuantSpec, state: dict[str, torch.Tensor], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(base.config)
    config['quantization_config'] = quantization_config(spec)
    tmp_cfg = out_dir / (CONFIG_FILE + '.tmp')
    tmp_cfg.write_text(json.dumps(config, indent=2))
    tmp_w = out_dir / (WEIGHTS_FILE + '.tmp')
    save_file(state, str(tmp_w), metadata={'format': 'pt'})
    os.replace(tmp_cfg, out_dir / CONFIG_FILE)
    os.replace(tmp_w, out_dir / WEIGHTS_FILE)
    for f in (CONFIG_FILE, WEIGHTS_FILE):
        os.chmod(out_dir / f, 420)
    return [CONFIG_FILE, WEIGHTS_FILE]
