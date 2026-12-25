"""Fixed track: write a compressed-tensors `pack-quantized` checkpoint for the task's QuantFixedSpec.

Output: config.json (the input model's, plus quantization_config) and one model.safetensors holding exactly the
tensor set validator/evaluation/quant_structure.expected_fixed_tensor_set implies. A tied base's stored lm_head is
optional there and inert in vLLM, so it is dropped.
"""

import copy
import json
import os
from pathlib import Path
from typing import Callable

import torch
from safetensors.torch import save_file

from quantkit_c72.modelio import LM_HEAD
from quantkit_c72.modelio import BaseModel
from quantkit_c72.modelio import is_quantised_weight
from quantkit_c72.packing import pack_int32
from quantkit_c72.quant import GroupQuant
from quantkit_c72.task import QuantSpec

WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"

# A quantiser maps (tensor name, bf16 weight [out, in]) -> GroupQuant in the spec's format.
Quantiser = Callable[[str, torch.Tensor], GroupQuant]


ACTIVATION_TYPES = {"fp8": "float", "int8": "int"}


def quantization_config(spec: QuantSpec) -> dict:
    """The compressed-tensors config validator/evaluation/quant_config_check.py accepts for this spec. A8 formats quantise
    activations dynamically per token at inference (no stored scales), so the weights are written the same way."""
    if spec.activation != "bf16" and spec.activation not in ACTIVATION_TYPES:
        raise NotImplementedError(f"activation {spec.activation} is not supported")
    acts = None
    if spec.activation in ACTIVATION_TYPES:
        acts = {"num_bits": 8, "type": ACTIVATION_TYPES[spec.activation], "symmetric": True, "strategy": "token",
                "dynamic": True, "group_size": None, "block_structure": None, "actorder": None, "observer": None, "observer_kwargs": {}}
    weights = {
        "type": "int",
        "strategy": "group",
        "num_bits": spec.weight_bits,
        "group_size": spec.group_size,
        "symmetric": spec.symmetric,
        "actorder": None,
        "scale_dtype": "torch.bfloat16",
    }
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "ignore": ["lm_head"],
        "kv_cache_scheme": None,
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "format": "pack-quantized",
                "weights": weights,
                "input_activations": acts,
                "output_activations": None,
            }
        },
    }


def packed_tensors(prefix: str, gq: GroupQuant, spec: QuantSpec, out_features: int, in_features: int) -> dict:
    t = {
        f"{prefix}.weight_packed": pack_int32(gq.q.cpu(), spec.weight_bits, packed_dim=1),
        f"{prefix}.weight_scale": gq.scale.cpu().to(torch.bfloat16).contiguous(),
        f"{prefix}.weight_shape": torch.tensor([out_features, in_features], dtype=torch.int64),
    }
    if not spec.symmetric:
        if gq.zero is None:
            raise ValueError(f"{prefix}: asymmetric spec but no zero points")
        t[f"{prefix}.weight_zero_point"] = pack_int32(gq.zero.cpu(), spec.weight_bits, packed_dim=0)
    return t


def build_state_dict(base: BaseModel, spec: QuantSpec, quantiser: Quantiser, overrides: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """overrides: trained values for unquantised tensors (same names and shapes; stored bf16)."""
    overrides = overrides or {}
    state: dict[str, torch.Tensor] = {}
    for name in base.names:
        shape = base.shape(name)
        if base.tied and name == LM_HEAD:
            continue
        w = base.get(name)
        if not is_quantised_weight(name, shape):
            t = overrides.get(name, w)
            if list(t.shape) != shape:
                raise ValueError(f"{name}: override shape {list(t.shape)} is not {shape}")
            state[name] = t.to(torch.bfloat16).contiguous()
            continue
        gq = quantiser(name, w)
        if gq.bits != spec.weight_bits or gq.group_size != spec.group_size:
            raise ValueError(f"{name}: quantiser returned W{gq.bits} g{gq.group_size}, spec is {spec}")
        state.update(packed_tensors(name[: -len(".weight")], gq, spec, shape[0], shape[1]))
    return state


from quantkit_c72.timeline import tagged as _tagged  # noqa: E402


@_tagged("publish")
def write_checkpoint(base: BaseModel, spec: QuantSpec, state: dict[str, torch.Tensor], out_dir: Path) -> list[str]:
    """Write config.json and model.safetensors into out_dir (atomically per file). Returns the file names."""
    out_dir.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(base.config)
    config["quantization_config"] = quantization_config(spec)
    tmp_cfg = out_dir / (CONFIG_FILE + ".tmp")
    tmp_cfg.write_text(json.dumps(config, indent=2))
    tmp_w = out_dir / (WEIGHTS_FILE + ".tmp")
    save_file(state, str(tmp_w), metadata={"format": "pt"})
    os.replace(tmp_cfg, out_dir / CONFIG_FILE)
    os.replace(tmp_w, out_dir / WEIGHTS_FILE)
    for f in (CONFIG_FILE, WEIGHTS_FILE):
        os.chmod(out_dir / f, 0o644)
    return [CONFIG_FILE, WEIGHTS_FILE]
