"""Fold column scales into neighbouring tensors so a group-quantised weight sees better conditioned inputs, without
changing the model's function (exactly, up to bf16 rounding). For a Linear y = W x:  W' = W / c, x' = x * c, where x' is
produced by scaling the tensor that makes x:
  q, k, v   <- input_layernorm.weight * c
  gate, up  <- the MLP's input norm weight * c
  o_proj    <- v_proj rows (and bias) * c, with c shared over the repeated key/value heads
  down_proj <- up_proj rows * c  (gate * up)
Only for RMSNorm-style decoders whose norm is a plain weight; anything else is skipped."""

import torch


def column_factor(x2: torch.Tensor, power: float) -> torch.Tensor:
    """c_j ~ E[x_j^2]^power, geometric-mean normalised and clamped. W' = W / c then sees an input with a flatter second
    moment (power 0.5 would flatten it completely)."""
    v = x2.clamp_min(x2.mean() * 1e-4)
    return (v / v.log().mean().exp()).pow(power).clamp(0.2, 5.0)


@torch.no_grad()
def fold(model, X: dict, power: float, ops=("qkv", "mlp", "o", "down")) -> list[str]:
    """Scale in place. X: {"model.layers.i.<...>.weight": E[x_j^2] of that Linear's inputs}. Returns what was folded."""
    done, cfg = [], model.config
    nkv = cfg.num_key_value_heads
    for i, layer in enumerate(model.model.layers):
        p = f"model.layers.{i}."
        a, m = layer.self_attn, layer.mlp
        norm1 = getattr(layer, "input_layernorm", None)
        norm2 = getattr(layer, "pre_feedforward_layernorm", None) or getattr(layer, "post_attention_layernorm", None)
        # c = activity^-power: inputs that matter more get a larger W' column, i.e. a smaller effective step
        if "qkv" in ops and norm1 is not None and hasattr(norm1, "weight"):
            c = column_factor(X[p + "self_attn.q_proj.weight"], -power)
            for mod in (a.q_proj, a.k_proj, a.v_proj):
                mod.weight.div_(c.to(mod.weight.dtype).to(mod.weight.device))
            norm1.weight.mul_(c.to(norm1.weight.dtype).to(norm1.weight.device))
            done.append(p + "qkv")
        if "mlp" in ops and norm2 is not None and hasattr(norm2, "weight"):
            c = column_factor(X[p + "mlp.gate_proj.weight"], -power)
            for mod in (m.gate_proj, m.up_proj):
                mod.weight.div_(c.to(mod.weight.dtype).to(mod.weight.device))
            norm2.weight.mul_(c.to(norm2.weight.dtype).to(norm2.weight.device))
            done.append(p + "mlp")
        if "down" in ops:
            c = column_factor(X[p + "mlp.down_proj.weight"], -power).to(m.up_proj.weight.device)
            m.down_proj.weight.div_(c.to(m.down_proj.weight.dtype))
            m.up_proj.weight.mul_(c.to(m.up_proj.weight.dtype).unsqueeze(1))
            if m.up_proj.bias is not None:
                m.up_proj.bias.mul_(c.to(m.up_proj.bias.dtype))
            done.append(p + "down")
        if "o" in ops:
            x = X[p + "self_attn.o_proj.weight"]
            hd = x.shape[0] // cfg.num_attention_heads
            rep = cfg.num_attention_heads // nkv
            x = x.view(nkv, rep, hd).mean(1).reshape(-1)          # shared over the repeats of one kv head
            cv = column_factor(x, -power).to(a.v_proj.weight.device)
            a.v_proj.weight.mul_(cv.to(a.v_proj.weight.dtype).unsqueeze(1))
            if a.v_proj.bias is not None:
                a.v_proj.bias.mul_(cv.to(a.v_proj.bias.dtype))
            full = cv.view(nkv, 1, hd).expand(nkv, rep, hd).reshape(-1).to(a.o_proj.weight.device)
            a.o_proj.weight.div_(full.to(a.o_proj.weight.dtype))
            done.append(p + "o")
    return done
