import torch

def column_factor(x2: torch.Tensor, power: float) -> torch.Tensor:
    v = x2.clamp_min(x2.mean() * 0.0001)
    return (v / v.log().mean().exp()).pow(power).clamp(0.2, 5.0)

def _norm_mul(norm, c: torch.Tensor) -> None:
    w = norm.weight
    c = c.to(w.device)
    if 'gemma' in type(norm).__name__.lower():
        w.copy_(((1.0 + w.float()) * c.float() - 1.0).to(w.dtype))
    else:
        w.mul_(c.to(w.dtype))

@torch.no_grad()
def fold(model, X: dict, power, ops=('qkv', 'mlp', 'o', 'down')) -> list[str]:
    pw = (lambda k: power) if not isinstance(power, dict) else lambda k: power.get(k, 0.0)
    done, cfg = ([], model.config)
    if str(getattr(cfg, 'model_type', '')).startswith('olmo'):
        ops = tuple((o for o in ops if o in ('o', 'down')))
    nkv = cfg.num_key_value_heads
    for i, layer in enumerate(model.model.layers):
        p = f'model.layers.{i}.'
        a, m = (layer.self_attn, layer.mlp)
        norm1 = getattr(layer, 'input_layernorm', None)
        norm2 = getattr(layer, 'pre_feedforward_layernorm', None) or getattr(layer, 'post_attention_layernorm', None)
        if 'qkv' in ops and pw(p + 'qkv') and (norm1 is not None) and hasattr(norm1, 'weight'):
            c = column_factor(X[p + 'self_attn.q_proj.weight'], -pw(p + 'qkv'))
            for mod in (a.q_proj, a.k_proj, a.v_proj):
                mod.weight.div_(c.to(mod.weight.dtype).to(mod.weight.device))
            _norm_mul(norm1, c)
            done.append(p + 'qkv')
        if 'mlp' in ops and pw(p + 'mlp') and (norm2 is not None) and hasattr(norm2, 'weight'):
            c = column_factor(X[p + 'mlp.gate_proj.weight'], -pw(p + 'mlp'))
            for mod in (m.gate_proj, m.up_proj):
                mod.weight.div_(c.to(mod.weight.dtype).to(mod.weight.device))
            _norm_mul(norm2, c)
            done.append(p + 'mlp')
        if 'down' in ops and pw(p + 'down'):
            c = column_factor(X[p + 'mlp.down_proj.weight'], -pw(p + 'down')).to(m.up_proj.weight.device)
            m.down_proj.weight.div_(c.to(m.down_proj.weight.dtype))
            m.up_proj.weight.mul_(c.to(m.up_proj.weight.dtype).unsqueeze(1))
            if m.up_proj.bias is not None:
                m.up_proj.bias.mul_(c.to(m.up_proj.bias.dtype))
            done.append(p + 'down')
        if 'o' in ops and pw(p + 'o'):
            x = X[p + 'self_attn.o_proj.weight']
            hd = x.shape[0] // cfg.num_attention_heads
            rep = cfg.num_attention_heads // nkv
            x = x.view(nkv, rep, hd).mean(1).reshape(-1)
            cv = column_factor(x, -pw(p + 'o')).to(a.v_proj.weight.device)
            a.v_proj.weight.mul_(cv.to(a.v_proj.weight.dtype).unsqueeze(1))
            if a.v_proj.bias is not None:
                a.v_proj.bias.mul_(cv.to(a.v_proj.bias.dtype))
            full = cv.view(nkv, 1, hd).expand(nkv, rep, hd).reshape(-1).to(a.o_proj.weight.device)
            a.o_proj.weight.div_(full.to(a.o_proj.weight.dtype))
            done.append(p + 'o')
    return done
