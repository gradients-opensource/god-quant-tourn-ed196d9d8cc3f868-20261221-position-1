import torch

def transform(config) -> tuple[float, float | None]:
    scale = 1.0
    if getattr(config, 'logits_scaling', None):
        scale /= float(config.logits_scaling)
    if getattr(config, 'model_type', '') in ('cohere', 'cohere2') and getattr(config, 'logit_scale', None):
        scale *= float(config.logit_scale)
    cap = getattr(config, 'final_logit_softcapping', None)
    return (scale, float(cap) if cap else None)

def apply(x: torch.Tensor, scale: float, cap: float | None) -> torch.Tensor:
    if scale != 1.0:
        x = x * scale
    if cap:
        x = cap * torch.tanh(x / cap)
    return x

def logits(model, h: torch.Tensor) -> torch.Tensor:
    scale, cap = transform(model.config)
    return apply(model.lm_head(h).float(), scale, cap)

@torch.no_grad()
def check(model, ids: torch.Tensor, tol: float=0.02) -> float:
    ref = model(input_ids=ids, use_cache=False).logits[0].float()
    ours = logits(model, model.model(input_ids=ids, use_cache=False).last_hidden_state[0])
    gap = float((ref - ours).abs().max() / ref.abs().max().clamp_min(1e-06))
    if gap > tol:
        raise ValueError(f"logits differ from the model's own forward pass by {gap:.3f} (relative): unknown head transform for model_type {getattr(model.config, 'model_type', '?')}")
    return gap
