"""Scores (logits) from final hidden states the way each model family's own forward pass computes them.

Most families: logits = lm_head(h). Some transform them afterwards; training and calibration must do the same or every loss
is wrong (Granite divides by logits_scaling: r 0.15 instead of ~1.1 without this). check() compares against the model's
real forward pass so an unknown transform is caught instead of silently trained against."""

import torch


def transform(config) -> tuple[float, float | None]:
    """(multiplier, softcap) applied to lm_head(h)."""
    scale = 1.0
    if getattr(config, "logits_scaling", None):  # granite, granitemoe
        scale /= float(config.logits_scaling)
    if getattr(config, "model_type", "") in ("cohere", "cohere2") and getattr(config, "logit_scale", None):
        scale *= float(config.logit_scale)
    cap = getattr(config, "final_logit_softcapping", None)  # gemma2, gemma3
    return scale, (float(cap) if cap else None)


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
def check(model, ids: torch.Tensor, tol: float = 2e-2) -> float:
    """Largest gap between our logits and the model's forward pass on ids [1, n]; raises if above tol."""
    ref = model(input_ids=ids, use_cache=False).logits[0].float()
    ours = logits(model, model.model(input_ids=ids, use_cache=False).last_hidden_state[0])
    gap = float((ref - ours).abs().max() / ref.abs().max().clamp_min(1e-6))
    if gap > tol:
        raise ValueError(f"logits differ from the model's own forward pass by {gap:.3f} (relative): unknown head transform "
                         f"for model_type {getattr(model.config, 'model_type', '?')}")
    return gap
