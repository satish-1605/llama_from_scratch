
"""PPO policy, value, and entropy loss utilities."""

import math

import torch


def _validate_token_tensors(
    reference: torch.Tensor,
    tensors: dict[str, torch.Tensor],
    response_mask: torch.Tensor,
) -> None:
    """Validate shapes, devices, and finite values for token-level PPO inputs."""
    if not isinstance(reference, torch.Tensor) or reference.ndim != 2:
        raise ValueError("reference must be a rank-2 tensor with shape [B, T].")

    if not isinstance(response_mask, torch.Tensor):
        raise TypeError("response_mask must be a torch.Tensor.")

    if response_mask.shape != reference.shape:
        raise ValueError("response_mask must match the reference shape.")

    if response_mask.device != reference.device:
        raise ValueError("response_mask must be on the same device.")

    if not torch.all((response_mask == 0) | (response_mask == 1)):
        raise ValueError("response_mask must contain only 0 and 1.")

    if not torch.all(response_mask.sum(dim=1) > 0):
        raise ValueError("Every sequence must contain at least one valid token.")

    if not torch.isfinite(reference).all():
        raise ValueError("Reference tensor contains non-finite values.")

    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")

        if tensor.shape != reference.shape:
            raise ValueError(f"{name} must match the reference shape.")

        if tensor.device != reference.device:
            raise ValueError(f"{name} must be on the same device.")

        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains non-finite values.")


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Calculate the mean over valid response-token positions."""
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum() / mask.sum()


def compute_ppo_losses(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    predicted_values: torch.Tensor,
    returns: torch.Tensor,
    entropy: torch.Tensor,
    response_mask: torch.Tensor,
    clip_epsilon: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Compute PPO losses and optimization diagnostics.

    Advantage normalization is intentionally left to the trainer.
    All token-level inputs must have shape [B, T].

    Args:
        new_log_probs: Current policy token log-probabilities.
        old_log_probs: Stored rollout policy token log-probabilities.
        advantages: GAE advantages from the rollout.
        predicted_values: Current value-model predictions.
        returns: GAE value targets.
        entropy: Current policy token-level entropy.
        response_mask: Valid response-token mask.
        clip_epsilon: PPO policy clipping threshold.
        value_coef: Value-loss coefficient.
        entropy_coef: Entropy bonus coefficient.

    Returns:
        Dictionary containing total_loss, policy_loss, value_loss,
        entropy, approx_kl, and clip_fraction.
    """
    for name, coefficient in (
        ("clip_epsilon", clip_epsilon),
        ("value_coef", value_coef),
        ("entropy_coef", entropy_coef),
    ):
        if not isinstance(coefficient, (int, float)) or isinstance(coefficient, bool):
            raise TypeError(f"{name} must be numeric.")

        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    if clip_epsilon >= 1:
        raise ValueError("clip_epsilon must be less than 1.")

    _validate_token_tensors(
        reference=new_log_probs,
        tensors={
            "old_log_probs": old_log_probs,
            "advantages": advantages,
            "predicted_values": predicted_values,
            "returns": returns,
            "entropy": entropy,
        },
        response_mask=response_mask,
    )

    mask = response_mask.to(dtype=new_log_probs.dtype)

    # Rollout quantities are fixed during PPO optimization.
    old_log_probs = old_log_probs.detach()
    advantages = advantages.detach()
    returns = returns.detach()

    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)

    if not torch.isfinite(ratio).all():
        raise ValueError("Importance ratios contain non-finite values.")

    unclipped_objective = ratio * advantages
    clipped_ratio = torch.clamp(
        ratio,
        min=1.0 - clip_epsilon,
        max=1.0 + clip_epsilon,
    )
    clipped_objective = clipped_ratio * advantages

    policy_loss = -_masked_mean(
        torch.minimum(unclipped_objective, clipped_objective),
        mask,
    )

    value_error = (predicted_values - returns).square()
    value_loss = 0.5 * _masked_mean(value_error, mask)

    entropy_mean = _masked_mean(entropy, mask)

    total_loss = (
        policy_loss
        + value_coef * value_loss
        - entropy_coef * entropy_mean
    )

    # Diagnostics compare the current policy against the rollout policy.
    approx_kl = _masked_mean(old_log_probs - new_log_probs, mask)

    clip_fraction = _masked_mean(
        (torch.abs(ratio - 1.0) > clip_epsilon).to(dtype=mask.dtype),
        mask,
    )

    return {
        "total_loss": total_loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy_mean,
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
    }
