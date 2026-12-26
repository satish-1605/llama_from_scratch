
"""Direct Preference Optimization loss utilities."""

import math

import torch
import torch.nn.functional as F


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-example DPO losses and implicit preference rewards.

    Args:
        policy_chosen_logps: Policy log probabilities for chosen responses,
            with shape [batch_size].
        policy_rejected_logps: Policy log probabilities for rejected responses,
            with shape [batch_size].
        reference_chosen_logps: Reference log probabilities for chosen
            responses, with shape [batch_size].
        reference_rejected_logps: Reference log probabilities for rejected
            responses, with shape [batch_size].
        beta: Positive DPO temperature parameter controlling the strength
            of the reference-policy constraint.

    Returns:
        A tuple containing:
            - losses: Per-example DPO losses with shape [batch_size].
            - chosen_rewards: Implicit chosen rewards with shape [batch_size].
            - rejected_rewards: Implicit rejected rewards with shape [batch_size].

    Raises:
        ValueError: If beta or input tensors are invalid.
    """
    if not isinstance(beta, (int, float)) or isinstance(beta, bool):
        raise ValueError("beta must be a positive finite number.")

    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be a positive finite number.")

    tensors = (
        policy_chosen_logps,
        policy_rejected_logps,
        reference_chosen_logps,
        reference_rejected_logps,
    )

    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise ValueError("All log probabilities must be PyTorch tensors.")

        if tensor.ndim != 1:
            raise ValueError("All log probability tensors must have shape [B].")

        if not torch.is_floating_point(tensor):
            raise ValueError("All log probability tensors must be floating-point.")

        if not torch.isfinite(tensor).all():
            raise ValueError("Log probabilities must contain only finite values.")

    expected_shape = policy_chosen_logps.shape
    expected_device = policy_chosen_logps.device

    for tensor in tensors[1:]:
        if tensor.shape != expected_shape:
            raise ValueError("All log probability tensors must have matching shapes.")

        if tensor.device != expected_device:
            raise ValueError("All log probability tensors must be on the same device.")

    # Use FP32 for numerically stable loss computation.
    policy_chosen_logps = policy_chosen_logps.float()
    policy_rejected_logps = policy_rejected_logps.float()
    reference_chosen_logps = reference_chosen_logps.float()
    reference_rejected_logps = reference_rejected_logps.float()

    # Implicit rewards derived from policy/reference log-probability ratios.
    chosen_rewards = beta * (
        policy_chosen_logps - reference_chosen_logps
    )

    rejected_rewards = beta * (
        policy_rejected_logps - reference_rejected_logps
    )

    # DPO preference logits.
    logits = chosen_rewards - rejected_rewards

    # Per-example DPO loss.
    losses = -F.logsigmoid(logits)

    return losses, chosen_rewards, rejected_rewards
