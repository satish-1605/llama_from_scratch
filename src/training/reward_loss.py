
"""Pairwise preference loss for reward model training."""

import torch
import torch.nn.functional as F

from loguru import logger


def pairwise_reward_loss(
    chosen_rewards: torch.Tensor,
    rejected_rewards: torch.Tensor,
) -> torch.Tensor:
    """
    Calculate Bradley-Terry pairwise preference loss.

    The objective encourages the reward model to assign higher scores
    to chosen responses than rejected responses.

    Args:
        chosen_rewards: Reward scores for chosen responses, shape [B].
        rejected_rewards: Reward scores for rejected responses, shape [B].

    Returns:
        Scalar mean pairwise reward loss.

    Raises:
        ValueError: If reward tensors have invalid shapes or values.
    """
    if chosen_rewards.ndim != 1 or rejected_rewards.ndim != 1:
        raise ValueError(
            "Reward tensors must be 1D with shape [batch_size]."
        )

    if chosen_rewards.shape != rejected_rewards.shape:
        raise ValueError(
            "Chosen and rejected reward tensors must have matching shapes. "
            f"Received {tuple(chosen_rewards.shape)} and "
            f"{tuple(rejected_rewards.shape)}."
        )

    if chosen_rewards.numel() == 0:
        raise ValueError("Reward tensors cannot be empty.")

    if chosen_rewards.device != rejected_rewards.device:
        raise ValueError(
            "Chosen and rejected rewards must be on the same device."
        )

    if not torch.isfinite(chosen_rewards).all():
        raise ValueError("Chosen rewards contain non-finite values.")

    if not torch.isfinite(rejected_rewards).all():
        raise ValueError("Rejected rewards contain non-finite values.")

    reward_difference = chosen_rewards - rejected_rewards

    loss = F.softplus(-reward_difference).mean()

    logger.debug(
        "Pairwise reward loss calculated | Batch={} | Loss={:.6f}",
        chosen_rewards.size(0),
        loss.item(),
    )

    return loss
