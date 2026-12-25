
"""Reward shaping utilities for PPO-based RLHF training."""

import math

import torch


def compute_token_kl(
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute the sampled token-level KL estimate for response tokens.

    Args:
        old_log_probs: Rollout policy log-probabilities, shape [B, T].
        ref_log_probs: Reference policy log-probabilities, shape [B, T].
        response_mask: Valid response-token mask, shape [B, T].

    Returns:
        Token-level sampled KL estimates, shape [B, T].
        Padding positions are set to zero.
    """
    if not isinstance(old_log_probs, torch.Tensor):
        raise TypeError("old_log_probs must be a torch.Tensor.")

    if not isinstance(ref_log_probs, torch.Tensor):
        raise TypeError("ref_log_probs must be a torch.Tensor.")

    if not isinstance(response_mask, torch.Tensor):
        raise TypeError("response_mask must be a torch.Tensor.")

    if old_log_probs.ndim != 2:
        raise ValueError("old_log_probs must have shape [B, T].")

    if ref_log_probs.shape != old_log_probs.shape:
        raise ValueError("ref_log_probs must match old_log_probs shape.")

    if response_mask.shape != old_log_probs.shape:
        raise ValueError("response_mask must match log-probability shape.")

    if old_log_probs.device != ref_log_probs.device:
        raise ValueError("Log-probability tensors must be on the same device.")

    if response_mask.device != old_log_probs.device:
        raise ValueError("response_mask must be on the same device.")

    if not torch.isfinite(old_log_probs).all():
        raise ValueError("old_log_probs contains non-finite values.")

    if not torch.isfinite(ref_log_probs).all():
        raise ValueError("ref_log_probs contains non-finite values.")

    if not torch.all((response_mask == 0) | (response_mask == 1)):
        raise ValueError("response_mask must contain only 0 and 1.")

    token_kl = old_log_probs.detach() - ref_log_probs.detach()

    return token_kl * response_mask.to(dtype=token_kl.dtype)


def build_ppo_rewards(
    rm_scores: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Combine terminal reward-model scores with token-level KL penalties.

    The reward-model score is added only to the last valid response token.
    Padding positions receive zero reward.

    Args:
        rm_scores: Sequence-level reward-model scores, shape [B].
        old_log_probs: Rollout policy log-probabilities, shape [B, T].
        ref_log_probs: Reference policy log-probabilities, shape [B, T].
        response_mask: Valid response-token mask, shape [B, T].
        beta: Non-negative KL penalty coefficient.

    Returns:
        Shaped token-level rewards, shape [B, T].
    """
    if not isinstance(beta, (int, float)) or isinstance(beta, bool):
        raise TypeError("beta must be a numeric scalar.")

    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and non-negative.")

    if not isinstance(rm_scores, torch.Tensor):
        raise TypeError("rm_scores must be a torch.Tensor.")

    if rm_scores.ndim != 1:
        raise ValueError("rm_scores must have shape [B].")

    batch_size, response_length = old_log_probs.shape

    if rm_scores.shape[0] != batch_size:
        raise ValueError("rm_scores batch size must match log-probabilities.")

    if rm_scores.device != old_log_probs.device:
        raise ValueError("rm_scores must be on the same device as log-probabilities.")

    if not torch.isfinite(rm_scores).all():
        raise ValueError("rm_scores contains non-finite values.")

    if response_length == 0:
        raise ValueError("Response length must be greater than zero.")

    if not torch.all(response_mask.sum(dim=1) > 0):
        raise ValueError("Every sequence must contain at least one valid response token.")

    token_kl = compute_token_kl(
        old_log_probs=old_log_probs,
        ref_log_probs=ref_log_probs,
        response_mask=response_mask,
    )

    rewards = -float(beta) * token_kl

    # Add the sequence-level reward to each sequence's last valid token.
    last_valid_indices = response_mask.long().sum(dim=1) - 1
    batch_indices = torch.arange(batch_size, device=old_log_probs.device)

    rewards[batch_indices, last_valid_indices] += rm_scores.detach().to(
        dtype=rewards.dtype
    )

    # Ensure padding positions always have zero reward.
    rewards = rewards * response_mask.to(dtype=rewards.dtype)

    return rewards.detach()
