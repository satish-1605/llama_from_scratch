
"""Generalized Advantage Estimation utilities for PPO."""

import math

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute token-level GAE advantages and value targets.

    Responses must be right-padded, and the last valid token of each
    response must be marked terminal. Padding positions receive zero.

    Args:
        rewards: Shaped token rewards, shape [B, T].
        values: Old value predictions, shape [B, T].
        dones: Terminal-token indicators, shape [B, T].
        response_mask: Valid response-token mask, shape [B, T].
        gamma: Discount factor in [0, 1].
        gae_lambda: GAE smoothing factor in [0, 1].

    Returns:
        A tuple of (advantages, returns), each with shape [B, T].
    """
    for name, value in (
        ("rewards", rewards),
        ("values", values),
        ("dones", dones),
        ("response_mask", response_mask),
    ):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")

        if value.ndim != 2:
            raise ValueError(f"{name} must have shape [B, T].")

    if rewards.shape != values.shape:
        raise ValueError("rewards and values must have identical shapes.")

    if dones.shape != rewards.shape or response_mask.shape != rewards.shape:
        raise ValueError("dones and response_mask must match rewards shape.")

    if rewards.device != values.device or dones.device != rewards.device:
        raise ValueError("All input tensors must be on the same device.")

    if response_mask.device != rewards.device:
        raise ValueError("response_mask must be on the same device.")

    if rewards.shape[1] == 0:
        raise ValueError("Response length must be greater than zero.")

    if not isinstance(gamma, (int, float)) or isinstance(gamma, bool):
        raise TypeError("gamma must be numeric.")

    if not isinstance(gae_lambda, (int, float)) or isinstance(gae_lambda, bool):
        raise TypeError("gae_lambda must be numeric.")

    if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be finite and between 0 and 1.")

    if not math.isfinite(gae_lambda) or not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gae_lambda must be finite and between 0 and 1.")

    if not torch.isfinite(rewards).all() or not torch.isfinite(values).all():
        raise ValueError("rewards and values must contain finite values.")

    if not torch.all((response_mask == 0) | (response_mask == 1)):
        raise ValueError("response_mask must contain only 0 and 1.")

    if not torch.all((dones == 0) | (dones == 1)):
        raise ValueError("dones must contain only 0 and 1.")

    mask = response_mask.bool()
    terminal = dones.bool()

    if not torch.all(mask.any(dim=1)):
        raise ValueError("Every response must contain at least one valid token.")

    # Enforce right padding: valid tokens cannot appear after padding.
    if mask.shape[1] > 1 and torch.any((~mask[:, :-1]) & mask[:, 1:]):
        raise ValueError("response_mask must be right-padded.")

    last_valid_indices = mask.long().sum(dim=1) - 1
    batch_indices = torch.arange(rewards.shape[0], device=rewards.device)

    if not torch.all(terminal[batch_indices, last_valid_indices]):
        raise ValueError("The last valid token of every response must be terminal.")

    # A terminal marker must only appear on a valid response token.
    if torch.any(terminal & ~mask):
        raise ValueError("dones cannot mark padding positions as terminal.")

    # This initial implementation treats each response as one episode.
    if torch.any(terminal.sum(dim=1) != 1):
        raise ValueError("Each response must contain exactly one terminal token.")

    rewards = rewards.detach()
    values = values.detach()

    batch_size, response_length = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(batch_size, device=rewards.device, dtype=rewards.dtype)

    for t in reversed(range(response_length)):
        valid = mask[:, t].to(dtype=rewards.dtype)

        if t + 1 < response_length:
            next_valid = mask[:, t + 1].to(dtype=rewards.dtype)
            next_values = values[:, t + 1]
        else:
            next_valid = torch.zeros_like(valid)
            next_values = torch.zeros_like(values[:, t])

        # No bootstrap or GAE propagation across terminal/padding boundaries.
        continuation = (
            valid
            * (1.0 - terminal[:, t].to(dtype=rewards.dtype))
            * next_valid
        )

        delta = (
            rewards[:, t]
            + gamma * continuation * next_values
            - valid * values[:, t]
        )

        last_gae = (
            delta
            + gamma * gae_lambda * continuation * last_gae
        )

        last_gae = last_gae * valid
        advantages[:, t] = last_gae

    returns = (advantages + values) * mask.to(dtype=values.dtype)

    return advantages.detach(), returns.detach()
