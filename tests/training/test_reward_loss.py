
"""Unit tests for pairwise reward loss."""

import pytest
import torch

from src.training.reward_loss import pairwise_reward_loss


def test_pairwise_reward_loss_returns_scalar():
    """Verify that pairwise reward loss returns a scalar."""
    chosen = torch.tensor([2.0, 3.0])
    rejected = torch.tensor([1.0, 1.5])

    loss = pairwise_reward_loss(chosen, rejected)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_pairwise_reward_loss_decreases_for_better_chosen_rewards():
    """Verify that larger chosen rewards produce a smaller loss."""
    chosen_better = torch.tensor([3.0, 4.0])
    rejected = torch.tensor([1.0, 1.0])

    chosen_worse = torch.tensor([1.0, 1.0])

    loss_better = pairwise_reward_loss(chosen_better, rejected)
    loss_worse = pairwise_reward_loss(chosen_worse, rejected)

    assert loss_better < loss_worse


def test_pairwise_reward_loss_for_equal_rewards():
    """Verify that equal rewards produce log(2) loss."""
    chosen = torch.tensor([2.0, 2.0])
    rejected = torch.tensor([2.0, 2.0])

    loss = pairwise_reward_loss(chosen, rejected)

    expected_loss = torch.log(torch.tensor(2.0))

    assert torch.allclose(loss, expected_loss)


def test_pairwise_reward_loss_supports_gradients():
    """Verify that gradients flow through both reward tensors."""
    chosen = torch.tensor(
        [2.0, 3.0],
        requires_grad=True,
    )
    rejected = torch.tensor(
        [1.0, 1.5],
        requires_grad=True,
    )

    loss = pairwise_reward_loss(chosen, rejected)
    loss.backward()

    assert chosen.grad is not None
    assert rejected.grad is not None

    assert torch.all(chosen.grad < 0)
    assert torch.all(rejected.grad > 0)


def test_pairwise_reward_loss_rejects_mismatched_shapes():
    """Verify that mismatched reward shapes raise ValueError."""
    chosen = torch.tensor([2.0, 3.0])
    rejected = torch.tensor([1.0])

    with pytest.raises(ValueError):
        pairwise_reward_loss(chosen, rejected)


def test_pairwise_reward_loss_rejects_empty_tensors():
    """Verify that empty reward tensors raise ValueError."""
    chosen = torch.tensor([])
    rejected = torch.tensor([])

    with pytest.raises(ValueError):
        pairwise_reward_loss(chosen, rejected)


def test_pairwise_reward_loss_rejects_invalid_dimensions():
    """Verify that reward tensors must be one-dimensional."""
    chosen = torch.tensor([[2.0, 3.0]])
    rejected = torch.tensor([[1.0, 1.5]])

    with pytest.raises(ValueError):
        pairwise_reward_loss(chosen, rejected)


def test_pairwise_reward_loss_rejects_non_finite_values():
    """Verify that NaN and infinity rewards are rejected."""
    chosen = torch.tensor([float("nan")])
    rejected = torch.tensor([1.0])

    with pytest.raises(ValueError):
        pairwise_reward_loss(chosen, rejected)
