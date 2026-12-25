
"""Unit tests for PPO Generalized Advantage Estimation."""

import pytest
import torch

from src.rlhf_ppo.gae import compute_gae


def test_compute_gae_simple_episode():
    """Test GAE on a three-token terminal episode."""
    rewards = torch.tensor([[1.0, 1.0, 1.0]])
    values = torch.tensor([[0.5, 0.6, 0.7]])
    dones = torch.tensor([[0, 0, 1]])
    mask = torch.tensor([[1, 1, 1]])

    advantages, returns = compute_gae(
        rewards, values, dones, mask,
        gamma=1.0, gae_lambda=1.0,
    )

    assert torch.allclose(
        advantages, torch.tensor([[2.5, 1.4, 0.3]])
    )
    assert torch.allclose(
        returns, torch.tensor([[3.0, 2.0, 1.0]])
    )


def test_compute_gae_handles_right_padding():
    """Test that padding does not affect valid-token advantages."""
    rewards = torch.tensor([
        [1.0, 1.0, 1.0],
        [1.0, 2.0, 0.0],
    ])
    values = torch.tensor([
        [0.5, 0.6, 0.7],
        [0.5, 0.6, 0.0],
    ])
    dones = torch.tensor([
        [0, 0, 1],
        [0, 1, 0],
    ])
    mask = torch.tensor([
        [1, 1, 1],
        [1, 1, 0],
    ])

    advantages, returns = compute_gae(
        rewards, values, dones, mask,
        gamma=1.0, gae_lambda=1.0,
    )

    expected_advantages = torch.tensor([
        [2.5, 1.4, 0.3],
        [2.5, 1.4, 0.0],
    ])
    expected_returns = torch.tensor([
        [3.0, 2.0, 1.0],
        [3.0, 2.0, 0.0],
    ])

    assert torch.allclose(advantages, expected_advantages)
    assert torch.allclose(returns, expected_returns)


def test_compute_gae_respects_discount_factors():
    """Test GAE with discounting and lambda."""
    rewards = torch.tensor([[1.0, 1.0]])
    values = torch.tensor([[0.0, 0.0]])
    dones = torch.tensor([[0, 1]])
    mask = torch.tensor([[1, 1]])

    advantages, _ = compute_gae(
        rewards, values, dones, mask,
        gamma=0.5, gae_lambda=1.0,
    )

    assert torch.allclose(
        advantages, torch.tensor([[1.5, 1.0]])
    )


def test_compute_gae_returns_detached_tensors():
    """Test that GAE outputs are detached from autograd."""
    rewards = torch.randn(1, 3, requires_grad=True)
    values = torch.randn(1, 3, requires_grad=True)
    dones = torch.tensor([[0, 0, 1]])
    mask = torch.ones(1, 3)

    advantages, returns = compute_gae(
        rewards, values, dones, mask
    )

    assert not advantages.requires_grad
    assert not returns.requires_grad


def test_compute_gae_rejects_non_terminal_last_token():
    """Test that the last valid response token must be terminal."""
    rewards = torch.ones(1, 3)
    values = torch.zeros(1, 3)
    dones = torch.tensor([[0, 0, 0]])
    mask = torch.ones(1, 3)

    with pytest.raises(ValueError):
        compute_gae(rewards, values, dones, mask)


def test_compute_gae_rejects_non_right_padded_mask():
    """Test that valid tokens cannot follow padding."""
    rewards = torch.ones(1, 3)
    values = torch.zeros(1, 3)
    dones = torch.tensor([[0, 0, 1]])
    mask = torch.tensor([[1, 0, 1]])

    with pytest.raises(ValueError):
        compute_gae(rewards, values, dones, mask)


@pytest.mark.parametrize("gamma", [-0.1, 1.1, float("nan")])
def test_compute_gae_rejects_invalid_gamma(gamma):
    """Test invalid discount factors."""
    with pytest.raises(ValueError):
        compute_gae(
            torch.ones(1, 2),
            torch.zeros(1, 2),
            torch.tensor([[0, 1]]),
            torch.ones(1, 2),
            gamma=gamma,
        )
