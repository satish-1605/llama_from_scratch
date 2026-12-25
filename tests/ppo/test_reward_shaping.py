
"""Unit tests for PPO reward shaping utilities."""

import pytest
import torch

from src.rlhf_ppo.reward_shaping import (
    build_ppo_rewards,
    compute_token_kl,
)


def test_compute_token_kl():
    """Test sampled token-level KL calculation."""
    old = torch.tensor([[ -1.0, -2.0, -3.0 ]])
    ref = torch.tensor([[ -1.5, -1.0, -2.0 ]])
    mask = torch.tensor([[1, 1, 1]])

    kl = compute_token_kl(old, ref, mask)

    expected = torch.tensor([[0.5, -1.0, -1.0]])
    assert torch.allclose(kl, expected)


def test_compute_token_kl_masks_padding():
    """Test that padding positions receive zero KL."""
    old = torch.tensor([[-1.0, -2.0, -3.0]])
    ref = torch.tensor([[-1.5, -1.0, -2.0]])
    mask = torch.tensor([[1, 1, 0]])

    kl = compute_token_kl(old, ref, mask)

    assert kl[0, 2].item() == 0.0


def test_build_ppo_rewards_adds_rm_score_to_last_token():
    """Test that the RM score is added only to the last valid token."""
    old = torch.tensor([[-1.0, -2.0, -3.0]])
    ref = torch.tensor([[-1.5, -1.0, -2.0]])
    mask = torch.tensor([[1, 1, 1]])
    rm_scores = torch.tensor([2.0])

    rewards = build_ppo_rewards(
        rm_scores, old, ref, mask, beta=0.1
    )

    expected = torch.tensor([[-0.05, 0.1, 2.1]])
    assert torch.allclose(rewards, expected)


def test_build_ppo_rewards_handles_right_padding():
    """Test reward placement for variable-length responses."""
    old = torch.tensor([
        [-1.0, -2.0, -3.0],
        [-1.0, -2.0, -3.0],
    ])
    ref = torch.tensor([
        [-1.5, -1.0, -2.0],
        [-1.5, -1.0, -2.0],
    ])
    mask = torch.tensor([
        [1, 1, 1],
        [1, 1, 0],
    ])
    rm_scores = torch.tensor([2.0, 3.0])

    rewards = build_ppo_rewards(
        rm_scores, old, ref, mask, beta=0.1
    )

    expected = torch.tensor([
        [-0.05, 0.1, 2.1],
        [-0.05, 3.1, 0.0],
    ])

    assert torch.allclose(rewards, expected)


def test_build_ppo_rewards_rejects_empty_response():
    """Test that empty response sequences are rejected."""
    old = torch.zeros(2, 3)
    ref = torch.zeros(2, 3)
    mask = torch.tensor([[1, 1, 0], [0, 0, 0]])
    scores = torch.tensor([1.0, 2.0])

    with pytest.raises(ValueError):
        build_ppo_rewards(scores, old, ref, mask, beta=0.1)


@pytest.mark.parametrize("beta", [-0.1, float("nan"), float("inf")])
def test_build_ppo_rewards_rejects_invalid_beta(beta):
    """Test that invalid KL coefficients are rejected."""
    old = torch.zeros(1, 2)
    ref = torch.zeros(1, 2)
    mask = torch.ones(1, 2)
    scores = torch.ones(1)

    with pytest.raises(ValueError):
        build_ppo_rewards(scores, old, ref, mask, beta=beta)


def test_build_ppo_rewards_returns_detached_tensor():
    """Test that shaped rewards do not participate in autograd."""
    old = torch.randn(2, 3, requires_grad=True)
    ref = torch.randn(2, 3, requires_grad=True)
    mask = torch.ones(2, 3)
    scores = torch.randn(2, requires_grad=True)

    rewards = build_ppo_rewards(
        scores, old, ref, mask, beta=0.1
    )

    assert not rewards.requires_grad
