
"""Tests for the Direct Preference Optimization loss."""

import math

import pytest
import torch
import torch.nn.functional as F

from src.dpo.dpo_loss import compute_dpo_loss


def test_computes_dpo_loss_correctly():
    """DPO loss should match its mathematical definition."""
    beta = 0.1

    policy_chosen = torch.tensor([-2.0, -1.5])
    policy_rejected = torch.tensor([-3.0, -2.5])

    reference_chosen = torch.tensor([-2.5, -2.0])
    reference_rejected = torch.tensor([-2.8, -2.8])

    losses, chosen_rewards, rejected_rewards = compute_dpo_loss(
        policy_chosen,
        policy_rejected,
        reference_chosen,
        reference_rejected,
        beta=beta,
    )

    expected_chosen_rewards = beta * (policy_chosen - reference_chosen)
    expected_rejected_rewards = beta * (policy_rejected - reference_rejected)

    expected_logits = expected_chosen_rewards - expected_rejected_rewards
    expected_losses = -F.logsigmoid(expected_logits)

    assert torch.allclose(chosen_rewards, expected_chosen_rewards)
    assert torch.allclose(rejected_rewards, expected_rejected_rewards)
    assert torch.allclose(losses, expected_losses)


def test_returns_per_example_losses():
    """The function should return one loss and reward per batch item."""
    batch_size = 4

    values = torch.randn(batch_size)

    losses, chosen_rewards, rejected_rewards = compute_dpo_loss(
        values,
        values - 1.0,
        values - 0.5,
        values - 0.2,
    )

    assert losses.shape == (batch_size,)
    assert chosen_rewards.shape == (batch_size,)
    assert rejected_rewards.shape == (batch_size,)


def test_lower_loss_when_policy_prefers_chosen_response():
    """Stronger relative preference for chosen responses should lower loss."""
    reference_chosen = torch.tensor([-2.0])
    reference_rejected = torch.tensor([-2.0])

    # Policy assigns a relatively higher probability to chosen response.
    good_policy_chosen = torch.tensor([-1.0])
    good_policy_rejected = torch.tensor([-3.0])

    # Policy assigns a relatively higher probability to rejected response.
    bad_policy_chosen = torch.tensor([-3.0])
    bad_policy_rejected = torch.tensor([-1.0])

    good_loss, _, _ = compute_dpo_loss(
        good_policy_chosen,
        good_policy_rejected,
        reference_chosen,
        reference_rejected,
    )

    bad_loss, _, _ = compute_dpo_loss(
        bad_policy_chosen,
        bad_policy_rejected,
        reference_chosen,
        reference_rejected,
    )

    assert good_loss.item() < bad_loss.item()


def test_zero_log_ratio_difference_gives_log_two_loss():
    """Equal chosen and rejected relative log ratios give -log(0.5)."""
    policy_chosen = torch.tensor([-2.0])
    policy_rejected = torch.tensor([-3.0])

    reference_chosen = torch.tensor([-1.0])
    reference_rejected = torch.tensor([-2.0])

    losses, _, _ = compute_dpo_loss(
        policy_chosen,
        policy_rejected,
        reference_chosen,
        reference_rejected,
    )

    assert torch.allclose(
        losses,
        torch.tensor([math.log(2.0)]),
        atol=1e-6,
    )


def test_gradients_flow_through_policy_log_probs():
    """Policy log probabilities should receive gradients."""
    policy_chosen = torch.tensor([-2.0], requires_grad=True)
    policy_rejected = torch.tensor([-3.0], requires_grad=True)

    reference_chosen = torch.tensor([-2.5])
    reference_rejected = torch.tensor([-2.5])

    losses, _, _ = compute_dpo_loss(
        policy_chosen,
        policy_rejected,
        reference_chosen,
        reference_rejected,
    )

    losses.mean().backward()

    assert policy_chosen.grad is not None
    assert policy_rejected.grad is not None
    assert torch.isfinite(policy_chosen.grad).all()
    assert torch.isfinite(policy_rejected.grad).all()


@pytest.mark.parametrize("beta", [0.0, -0.1, float("inf"), float("nan")])
def test_rejects_invalid_beta(beta):
    """Beta must be positive and finite."""
    values = torch.tensor([-1.0])

    with pytest.raises(ValueError, match="beta"):
        compute_dpo_loss(
            values,
            values,
            values,
            values,
            beta=beta,
        )


def test_rejects_mismatched_batch_shapes():
    """All four log-probability tensors must have matching shapes."""
    with pytest.raises(ValueError, match="matching shapes"):
        compute_dpo_loss(
            torch.tensor([-1.0, -2.0]),
            torch.tensor([-2.0]),
            torch.tensor([-1.0, -2.0]),
            torch.tensor([-2.0, -3.0]),
        )


def test_rejects_non_finite_log_probabilities():
    """NaN or infinite log probabilities should be rejected."""
    with pytest.raises(ValueError, match="finite values"):
        compute_dpo_loss(
            torch.tensor([float("nan")]),
            torch.tensor([-2.0]),
            torch.tensor([-1.0]),
            torch.tensor([-2.0]),
        )


def test_rejects_non_vector_inputs():
    """Log-probability inputs must be one-dimensional."""
    values = torch.tensor([[-1.0, -2.0]])

    with pytest.raises(ValueError, match=r"shape \[B\]"):
        compute_dpo_loss(values, values, values, values)
