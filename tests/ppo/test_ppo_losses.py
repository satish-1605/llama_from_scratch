
"""Unit tests for PPO loss calculations."""

import pytest
import torch

from src.rlhf_ppo.losses import compute_ppo_losses


def _loss_inputs():
    """Create a small deterministic PPO test batch."""
    return {
        "new_log_probs": torch.tensor([[-1.0, -2.0]]),
        "old_log_probs": torch.tensor([[-1.0, -2.0]]),
        "advantages": torch.tensor([[1.0, -1.0]]),
        "predicted_values": torch.tensor([[1.0, 2.0]]),
        "returns": torch.tensor([[2.0, 0.0]]),
        "entropy": torch.tensor([[0.5, 1.5]]),
        "response_mask": torch.tensor([[1, 1]]),
    }


def test_compute_ppo_losses_returns_expected_components():
    """Test policy, value, entropy, and combined losses."""
    result = compute_ppo_losses(**_loss_inputs())

    assert torch.allclose(result["policy_loss"], torch.tensor(0.0))
    assert torch.allclose(result["value_loss"], torch.tensor(1.25))
    assert torch.allclose(result["entropy"], torch.tensor(1.0))
    assert torch.allclose(result["total_loss"], torch.tensor(0.615))


def test_policy_loss_uses_clipped_objective():
    """Test clipping of a positive-advantage importance ratio."""
    inputs = _loss_inputs()
    inputs["new_log_probs"] = torch.tensor([[torch.log(torch.tensor(1.5)).item(), -2.0]])
    inputs["old_log_probs"] = torch.zeros(1, 2)
    inputs["advantages"] = torch.tensor([[1.0, 0.0]])
    inputs["response_mask"] = torch.tensor([[1, 0]])

    result = compute_ppo_losses(**inputs, clip_epsilon=0.2)

    assert torch.allclose(result["policy_loss"], torch.tensor(-1.2), atol=1e-5)
    assert torch.allclose(result["clip_fraction"], torch.tensor(1.0))


def test_losses_ignore_padding_positions():
    """Test that padded positions do not affect loss calculations."""
    inputs = _loss_inputs()
    inputs["response_mask"] = torch.tensor([[1, 0]])

    result = compute_ppo_losses(**inputs)

    assert torch.allclose(result["policy_loss"], torch.tensor(-1.0))
    assert torch.allclose(result["value_loss"], torch.tensor(0.5))
    assert torch.allclose(result["entropy"], torch.tensor(0.5))
    assert torch.allclose(result["clip_fraction"], torch.tensor(0.0))


def test_policy_loss_supports_gradient_flow():
    """Test that policy loss propagates gradients to current log-probabilities."""
    inputs = _loss_inputs()
    inputs["new_log_probs"] = torch.tensor(
        [[-0.8, -2.2]], requires_grad=True
    )

    result = compute_ppo_losses(**inputs)
    result["total_loss"].backward()

    assert inputs["new_log_probs"].grad is not None
    assert torch.isfinite(inputs["new_log_probs"].grad).all()


def test_invalid_clip_epsilon_is_rejected():
    """Test that invalid clipping thresholds are rejected."""
    with pytest.raises(ValueError):
        compute_ppo_losses(**_loss_inputs(), clip_epsilon=1.0)


def test_empty_response_batch_is_rejected():
    """Test that every sequence must contain a valid response token."""
    inputs = _loss_inputs()
    inputs["response_mask"] = torch.zeros(1, 2)

    with pytest.raises(ValueError):
        compute_ppo_losses(**inputs)


def test_loss_output_contains_expected_metrics():
    """Test the returned loss and diagnostic keys."""
    result = compute_ppo_losses(**_loss_inputs())

    expected_keys = {
        "total_loss",
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
    }

    assert set(result.keys()) == expected_keys
    assert all(torch.isfinite(value) for value in result.values())
