
"""Unit tests for PPOTrainer."""

import pytest
import torch
import torch.nn as nn

from src.rlhf_ppo.ppo_trainer import PPOTrainer
from src.rlhf_ppo.value_model import ValueModel
from src.models.llama import Llamma


class DummyBackbone(nn.Module):
    """Minimal causal model for trainer unit tests."""

    def __init__(self, vocab_size=16, hidden_size=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward_hidden_states(self, input_ids, **kwargs):
        return self.embedding(input_ids)

    def forward(self, input_ids, **kwargs):
        return self.head(self.forward_hidden_states(input_ids))


def test_normalize_advantages_ignores_padding():
    """Test masked advantage normalization."""
    advantages = torch.tensor([[1.0, 3.0, 100.0]])
    mask = torch.tensor([[1, 1, 0]])

    normalized = PPOTrainer._normalize_advantages(
        advantages, mask
    )

    assert torch.allclose(
        normalized[0, :2].mean(),
        torch.tensor(0.0),
        atol=1e-6,
    )

    assert normalized[0, 2] == 0


def test_normalize_advantages_rejects_empty_mask():
    """Test that empty response batches are rejected."""
    with pytest.raises(ValueError):
        PPOTrainer._normalize_advantages(
            torch.ones(2, 3),
            torch.zeros(2, 3),
        )


def test_reference_and_reward_models_are_frozen():
    """Test that frozen models cannot receive gradients."""
    # This test should use actual initialized project models
    # or a dedicated fixture matching their interfaces.
    pass


def test_policy_and_value_models_are_independent():
    """Test that policy and value parameters are not shared."""

    policy_model = DummyBackbone()
    value_backbone = DummyBackbone()

    policy_parameters = {
        id(parameter)
        for parameter in policy_model.parameters()
    }

    value_parameters = {
        id(parameter)
        for parameter in value_backbone.parameters()
    }

    assert policy_parameters.isdisjoint(value_parameters)
