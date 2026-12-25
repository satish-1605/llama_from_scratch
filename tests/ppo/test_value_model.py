
"""Tests for the PPO Value Model."""

import pytest
import torch

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.rlhf_ppo.value_model import ValueHead, ValueModel


@pytest.fixture
def value_model():
    """Create a small Value Model for testing."""
    config = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        num_layers=2,
        num_attn_heads=4,
        num_kv_heads=2,
        intermediate_size=128,
        max_seq_len=32,
    )

    backbone = Llamma(config)

    return ValueModel(backbone)


def test_value_head_output_shape():
    """Value head should return one scalar per token."""
    head = ValueHead(hidden_size=64)

    hidden_states = torch.randn(2, 10, 64)

    values = head(hidden_states)

    assert values.shape == (2, 10)


def test_value_model_output_shape(value_model):
    """Value model should preserve batch and sequence dimensions."""
    input_ids = torch.randint(0, 128, (2, 12))

    values = value_model(input_ids)

    assert values.shape == (2, 12)


def test_value_model_outputs_finite_values(value_model):
    """Value predictions should contain finite values."""
    input_ids = torch.randint(0, 128, (2, 12))

    values = value_model(input_ids)

    assert torch.isfinite(values).all()


def test_value_model_supports_gradient_flow(value_model):
    """Gradients should reach the backbone and value head."""
    input_ids = torch.randint(0, 128, (2, 12))

    values = value_model(input_ids)

    loss = values.square().mean()
    loss.backward()

    assert value_model.value_head.projection.weight.grad is not None

    backbone_has_gradient = any(
        parameter.grad is not None
        for parameter in value_model.backbone.parameters()
    )

    assert backbone_has_gradient


def test_value_head_rejects_invalid_dimensions():
    """Value head should reject invalid input dimensions."""
    head = ValueHead(hidden_size=64)

    with pytest.raises(ValueError):
        head(torch.randn(2, 64))


def test_value_model_rejects_invalid_input_shape(value_model):
    """Value model should reject inputs that are not [B, T]."""
    with pytest.raises(ValueError):
        value_model(torch.randint(0, 128, (2, 3, 4)))
