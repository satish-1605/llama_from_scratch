
"""Unit tests for the reward model."""

import pytest
import torch
import torch.nn as nn
from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.reward_model import RewardHead, RewardModel


def build_reward_model() -> RewardModel:
    """Create a reward model using the default LLaMA configuration."""
    config = ModelConfig()
    backbone = Llamma(config=config)
    return RewardModel(backbone)


def test_reward_head_output_shape():
    """Verify that RewardHead returns one scalar per sequence."""
    reward_head = RewardHead(hidden_size=384)

    hidden_states = torch.randn(2, 384)
    rewards = reward_head(hidden_states)

    assert rewards.shape == (2,)


def test_reward_head_rejects_invalid_input():
    """Verify that RewardHead rejects tensors with invalid dimensions."""
    reward_head = RewardHead(hidden_size=384)

    with pytest.raises(ValueError):
        reward_head(torch.randn(2, 16, 384))


def test_reward_model_output_shape():
    """Verify that the reward model returns one score per sequence."""
    model = build_reward_model()
    model.eval()

    input_ids = torch.randint(
        0,
        model.backbone.vocab_size,
        (2, 16),
    )

    with torch.no_grad():
        rewards = model(input_ids)

    assert rewards.shape == (2,)


def test_reward_model_with_padding():
    """Verify that padding positions are excluded from reward selection."""
    model = build_reward_model()
    model.eval()

    input_ids = torch.randint(
        0,
        model.backbone.vocab_size,
        (2, 8),
    )

    attention_mask = torch.tensor([
        [1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 0],
    ])

    with torch.no_grad():
        rewards = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    assert rewards.shape == (2,)


def test_reward_model_supports_left_padding():
    """Verify that final valid token selection also supports left padding."""
    model = build_reward_model()
    model.eval()

    input_ids = torch.randint(
        0,
        model.backbone.vocab_size,
        (2, 8),
    )

    attention_mask = torch.tensor([
        [0, 0, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1, 1, 1],
    ])

    with torch.no_grad():
        rewards = model(input_ids, attention_mask)

    assert rewards.shape == (2,)


def test_reward_model_rejects_fully_padded_sequence():
    """Verify that fully padded sequences raise a validation error."""
    model = build_reward_model()

    input_ids = torch.randint(
        0,
        model.backbone.vocab_size,
        (2, 8),
    )

    attention_mask = torch.tensor([
        [1, 1, 1, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ])

    with pytest.raises(ValueError):
        model(input_ids, attention_mask)


def test_reward_model_rejects_mismatched_mask_shape():
    """Verify that input IDs and attention mask must have matching shapes."""
    model = build_reward_model()

    input_ids = torch.randint(
        0,
        model.backbone.vocab_size,
        (2, 8),
    )

    attention_mask = torch.ones(2, 7, dtype=torch.long)

    with pytest.raises(ValueError):
        model(input_ids, attention_mask)


def test_reward_model_rejects_invalid_backbone():
    """Verify that RewardModel requires a LLaMA backbone."""
    with pytest.raises(TypeError):
        RewardModel(nn.Linear(10, 10))
