
"""Unit tests for PPO rollout collection."""

import pytest
import torch
import torch.nn as nn

from src.rlhf_ppo.rollout import (
    collect_rollouts,
    _get_response_log_probs,
)


class DummyBackbone(nn.Module):
    """Minimal LLaMA-compatible backbone for testing."""

    def __init__(self, vocab_size=16, hidden_size=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward_hidden_states(self, input_ids, **kwargs):
        return self.embedding(input_ids)

    def forward(self, input_ids, **kwargs):
        return self.head(self.forward_hidden_states(input_ids))


class DummyValueModel(nn.Module):
    """Minimal Value Model for rollout tests."""

    def __init__(self):
        super().__init__()
        self.backbone = DummyBackbone()
        self.head = nn.Linear(8, 1)

    def forward(self, input_ids):
        return self.head(
            self.backbone.forward_hidden_states(input_ids)
        ).squeeze(-1)


class DummyRewardModel(nn.Module):
    """Minimal Reward Model returning one score per sequence."""

    def __init__(self):
        super().__init__()
        self.backbone = DummyBackbone()
        self.head = nn.Linear(8, 1)

    def forward(self, input_ids, attention_mask=None):
        hidden = self.backbone.forward_hidden_states(input_ids)

        if attention_mask is None:
            last = hidden[:, -1]
        else:
            indices = attention_mask.sum(dim=1) - 1
            last = hidden[
                torch.arange(hidden.shape[0]),
                indices,
            ]

        return self.head(last).squeeze(-1)


def test_response_log_probs_shape():
    """Test selected-token log probability calculation."""
    model = DummyBackbone()

    input_ids = torch.randint(0, 16, (1, 6))
    response_ids = input_ids[:, 3:]

    log_probs = _get_response_log_probs(
        model,
        input_ids,
        prompt_length=3,
        response_ids=response_ids,
    )

    assert log_probs.shape == (1, 3)
    assert torch.isfinite(log_probs).all()


def test_response_log_probs_alignment():
    """Verify that each response token uses its preceding position's logits."""
    model = DummyBackbone()

    input_ids = torch.randint(0, 16, (1, 6))
    response_ids = input_ids[:, 3:]

    logits = model(input_ids)
    selected_logits = logits[:, 2:5, :]

    expected = torch.log_softmax(
        selected_logits.float(), dim=-1
    ).gather(
        -1, response_ids.unsqueeze(-1)
    ).squeeze(-1)

    actual = _get_response_log_probs(
        model, input_ids, 3, response_ids
    )

    assert torch.allclose(actual, expected)


def test_collect_rollouts_shapes():
    """Test shapes of the complete rollout batch."""
    policy = DummyBackbone()
    reference = DummyBackbone()
    reward = DummyRewardModel()
    value = DummyValueModel()

    prompts = torch.tensor([
        [1, 2, 3],
        [4, 5, 6],
    ])

    batch = collect_rollouts(
        policy_model=policy,
        reference_model=reference,
        reward_model=reward,
        value_model=value,
        prompts=prompts,
        eos_token_id=15,
        max_new_tokens=3,
    )

    assert batch.response_ids.shape[0] == 2
    assert batch.response_mask.shape == batch.response_ids.shape
    assert batch.old_log_probs.shape == batch.response_ids.shape
    assert batch.ref_log_probs.shape == batch.response_ids.shape
    assert batch.old_values.shape == batch.response_ids.shape
    assert batch.dones.shape == batch.response_ids.shape
    assert batch.rm_scores.shape == (2,)


def test_collect_rollouts_masks_and_terminal_flags():
    """Test that response padding and terminal positions are correct."""
    policy = DummyBackbone()
    reference = DummyBackbone()
    reward = DummyRewardModel()
    value = DummyValueModel()

    prompts = torch.tensor([[1, 2, 3]])

    batch = collect_rollouts(
        policy,
        reference,
        reward,
        value,
        prompts,
        eos_token_id=15,
        max_new_tokens=2,
    )

    assert batch.response_mask.sum() >= 1
    assert batch.dones.sum() == 1

    last_index = batch.response_mask.sum(dim=1) - 1

    assert batch.dones[0, last_index[0]] == 1


def test_rollout_models_are_restored_to_original_modes():
    """Test that model training/evaluation modes are restored."""
    policy = DummyBackbone()
    reference = DummyBackbone()
    reward = DummyRewardModel()
    value = DummyValueModel()

    policy.train()
    reference.eval()
    reward.train()
    value.train()

    collect_rollouts(
        policy,
        reference,
        reward,
        value,
        torch.tensor([[1, 2, 3]]),
        eos_token_id=15,
        max_new_tokens=2,
    )

    assert policy.training
    assert not reference.training
    assert reward.training
    assert value.training


def test_invalid_prompt_shape():
    """Test that invalid prompt dimensions are rejected."""
    with pytest.raises(ValueError):
        collect_rollouts(
            DummyBackbone(),
            DummyBackbone(),
            DummyRewardModel(),
            DummyValueModel(),
            torch.ones(2, 3, 4),
            eos_token_id=15,
        )
