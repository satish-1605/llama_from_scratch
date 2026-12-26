
"""Unit tests for the DPO training step."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from unittest.mock import Mock

import src.dpo.trainer as dpo_trainer


# --------------------------------------------------
# Dummy model
# --------------------------------------------------

class DummyLlamma(nn.Module):
    """Lightweight causal language model for DPO tests."""

    def __init__(self, vocab_size=16, hidden_size=8):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

        self.forward_calls = 0

    def forward(self, input_ids):
        """Return vocabulary logits for each input position."""
        self.forward_calls += 1

        hidden_states = self.embedding(input_ids)

        return self.lm_head(hidden_states)


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def models():
    """Create independent policy and reference models."""

    torch.manual_seed(42)

    policy = DummyLlamma()
    reference = DummyLlamma()

    reference.load_state_dict(policy.state_dict())

    policy.train()
    reference.eval()
    reference.requires_grad_(False)

    return policy, reference


@pytest.fixture
def dpo_batch():
    """Create a batch matching the DPO collator output."""

    return {
        "chosen_input_ids": torch.tensor([
            [1, 2, 3, 4, 0],
            [1, 2, 5, 6, 7],
        ]),

        "chosen_attention_mask": torch.tensor([
            [1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1],
        ]),

        "chosen_response_mask": torch.tensor([
            [0, 0, 1, 1, 0],
            [0, 0, 1, 1, 1],
        ]),

        "rejected_input_ids": torch.tensor([
            [1, 2, 8, 0],
            [1, 2, 9, 10],
        ]),

        "rejected_attention_mask": torch.tensor([
            [1, 1, 1, 0],
            [1, 1, 1, 1],
        ]),

        "rejected_response_mask": torch.tensor([
            [0, 0, 1, 0],
            [0, 0, 1, 1],
        ]),
    }


@pytest.fixture
def optimizer(models):
    """Create an optimizer for policy parameters only."""

    policy, _ = models

    return torch.optim.SGD(
        policy.parameters(),
        lr=0.01,
    )


@pytest.fixture
def patch_dpo_helpers(monkeypatch):
    """Provide differentiable test implementations of DPO helpers."""

    def fake_compute_sequence_log_probs(
        logits,
        input_ids,
        response_mask,
        attention_mask,
    ):
        """Calculate a simple differentiable masked log-probability."""

        shifted_logits = logits[:, :-1, :]
        shifted_labels = input_ids[:, 1:]

        shifted_response_mask = response_mask[:, 1:]
        shifted_attention_mask = attention_mask[:, 1:]

        log_probs = F.log_softmax(
            shifted_logits.float(),
            dim=-1,
        )

        token_log_probs = log_probs.gather(
            dim=-1,
            index=shifted_labels.unsqueeze(-1),
        ).squeeze(-1)

        valid_mask = (
            shifted_response_mask
            * shifted_attention_mask
        )

        sequence_log_probs = (
            token_log_probs * valid_mask
        ).sum(dim=-1)

        return sequence_log_probs, token_log_probs

    def fake_compute_dpo_loss(
        policy_chosen_logps,
        policy_rejected_logps,
        reference_chosen_logps,
        reference_rejected_logps,
        beta,
    ):
        """Calculate a differentiable DPO loss and reward metrics."""

        chosen_rewards = beta * (
            policy_chosen_logps - reference_chosen_logps
        )

        rejected_rewards = beta * (
            policy_rejected_logps - reference_rejected_logps
        )

        logits = chosen_rewards - rejected_rewards

        losses = -F.logsigmoid(logits)

        return losses, chosen_rewards, rejected_rewards

    monkeypatch.setattr(
        dpo_trainer,
        "compute_sequence_log_probs",
        fake_compute_sequence_log_probs,
    )

    monkeypatch.setattr(
        dpo_trainer,
        "compute_dpo_loss",
        fake_compute_dpo_loss,
    )


# --------------------------------------------------
# Helper
# --------------------------------------------------

def run_dpo_step(
    models,
    dpo_batch,
    optimizer,
    **kwargs,
):
    """Execute one DPO step using the test fixtures."""

    policy, reference = models

    return dpo_trainer.dpo_train_step(
        policy_model=policy,
        reference_model=reference,
        batch=dpo_batch,
        optimizer=optimizer,
        **kwargs,
    )


# --------------------------------------------------
# Basic execution
# --------------------------------------------------

def test_dpo_train_step_returns_metrics(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Training step should return all expected metrics."""

    metrics = run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    expected_keys = {
        "loss",
        "chosen_reward",
        "rejected_reward",
        "reward_margin",
        "reward_accuracy",
        "grad_norm",
        "learning_rate",
    }

    assert expected_keys.issubset(metrics.keys())

    for key in expected_keys:
        assert isinstance(metrics[key], float)


def test_dpo_train_step_returns_finite_loss(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Loss should be finite."""

    metrics = run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    assert torch.isfinite(torch.tensor(metrics["loss"]))


def test_dpo_train_step_executes_four_forward_passes(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Two policy and two reference forward passes are expected."""

    policy, reference = models

    run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    assert policy.forward_calls == 2
    assert reference.forward_calls == 2


# --------------------------------------------------
# Gradient behavior
# --------------------------------------------------

def test_policy_receives_gradients(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Policy parameters should receive gradients."""

    policy, _ = models

    run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    assert any(
        parameter.grad is not None
        for parameter in policy.parameters()
    )


def test_reference_does_not_receive_gradients(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Reference parameters must not receive gradients."""

    _, reference = models

    run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    assert all(
        parameter.grad is None
        for parameter in reference.parameters()
    )


# --------------------------------------------------
# Parameter updates
# --------------------------------------------------

def test_policy_parameters_are_updated(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Optimizer should update policy parameters."""

    policy, _ = models

    before = [
        parameter.detach().clone()
        for parameter in policy.parameters()
    ]

    run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    after = list(policy.parameters())

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, after)
    )


def test_reference_parameters_remain_unchanged(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Reference parameters must remain unchanged."""

    _, reference = models

    before = [
        parameter.detach().clone()
        for parameter in reference.parameters()
    ]

    run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    after = list(reference.parameters())

    for old, new in zip(before, after):
        assert torch.equal(old, new)


# --------------------------------------------------
# Model modes
# --------------------------------------------------

def test_policy_is_in_training_mode_after_step(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Policy should remain in training mode."""

    policy, _ = models

    run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    assert policy.training


def test_reference_remains_in_evaluation_mode(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Reference should remain in evaluation mode."""

    _, reference = models

    run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    assert not reference.training


# --------------------------------------------------
# Scheduler
# --------------------------------------------------

def test_scheduler_steps_once(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Scheduler should be stepped exactly once."""

    scheduler = Mock()

    run_dpo_step(
        models,
        dpo_batch,
        optimizer,
        scheduler=scheduler,
    )

    scheduler.step.assert_called_once()


def test_scheduler_is_optional(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Training should work without a scheduler."""

    metrics = run_dpo_step(
        models,
        dpo_batch,
        optimizer,
        scheduler=None,
    )

    assert "loss" in metrics


# --------------------------------------------------
# Hyperparameter validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "beta",
    [0, -0.1, -1.0],
)
def test_invalid_beta_raises_error(
    models,
    dpo_batch,
    optimizer,
    beta,
):
    """Beta must be strictly positive."""

    with pytest.raises(ValueError, match="beta"):
        run_dpo_step(
            models,
            dpo_batch,
            optimizer,
            beta=beta,
        )


@pytest.mark.parametrize(
    "max_grad_norm",
    [0, -1.0],
)
def test_invalid_max_grad_norm_raises_error(
    models,
    dpo_batch,
    optimizer,
    max_grad_norm,
):
    """Gradient clipping threshold must be positive."""

    with pytest.raises(ValueError, match="max_grad_norm"):
        run_dpo_step(
            models,
            dpo_batch,
            optimizer,
            max_grad_norm=max_grad_norm,
        )


# --------------------------------------------------
# Batch validation
# --------------------------------------------------

def test_invalid_batch_type_raises_error(
    models,
    optimizer,
):
    """Batch must be a dictionary."""

    policy, reference = models

    with pytest.raises(TypeError, match="batch"):
        dpo_trainer.dpo_train_step(
            policy,
            reference,
            [],
            optimizer,
        )


def test_missing_batch_field_raises_error(
    models,
    optimizer,
):
    """Missing batch fields should be rejected."""

    policy, reference = models

    with pytest.raises(ValueError, match="Missing DPO batch fields"):
        dpo_trainer.dpo_train_step(
            policy,
            reference,
            {},
            optimizer,
        )


def test_non_tensor_batch_field_raises_error(
    models,
    dpo_batch,
    optimizer,
):
    """Batch fields must be tensors."""

    policy, reference = models

    dpo_batch["chosen_input_ids"] = [1, 2, 3]

    with pytest.raises(TypeError, match="must be a tensor"):
        dpo_trainer.dpo_train_step(
            policy,
            reference,
            dpo_batch,
            optimizer,
        )


# --------------------------------------------------
# Reference model validation
# --------------------------------------------------

def test_reference_in_training_mode_is_rejected(
    models,
    dpo_batch,
    optimizer,
):
    """Reference model must be in evaluation mode."""

    policy, reference = models

    reference.train()

    with pytest.raises(ValueError, match="evaluation mode"):
        dpo_trainer.dpo_train_step(
            policy,
            reference,
            dpo_batch,
            optimizer,
        )


def test_trainable_reference_is_rejected(
    models,
    dpo_batch,
    optimizer,
):
    """Reference parameters must be frozen."""

    policy, reference = models

    reference.requires_grad_(True)

    with pytest.raises(ValueError, match="frozen"):
        dpo_trainer.dpo_train_step(
            policy,
            reference,
            dpo_batch,
            optimizer,
        )


def test_shared_policy_reference_parameters_are_rejected(
    dpo_batch,
):
    """Policy and reference must not share parameter objects."""

    policy = DummyLlamma()

    reference = policy

    optimizer = torch.optim.SGD(
        policy.parameters(),
        lr=0.01,
    )

    with pytest.raises(ValueError, match="independent"):
        dpo_trainer.dpo_train_step(
            policy,
            reference,
            dpo_batch,
            optimizer,
        )


# --------------------------------------------------
# Reward metrics
# --------------------------------------------------

def test_reward_margin_matches_reward_difference(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Reward margin should equal chosen minus rejected reward."""

    metrics = run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    expected_margin = (
        metrics["chosen_reward"]
        - metrics["rejected_reward"]
    )

    assert metrics["reward_margin"] == pytest.approx(
        expected_margin,
        abs=1e-6,
    )


def test_reward_accuracy_is_between_zero_and_one(
    models,
    dpo_batch,
    optimizer,
    patch_dpo_helpers,
):
    """Reward accuracy must be a valid proportion."""

    metrics = run_dpo_step(
        models,
        dpo_batch,
        optimizer,
    )

    assert 0.0 <= metrics["reward_accuracy"] <= 1.0
