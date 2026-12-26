
"""Tests for DPO policy and reference model initialization."""

import pytest
import torch
import torch.nn as nn

import src.dpo.trainer as dpo_trainer

from configs.model_config import ModelConfig


class DummyLlamma(nn.Module):
    """Lightweight model for testing DPO initialization."""

    def __init__(self, config):
        super().__init__()

        self.embedding = nn.Embedding(16, 8)
        self.linear = nn.Linear(8, 16)


@pytest.fixture
def model_config():
    """Return a valid model configuration."""
    return ModelConfig()


@pytest.fixture
def dummy_checkpoint(tmp_path):
    """Create a valid dummy SFT checkpoint."""

    model = DummyLlamma(None)

    checkpoint_path = tmp_path / "dummy_sft.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {},
            "scheduler_state_dict": None,
            "global_step": 100,
            "best_val_loss": 1.5,
            "rng_state": {},
            "config": {},
        },
        checkpoint_path,
    )

    return checkpoint_path


@pytest.fixture
def patched_model(monkeypatch):
    """Replace actual LLaMA with lightweight dummy model."""

    monkeypatch.setattr(
        dpo_trainer,
        "Llamma",
        DummyLlamma,
    )


# --------------------------------------------------
# Basic initialization
# --------------------------------------------------

def test_initializes_policy_and_reference(
    model_config,
    dummy_checkpoint,
    patched_model,
):
    """Both models should initialize successfully."""

    policy, reference = (
        dpo_trainer.initialize_policy_and_reference(
            model_config=model_config,
            checkpoint_path=dummy_checkpoint,
            device="cpu",
        )
    )

    assert isinstance(policy, DummyLlamma)
    assert isinstance(reference, DummyLlamma)


def test_models_have_identical_initial_weights(
    model_config,
    dummy_checkpoint,
    patched_model,
):
    """Both models should initially have identical parameters."""

    policy, reference = (
        dpo_trainer.initialize_policy_and_reference(
            model_config,
            dummy_checkpoint,
            "cpu",
        )
    )

    for name, policy_param in policy.named_parameters():

        reference_param = dict(
            reference.named_parameters()
        )[name]

        assert torch.equal(
            policy_param,
            reference_param,
        )


# --------------------------------------------------
# Gradient configuration
# --------------------------------------------------

def test_policy_parameters_are_trainable(
    model_config,
    dummy_checkpoint,
    patched_model,
):
    """All policy parameters should be trainable."""

    policy, _ = (
        dpo_trainer.initialize_policy_and_reference(
            model_config,
            dummy_checkpoint,
            "cpu",
        )
    )

    assert all(
        parameter.requires_grad
        for parameter in policy.parameters()
    )


def test_reference_parameters_are_frozen(
    model_config,
    dummy_checkpoint,
    patched_model,
):
    """Reference parameters must not require gradients."""

    _, reference = (
        dpo_trainer.initialize_policy_and_reference(
            model_config,
            dummy_checkpoint,
            "cpu",
        )
    )

    assert all(
        not parameter.requires_grad
        for parameter in reference.parameters()
    )


# --------------------------------------------------
# Model modes
# --------------------------------------------------

def test_policy_is_in_training_mode(
    model_config,
    dummy_checkpoint,
    patched_model,
):
    """Policy should be in training mode."""

    policy, _ = (
        dpo_trainer.initialize_policy_and_reference(
            model_config,
            dummy_checkpoint,
            "cpu",
        )
    )

    assert policy.training


def test_reference_is_in_evaluation_mode(
    model_config,
    dummy_checkpoint,
    patched_model,
):
    """Reference should be in evaluation mode."""

    _, reference = (
        dpo_trainer.initialize_policy_and_reference(
            model_config,
            dummy_checkpoint,
            "cpu",
        )
    )

    assert not reference.training


# --------------------------------------------------
# Parameter independence
# --------------------------------------------------

def test_models_do_not_share_parameter_storage(
    model_config,
    dummy_checkpoint,
    patched_model,
):
    """Policy and reference must have independent storage."""

    policy, reference = (
        dpo_trainer.initialize_policy_and_reference(
            model_config,
            dummy_checkpoint,
            "cpu",
        )
    )

    for name, policy_param in policy.named_parameters():

        reference_param = dict(
            reference.named_parameters()
        )[name]

        assert (
            policy_param.data_ptr()
            != reference_param.data_ptr()
        )


def test_policy_updates_do_not_change_reference(
    model_config,
    dummy_checkpoint,
    patched_model,
):
    """Policy updates must not modify reference parameters."""

    policy, reference = (
        dpo_trainer.initialize_policy_and_reference(
            model_config,
            dummy_checkpoint,
            "cpu",
        )
    )

    reference_before = {
        name: parameter.detach().clone()
        for name, parameter in reference.named_parameters()
    }

    with torch.no_grad():

        for parameter in policy.parameters():
            parameter.add_(1.0)

    for name, parameter in reference.named_parameters():

        assert torch.equal(
            parameter,
            reference_before[name],
        )


# --------------------------------------------------
# Checkpoint validation
# --------------------------------------------------

def test_missing_checkpoint_raises_error(
    model_config,
    tmp_path,
):
    """Missing checkpoint should raise FileNotFoundError."""

    with pytest.raises(FileNotFoundError):

        dpo_trainer.initialize_policy_and_reference(
            model_config,
            tmp_path / "missing.pt",
            "cpu",
        )


def test_missing_model_state_dict_raises_error(
    model_config,
    tmp_path,
):
    """Missing model_state_dict should raise KeyError."""

    path = tmp_path / "invalid.pt"

    torch.save(
        {"optimizer_state_dict": {}},
        path,
    )

    with pytest.raises(
        KeyError,
        match="model_state_dict",
    ):

        dpo_trainer.initialize_policy_and_reference(
            model_config,
            path,
            "cpu",
        )


def test_invalid_checkpoint_format_raises_error(
    model_config,
    tmp_path,
):
    """Non-dictionary checkpoint should be rejected."""

    path = tmp_path / "invalid.pt"

    torch.save([1, 2, 3], path)

    with pytest.raises(
        ValueError,
        match="dictionary",
    ):

        dpo_trainer.initialize_policy_and_reference(
            model_config,
            path,
            "cpu",
        )


def test_empty_model_state_dict_raises_error(
    model_config,
    tmp_path,
):
    """Empty model state dictionary should be rejected."""

    path = tmp_path / "empty.pt"

    torch.save(
        {"model_state_dict": {}},
        path,
    )

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):

        dpo_trainer.initialize_policy_and_reference(
            model_config,
            path,
            "cpu",
        )


# --------------------------------------------------
# Input validation
# --------------------------------------------------

def test_invalid_model_config_raises_error(
    dummy_checkpoint,
):
    """Invalid model configuration should be rejected."""

    with pytest.raises(
        TypeError,
        match="ModelConfig",
    ):

        dpo_trainer.initialize_policy_and_reference(
            {},
            dummy_checkpoint,
            "cpu",
        )


def test_invalid_device_type_raises_error(
    model_config,
    dummy_checkpoint,
):
    """Invalid device type should be rejected."""

    with pytest.raises(
        TypeError,
        match="device",
    ):

        dpo_trainer.initialize_policy_and_reference(
            model_config,
            dummy_checkpoint,
            123,
        )


def test_invalid_checkpoint_path_type_raises_error(
    model_config,
):
    """Invalid checkpoint path type should be rejected."""

    with pytest.raises(
        TypeError,
        match="checkpoint_path",
    ):

        dpo_trainer.initialize_policy_and_reference(
            model_config,
            123,
            "cpu",
        )


def test_incompatible_checkpoint_weights_raise_error(
    model_config,
    tmp_path,
    patched_model,
):
    """Architecture mismatch must not be silently accepted."""

    incompatible_model = nn.Linear(4, 4)

    path = tmp_path / "incompatible.pt"

    torch.save(
        {
            "model_state_dict": incompatible_model.state_dict()
        },
        path,
    )

    with pytest.raises(RuntimeError):

        dpo_trainer.initialize_policy_and_reference(
            model_config,
            path,
            "cpu",
        )
