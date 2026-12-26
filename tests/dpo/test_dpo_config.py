
"""Tests for DPO configuration."""

import pytest

from configs.dpo_config import DPOConfig


def test_default_configuration():
    """Default DPO configuration should be valid."""
    config = DPOConfig()

    assert config.beta == 0.1
    assert config.batch_size == 4
    assert config.gradient_accumulation_steps == 4
    assert config.effective_batch_size == 16


def test_custom_configuration():
    """Custom hyperparameters should be accepted."""
    config = DPOConfig(
        beta=0.2,
        batch_size=2,
        gradient_accumulation_steps=8,
    )

    assert config.beta == 0.2
    assert config.effective_batch_size == 16


@pytest.mark.parametrize(
    "kwargs",
    [
        {"beta": 0.0},
        {"beta": -0.1},
        {"learning_rate": 0.0},
        {"weight_decay": -0.1},
        {"batch_size": 0},
        {"gradient_accumulation_steps": 0},
        {"max_steps": 0},
        {"warmup_steps": 500},
        {"max_grad_norm": 0.0},
        {"max_seq_len": 1},
        {"logging_steps": 0},
        {"save_steps": 0},
        {"seed": -1},
    ],
)
def test_invalid_configuration(kwargs):
    """Invalid hyperparameters should raise ValueError."""
    with pytest.raises(ValueError):
        DPOConfig(**kwargs)


def test_create_directories(tmp_path):
    """Output and logging directories should be created."""
    config = DPOConfig(
        output_dir=str(tmp_path / "checkpoints"),
        log_dir=str(tmp_path / "logs"),
    )

    config.create_directories()

    assert (tmp_path / "checkpoints").is_dir()
    assert (tmp_path / "logs").is_dir()
