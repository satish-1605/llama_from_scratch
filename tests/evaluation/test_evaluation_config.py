
"""Tests for evaluation configuration."""

import pytest

from configs.evaluation_config import EvaluationConfig


def test_default_configuration():
    """Test default evaluation settings."""

    config = EvaluationConfig()

    assert config.max_new_tokens == 100
    assert config.do_sample is False
    assert config.seed == 42
    assert config.attention_backend == "sdpa"
    assert config.batch_size == 1


def test_invalid_max_new_tokens():
    """Test invalid generation length."""

    with pytest.raises(ValueError, match="max_new_tokens"):
        EvaluationConfig(max_new_tokens=0)


def test_invalid_temperature():
    """Test invalid temperature."""

    with pytest.raises(ValueError, match="temperature"):
        EvaluationConfig(temperature=0)


def test_invalid_top_k():
    """Test invalid top-k."""

    with pytest.raises(ValueError, match="top_k"):
        EvaluationConfig(top_k=0)


def test_invalid_top_p():
    """Test invalid top-p."""

    with pytest.raises(ValueError, match="top_p"):
        EvaluationConfig(top_p=1.5)


def test_invalid_batch_size():
    """Test unsupported batch size."""

    with pytest.raises(ValueError, match="batch_size"):
        EvaluationConfig(batch_size=4)


def test_sampling_disabled():
    """Test that greedy decoding is enforced."""

    with pytest.raises(ValueError, match="greedy"):
        EvaluationConfig(do_sample=True)


def test_invalid_attention_backend():
    """Test unsupported attention backend."""

    with pytest.raises(ValueError, match="attention backend"):
        EvaluationConfig(attention_backend="invalid")


def test_custom_configuration():
    """Test custom configuration values."""

    config = EvaluationConfig(
        max_new_tokens=50,
        seed=123,
        attention_backend="sdpa",
    )

    assert config.max_new_tokens == 50
    assert config.seed == 123
