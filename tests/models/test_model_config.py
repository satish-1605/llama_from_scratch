
import pytest

from configs.model_config import ModelConfig


def test_default_rope_configuration():

    config = ModelConfig()

    assert config.rope_scaling_type == "none"
    assert config.rope_scaling_factor == 1.0
    assert config.max_seq_len == 512
    assert config.max_position_embeddings == 512
    assert config.rope_scaling_enabled is False


def test_linear_scaling_configuration():

    config = ModelConfig(
        rope_scaling_type="linear",
        rope_scaling_factor=4.0,
        original_max_position_embeddings=512,
        max_position_embeddings=2048,
    )

    assert config.rope_scaling_type == "linear"
    assert config.rope_scaling_enabled is True


def test_yarn_configuration():

    config = ModelConfig(
        rope_scaling_type="yarn",
        rope_scaling_factor=4.0,
        original_max_position_embeddings=512,
        max_position_embeddings=2048,
    )

    assert config.rope_scaling_type == "yarn"
    assert config.yarn_beta_fast == 32.0
    assert config.yarn_beta_slow == 1.0


def test_invalid_scaling_type():

    with pytest.raises(ValueError):

        ModelConfig(
            rope_scaling_type="invalid"
        )


def test_invalid_scaling_factor():

    with pytest.raises(ValueError):

        ModelConfig(
            rope_scaling_type="linear",
            rope_scaling_factor=2.0,
            original_max_position_embeddings=512,
            max_position_embeddings=2048,
        )


def test_invalid_context_configuration():

    with pytest.raises(ValueError):

        ModelConfig(
            rope_scaling_type="linear",
            rope_scaling_factor=4.0,
            original_max_position_embeddings=512,
            max_position_embeddings=1024,
        )


def test_invalid_yarn_parameters():

    with pytest.raises(ValueError):

        ModelConfig(
            rope_scaling_type="yarn",
            rope_scaling_factor=4.0,
            original_max_position_embeddings=512,
            max_position_embeddings=2048,
            yarn_beta_fast=1.0,
            yarn_beta_slow=32.0,
        )


def test_head_dimension():

    config = ModelConfig()

    assert config.head_dim == 64
    assert config.num_query_groups == 3