
"""Unit tests for YaRN long-context RoPE scaling."""

import math

import pytest
import torch

from src.models.rope import RotaryEmbedding
from src.models.gqa import GroupedQueryAttention


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def original_rope():
    return RotaryEmbedding(
        head_dim=64,
        base=10000.0,
    )


@pytest.fixture
def yarn_rope():
    return RotaryEmbedding(
        head_dim=64,
        base=10000.0,
        max_position_embeddings=2048,
        scaling_type="yarn",
        scaling_factor=4.0,
        original_max_position_embeddings=512,
        beta_fast=32.0,
        beta_slow=1.0,
    )


@pytest.fixture
def yarn_gqa():
    model = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
        max_position_embeddings=2048,
        rope_scaling_type="yarn",
        rope_scaling_factor=4.0,
        original_max_position_embeddings=512,
        yarn_beta_fast=32.0,
        yarn_beta_slow=1.0,
    )

    model.eval()
    return model


# ---------------------------------------------------------
# 1. YaRN configuration
# ---------------------------------------------------------

def test_yarn_scaling_type(yarn_rope):

    assert yarn_rope.scaling_type == "yarn"


def test_yarn_scaling_factor(yarn_rope):

    assert yarn_rope.scaling_factor == 4.0


def test_yarn_original_context_length(yarn_rope):

    assert yarn_rope.original_max_position_embeddings == 512


def test_yarn_extended_context_length(yarn_rope):

    assert yarn_rope.max_position_embeddings == 2048


# ---------------------------------------------------------
# 2. Frequency scaling
# ---------------------------------------------------------

def test_yarn_inverse_frequencies_are_finite(yarn_rope):

    assert torch.isfinite(yarn_rope.inv_freq).all()


def test_yarn_frequency_bounds():

    original = RotaryEmbedding(
        head_dim=64,
    )

    linear = RotaryEmbedding(
        head_dim=64,
        max_position_embeddings=2048,
        scaling_type="linear",
        scaling_factor=4.0,
        original_max_position_embeddings=512,
    )

    yarn = RotaryEmbedding(
        head_dim=64,
        max_position_embeddings=2048,
        scaling_type="yarn",
        scaling_factor=4.0,
        original_max_position_embeddings=512,
    )

    # YaRN frequencies should be blended between
    # original and linearly interpolated frequencies.

    assert torch.all(
        yarn.inv_freq <= original.inv_freq + 1e-7
    )

    assert torch.all(
        yarn.inv_freq >= linear.inv_freq - 1e-7
    )


def test_yarn_is_not_identical_to_linear():

    linear = RotaryEmbedding(
        head_dim=64,
        max_position_embeddings=2048,
        scaling_type="linear",
        scaling_factor=4.0,
        original_max_position_embeddings=512,
    )

    yarn = RotaryEmbedding(
        head_dim=64,
        max_position_embeddings=2048,
        scaling_type="yarn",
        scaling_factor=4.0,
        original_max_position_embeddings=512,
    )

    assert not torch.allclose(
        yarn.inv_freq,
        linear.inv_freq,
    )


def test_yarn_is_not_identical_to_original():

    original = RotaryEmbedding(
        head_dim=64,
    )

    yarn = RotaryEmbedding(
        head_dim=64,
        max_position_embeddings=2048,
        scaling_type="yarn",
        scaling_factor=4.0,
        original_max_position_embeddings=512,
    )

    assert not torch.allclose(
        yarn.inv_freq,
        original.inv_freq,
    )


# ---------------------------------------------------------
# 3. Attention scaling
# ---------------------------------------------------------

def test_yarn_attention_factor(yarn_rope):

    expected = 1.0 + 0.1 * math.log(4.0)

    assert math.isclose(
        yarn_rope.attention_factor,
        expected,
        rel_tol=1e-6,
    )


def test_yarn_attention_factor_applied_to_cos_sin():

    base_rope = RotaryEmbedding(
        head_dim=64,
        max_position_embeddings=2048,
        scaling_type="yarn",
        scaling_factor=4.0,
        original_max_position_embeddings=512,
        attention_factor=1.0,
    )

    scaled_rope = RotaryEmbedding(
        head_dim=64,
        max_position_embeddings=2048,
        scaling_type="yarn",
        scaling_factor=4.0,
        original_max_position_embeddings=512,
    )

    cos_base, sin_base = base_rope(seq_len=16)
    cos_scaled, sin_scaled = scaled_rope(seq_len=16)

    torch.testing.assert_close(
        cos_scaled,
        cos_base * scaled_rope.attention_factor,
    )

    torch.testing.assert_close(
        sin_scaled,
        sin_base * scaled_rope.attention_factor,
    )


# ---------------------------------------------------------
# 4. Extended context
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "seq_len",
    [512, 1024, 1536, 2048],
)
def test_yarn_supports_extended_context(yarn_rope, seq_len):

    cos, sin = yarn_rope(seq_len=seq_len)

    assert cos.shape == (1, 1, seq_len, 64)
    assert sin.shape == (1, 1, seq_len, 64)

    assert torch.isfinite(cos).all()
    assert torch.isfinite(sin).all()


def test_yarn_rejects_context_overflow(yarn_rope):

    with pytest.raises(ValueError):

        yarn_rope(seq_len=2049)


# ---------------------------------------------------------
# 5. Positional consistency
# ---------------------------------------------------------

def test_yarn_position_offset_consistency(yarn_rope):

    full_cos, full_sin = yarn_rope(seq_len=2048)

    chunk_cos, chunk_sin = yarn_rope(
        seq_len=4,
        position_offset=1024,
    )

    torch.testing.assert_close(
        chunk_cos,
        full_cos[:, :, 1024:1028],
    )

    torch.testing.assert_close(
        chunk_sin,
        full_sin[:, :, 1024:1028],
    )


def test_yarn_position_ids_consistency(yarn_rope):

    cos1, sin1 = yarn_rope(
        seq_len=4,
        position_offset=100,
    )

    cos2, sin2 = yarn_rope(
        position_ids=torch.arange(100, 104),
    )

    torch.testing.assert_close(cos1, cos2)
    torch.testing.assert_close(sin1, sin2)


# ---------------------------------------------------------
# 6. Rotation correctness
# ---------------------------------------------------------

def test_yarn_rotation_preserves_norm(yarn_rope):

    q = torch.randn(2, 6, 128, 64)

    cos, sin = yarn_rope(seq_len=128)

    q_rot = yarn_rope.apply_rotary_emb(
        q,
        cos,
        sin,
    )

    # Attention scaling changes magnitude by its factor.
    # Compare against expected scaled norm.

    factor = yarn_rope.attention_factor

    torch.testing.assert_close(
        q_rot.norm(dim=-1),
        q.norm(dim=-1) * factor,
        rtol=1e-4,
        atol=1e-5,
    )



# ---------------------------------------------------------
# 7. GQA integration
# ---------------------------------------------------------

def test_yarn_gqa_configuration(yarn_gqa):

    assert yarn_gqa.rope.scaling_type == "yarn"

    assert yarn_gqa.rope.max_position_embeddings == 2048


@pytest.mark.parametrize(
    "seq_len",
    [512, 1024, 2048],
)
def test_yarn_gqa_forward(yarn_gqa, seq_len):

    x = torch.randn(1, seq_len, 384)

    with torch.inference_mode():
        output = yarn_gqa(x)

    assert output.shape == (1, seq_len, 384)
    assert torch.isfinite(output).all()


# ---------------------------------------------------------
# 8. KV Cache with YaRN
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "prompt_length,chunk_length",
    [
        (8, 1),
        (8, 4),
        (32, 8),
        (128, 16),
    ],
)
def test_yarn_gqa_cached_chunk_parity(
    yarn_gqa,
    prompt_length,
    chunk_length,
):

    prompt = torch.randn(1, prompt_length, 384)
    chunk = torch.randn(1, chunk_length, 384)

    full_input = torch.cat(
        [prompt, chunk],
        dim=1,
    )

    with torch.inference_mode():

        full_output = yarn_gqa(full_input)

        _, cache = yarn_gqa(
            prompt,
            use_cache=True,
        )

        chunk_output, updated_cache = yarn_gqa(
            chunk,
            past_key_value=cache,
            use_cache=True,
        )

    expected_output = full_output[:, -chunk_length:, :]

    torch.testing.assert_close(
        chunk_output,
        expected_output,
        rtol=1e-4,
        atol=1e-5,
    )

    key, value = updated_cache

    expected_cache_length = prompt_length + chunk_length

    assert key.shape[-2] == expected_cache_length
    assert value.shape[-2] == expected_cache_length


# ---------------------------------------------------------
# 9. Model state compatibility
# ---------------------------------------------------------

def test_yarn_rope_does_not_add_trainable_parameters(yarn_rope):

    assert not any(
        "inv_freq" in name
        for name, _ in yarn_rope.named_parameters()
    )


def test_yarn_frequency_buffer_is_non_persistent(yarn_rope):

    assert "inv_freq" not in yarn_rope.state_dict()


# ---------------------------------------------------------
# 10. Invalid configurations
# ---------------------------------------------------------

def test_yarn_invalid_scaling_factor():

    with pytest.raises(ValueError):

        RotaryEmbedding(
            head_dim=64,
            max_position_embeddings=2048,
            scaling_type="yarn",
            scaling_factor=1.0,
            original_max_position_embeddings=512,
        )


def test_yarn_invalid_original_context():

    with pytest.raises(ValueError):

        RotaryEmbedding(
            head_dim=64,
            max_position_embeddings=2048,
            scaling_type="yarn",
            scaling_factor=4.0,
            original_max_position_embeddings=0,
        )
