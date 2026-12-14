
import math

import pytest
import torch

from src.models.rope import RotaryEmbedding


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def rope():
    return RotaryEmbedding(head_dim=64)


# ---------------------------------------------------------
# 1. Original RoPE
# ---------------------------------------------------------

def test_original_rope_initialization(rope):
    assert rope.head_dim == 64
    assert rope.scaling_type == "none"
    assert rope.attention_factor == 1.0


def test_original_rope_output_shape(rope):
    cos, sin = rope(seq_len=16)

    assert cos.shape == (1, 1, 16, 64)
    assert sin.shape == (1, 1, 16, 64)


def test_original_rope_inverse_frequency():
    rope = RotaryEmbedding(head_dim=8, base=10000.0)

    expected = 1.0 / (
        10000.0 ** (torch.arange(0, 8, 2).float() / 8)
    )

    torch.testing.assert_close(rope.inv_freq, expected)


def test_original_rope_cos_sin_values(rope):
    cos, sin = rope(seq_len=8)

    torch.testing.assert_close(
        cos.square() + sin.square(),
        torch.ones_like(cos),
        atol=1e-6,
        rtol=1e-6,
    )


# ---------------------------------------------------------
# 2. Linear Position Interpolation
# ---------------------------------------------------------

@pytest.fixture
def linear_rope():
    return RotaryEmbedding(
        head_dim=64,
        max_position_embeddings=2048,
        scaling_type="linear",
        scaling_factor=4.0,
        original_max_position_embeddings=512,
    )


def test_linear_rope_initialization(linear_rope):
    assert linear_rope.scaling_type == "linear"
    assert linear_rope.attention_factor == 1.0


def test_linear_frequency_scaling(linear_rope):
    original = RotaryEmbedding(head_dim=64)

    torch.testing.assert_close(
        linear_rope.inv_freq,
        original.inv_freq / 4.0,
    )


def test_linear_rope_output_shape(linear_rope):
    cos, sin = linear_rope(seq_len=2048)

    assert cos.shape == (1, 1, 2048, 64)
    assert sin.shape == (1, 1, 2048, 64)


def test_linear_rope_supports_extended_positions(linear_rope):
    cos, sin = linear_rope(
        seq_len=1,
        position_offset=2047,
    )

    assert cos.shape == (1, 1, 1, 64)
    assert sin.shape == (1, 1, 1, 64)


# ---------------------------------------------------------
# 3. YaRN
# ---------------------------------------------------------

@pytest.fixture
def yarn_rope():
    return RotaryEmbedding(
        head_dim=64,
        max_position_embeddings=2048,
        scaling_type="yarn",
        scaling_factor=4.0,
        original_max_position_embeddings=512,
        beta_fast=32.0,
        beta_slow=1.0,
    )


def test_yarn_initialization(yarn_rope):
    assert yarn_rope.scaling_type == "yarn"
    assert yarn_rope.attention_factor > 1.0


def test_yarn_attention_factor(yarn_rope):
    expected = 1.0 + 0.1 * math.log(4.0)

    assert math.isclose(
        yarn_rope.attention_factor,
        expected,
        rel_tol=1e-6,
    )


def test_yarn_frequency_is_between_original_and_linear():
    original = RotaryEmbedding(head_dim=64)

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

    assert torch.all(yarn.inv_freq <= original.inv_freq + 1e-7)
    assert torch.all(yarn.inv_freq >= linear.inv_freq - 1e-7)


def test_yarn_frequency_is_finite(yarn_rope):
    assert torch.isfinite(yarn_rope.inv_freq).all()


def test_yarn_extended_context(yarn_rope):
    cos, sin = yarn_rope(seq_len=2048)

    assert cos.shape == (1, 1, 2048, 64)
    assert sin.shape == (1, 1, 2048, 64)

    assert torch.isfinite(cos).all()
    assert torch.isfinite(sin).all()


# ---------------------------------------------------------
# 4. Position handling
# ---------------------------------------------------------

def test_position_offset_consistency(rope):
    full_cos, full_sin = rope(seq_len=12)

    part_cos, part_sin = rope(
        seq_len=4,
        position_offset=8,
    )

    torch.testing.assert_close(
        full_cos[:, :, 8:12],
        part_cos,
    )

    torch.testing.assert_close(
        full_sin[:, :, 8:12],
        part_sin,
    )


def test_position_ids_consistency(rope):
    cos1, sin1 = rope(
        seq_len=4,
        position_offset=4,
    )

    cos2, sin2 = rope(
        position_ids=torch.arange(4, 8),
    )

    torch.testing.assert_close(cos1, cos2)
    torch.testing.assert_close(sin1, sin2)


def test_position_overflow(linear_rope):
    with pytest.raises(ValueError):
        linear_rope(
            seq_len=2,
            position_offset=2047,
        )


def test_negative_position_offset(rope):
    with pytest.raises(ValueError):
        rope(seq_len=4, position_offset=-1)


# ---------------------------------------------------------
# 5. Rotation correctness
# ---------------------------------------------------------

def test_rotate_half(rope):
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])

    torch.testing.assert_close(
        rope.rotate_half(x),
        expected,
    )


def test_rope_rotation_preserves_norm(rope):
    rope = RotaryEmbedding(head_dim=8)

    x = torch.randn(2, 4, 8, 8)

    cos, sin = rope(seq_len=8)

    x_rot = rope.apply_rotary_emb(
        x, cos, sin
    )

    torch.testing.assert_close(
        x.norm(dim=-1),
        x_rot.norm(dim=-1),
        atol=1e-5,
        rtol=1e-5,
    )



def test_gqa_rope_shapes(rope):
    rope = RotaryEmbedding(head_dim=64)

    x = torch.randn(2, 6, 16, 64)

    cos, sin = rope(seq_len=16)

    x_rot = rope.apply_rotary_emb(
        x, cos, sin
    )

    assert x_rot.shape == x.shape


# ---------------------------------------------------------
# 6. Cached positional consistency
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "scaling_type",
    ["none", "linear", "yarn"],
)
def test_cached_rope_position_consistency(scaling_type):

    kwargs = {}

    if scaling_type != "none":
        kwargs = {
            "max_position_embeddings": 2048,
            "scaling_type": scaling_type,
            "scaling_factor": 4.0,
            "original_max_position_embeddings": 512,
        }

    rope = RotaryEmbedding(
        head_dim=64,
        **kwargs,
    )

    full_cos, full_sin = rope(seq_len=20)

    cached_cos, cached_sin = rope(
        seq_len=1,
        position_offset=19,
    )

    torch.testing.assert_close(
        full_cos[:, :, 19:20],
        cached_cos,
    )

    torch.testing.assert_close(
        full_sin[:, :, 19:20],
        cached_sin,
    )


# ---------------------------------------------------------
# 7. Gradient propagation
# ---------------------------------------------------------

def test_rope_gradient_propagation(rope):
    rope = RotaryEmbedding(head_dim=8)

    x = torch.randn(
        2, 4, 8, 8,
        requires_grad=True,
    )



    cos, sin = rope(seq_len=8)

    x_rot = rope.apply_rotary_emb(
        x , cos, sin
    )

    (x_rot.sum()).backward()

    assert x.grad is not None

    assert torch.isfinite(x.grad).all()


# ---------------------------------------------------------
# 8. Validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "kwargs",
    [
        {"head_dim": 7},
        {"head_dim": 0},
        {"head_dim": 64, "base": -1.0},
        {"head_dim": 64, "scaling_type": "invalid"},
    ],
)
def test_invalid_rope_configuration(kwargs):

    with pytest.raises((ValueError, TypeError)):
        RotaryEmbedding(**kwargs)


def test_invalid_linear_factor():

    with pytest.raises(ValueError):
        RotaryEmbedding(
            head_dim=64,
            max_position_embeddings=2048,
            scaling_type="linear",
            scaling_factor=2.0,
            original_max_position_embeddings=512,
        )


def test_non_persistent_frequency_buffer(rope):

    assert "inv_freq" not in rope.state_dict()
    assert "inv_freq" in dict(rope.named_buffers())
