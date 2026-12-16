
"""Unit tests for LoRALinear."""

import pytest
import torch
import torch.nn as nn

from src.models.lora import LoRALinear


@pytest.fixture
def base_layer():
    """Create a sample pretrained Linear layer."""
    return nn.Linear(16, 8)


@pytest.fixture
def lora_layer(base_layer):
    """Create a sample LoRALinear module."""
    return LoRALinear(
        base_layer=base_layer,
        rank=4,
        alpha=8,
        dropout=0.0,
    )


# --------------------------------------------------
# 1. Initialization Tests
# --------------------------------------------------

def test_lora_initialization(lora_layer):
    """Verify LoRALinear initializes successfully."""

    assert lora_layer.rank == 4
    assert lora_layer.alpha == 8
    assert lora_layer.scaling == 2.0

    assert isinstance(lora_layer.base_layer, nn.Linear)


def test_lora_matrix_shapes(lora_layer):
    """Verify dimensions of LoRA matrices."""

    assert lora_layer.lora_A.shape == (4, 16)
    assert lora_layer.lora_B.shape == (8, 4)


def test_lora_a_random_initialization(lora_layer):
    """Verify A is initialized with non-zero values."""

    assert torch.count_nonzero(lora_layer.lora_A) > 0


def test_lora_b_zero_initialization(lora_layer):
    """Verify B is initialized with zeros."""

    assert torch.count_nonzero(lora_layer.lora_B) == 0


# --------------------------------------------------
# 2. Parameter Freezing Tests
# --------------------------------------------------

def test_base_layer_parameters_frozen(lora_layer):
    """Verify pretrained weights and bias are frozen."""

    for parameter in lora_layer.base_layer.parameters():
        assert parameter.requires_grad is False


def test_lora_parameters_trainable(lora_layer):
    """Verify LoRA matrices remain trainable."""

    assert lora_layer.lora_A.requires_grad is True
    assert lora_layer.lora_B.requires_grad is True


# --------------------------------------------------
# 3. Forward Pass Tests
# --------------------------------------------------

def test_initial_output_matches_base_layer(lora_layer):
    """Verify initial LoRA output matches the original layer."""

    x = torch.randn(2, 5, 16)

    with torch.no_grad():
        expected = lora_layer.base_layer(x)
        actual = lora_layer(x)

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "input_shape",
    [
        (4, 16),
        (2, 5, 16),
        (2, 3, 5, 16),
    ],
)
def test_forward_output_shape(lora_layer, input_shape):
    """Verify output dimensions for different input shapes."""

    x = torch.randn(*input_shape)

    output = lora_layer(x)

    expected_shape = (*input_shape[:-1], 8)

    assert output.shape == expected_shape


def test_forward_without_bias():
    """Verify LoRA works with a bias-free Linear layer."""

    base = nn.Linear(16, 8, bias=False)
    layer = LoRALinear(base, rank=4)

    x = torch.randn(2, 16)

    output = layer(x)

    assert output.shape == (2, 8)
    assert layer.base_layer.bias is None


def test_forward_invalid_input_dimension(lora_layer):
    """Verify invalid input dimensions raise an error."""

    x = torch.randn(2, 10)

    with pytest.raises(ValueError, match="Expected input's last dimension"):
        lora_layer(x)


# --------------------------------------------------
# 4. Gradient Flow Tests
# --------------------------------------------------

def test_initial_gradient_flow(lora_layer):
    """Verify B receives gradients while A initially has zero gradients."""

    x = torch.randn(2, 16)

    output = lora_layer(x)
    loss = output.sum()

    loss.backward()

    assert lora_layer.lora_A.grad is not None
    assert lora_layer.lora_B.grad is not None

    assert torch.count_nonzero(lora_layer.lora_A.grad) == 0
    assert torch.count_nonzero(lora_layer.lora_B.grad) > 0

    assert lora_layer.base_layer.weight.grad is None
    assert lora_layer.base_layer.bias.grad is None


def test_both_lora_matrices_receive_gradients_after_update(lora_layer):
    """Verify A and B receive gradients after B becomes non-zero."""

    x = torch.randn(2, 16)

    # First backward pass.
    output = lora_layer(x)
    loss = output.sum()

    loss.backward()

    # Update B to simulate an optimizer step.
    with torch.no_grad():
        lora_layer.lora_B.add_(0.01)

    lora_layer.zero_grad(set_to_none=True)

    # Second backward pass.
    output = lora_layer(x)
    loss = output.sum()

    loss.backward()

    assert lora_layer.lora_A.grad is not None
    assert lora_layer.lora_B.grad is not None

    assert torch.count_nonzero(lora_layer.lora_A.grad) > 0
    assert torch.count_nonzero(lora_layer.lora_B.grad) > 0


# --------------------------------------------------
# 5. Parameter Count Tests
# --------------------------------------------------

def test_lora_parameter_count(lora_layer):
    """Verify total and trainable parameter counts."""

    total_parameters = sum(
        parameter.numel()
        for parameter in lora_layer.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in lora_layer.parameters()
        if parameter.requires_grad
    )

    # Base: 16*8 weights + 8 bias = 136
    # LoRA: 4*16 + 8*4 = 96

    assert total_parameters == 232
    assert trainable_parameters == 96


# --------------------------------------------------
# 6. Dropout Tests
# --------------------------------------------------

def test_dropout_configuration():
    """Verify dropout probability is configured correctly."""

    layer = LoRALinear(
        nn.Linear(16, 8),
        rank=4,
        dropout=0.2,
    )

    assert layer.dropout.p == 0.2



def test_dropout_active_in_training_mode():
    """Verify dropout introduces stochasticity during training."""

    layer = LoRALinear(
        nn.Linear(16, 8),
        rank=4,
        dropout=0.5,
    )

    # Make LoRA branch produce a non-zero output.
    with torch.no_grad():
        layer.lora_B.fill_(0.5)

    layer.train()

    x = torch.randn(128, 16)

    first_output = layer(x)
    second_output = layer(x)

    assert not torch.allclose(first_output, second_output)


def test_dropout_disabled_in_eval_mode():
    """Verify dropout is disabled during evaluation."""

    layer = LoRALinear(
        nn.Linear(16, 8),
        rank=4,
        dropout=0.5,
    )

    with torch.no_grad():
        layer.lora_B.fill_(0.5)

    layer.eval()

    x = torch.randn(128, 16)

    first_output = layer(x)
    second_output = layer(x)

    torch.testing.assert_close(first_output, second_output)



# --------------------------------------------------
# 7. Input Validation Tests
# --------------------------------------------------

@pytest.mark.parametrize("rank", [0, -1, 1.5, True])
def test_invalid_rank(rank):
    """Verify invalid rank values raise ValueError."""

    with pytest.raises(ValueError, match="rank"):
        LoRALinear(nn.Linear(16, 8), rank=rank)


@pytest.mark.parametrize("alpha", [-1, float("inf"), float("nan"), True])
def test_invalid_alpha(alpha):
    """Verify invalid alpha values raise ValueError."""

    with pytest.raises(ValueError, match="alpha"):
        LoRALinear(
            nn.Linear(16, 8),
            rank=4,
            alpha=alpha,
        )


@pytest.mark.parametrize(
    "dropout",
    [-0.1, 1.0, 1.5, float("nan"), float("inf"), True],
)
def test_invalid_dropout(dropout):
    """Verify invalid dropout values raise ValueError."""

    with pytest.raises(ValueError, match="dropout"):
        LoRALinear(
            nn.Linear(16, 8),
            rank=4,
            dropout=dropout,
        )


def test_invalid_base_layer():
    """Verify non-Linear modules are rejected."""

    with pytest.raises(TypeError, match="base_layer"):
        LoRALinear(
            base_layer=nn.Conv2d(3, 8, kernel_size=3),
            rank=4,
        )


# --------------------------------------------------
# 8. Scaling Tests
# --------------------------------------------------

def test_zero_alpha_produces_base_output(lora_layer):
    """Verify zero alpha disables the LoRA update."""

    layer = LoRALinear(
        nn.Linear(16, 8),
        rank=4,
        alpha=0,
    )

    # Make B non-zero to ensure scaling is responsible.
    with torch.no_grad():
        layer.lora_B.fill_(0.5)

    x = torch.randn(2, 16)

    actual = layer(x)
    expected = layer.base_layer(x)

    torch.testing.assert_close(actual, expected)
