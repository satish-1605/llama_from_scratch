
"""Tests for the LoRA wrapper with NF4 linear layers."""

import pytest
import torch
import torch.nn as nn
import bitsandbytes as bnb

from src.models.lora import LoRALinear


@pytest.fixture
def nf4_layer():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required.")

    layer = bnb.nn.Linear4bit(
        32,
        16,
        bias=False,
        compute_dtype=torch.bfloat16,
        quant_type="nf4",
        compress_statistics=True,
    )

    layer.weight = bnb.nn.Params4bit(
        torch.randn(16, 32, device="cuda"),
        requires_grad=False,
        quant_type="nf4",
        compress_statistics=True,
    )

    return layer.to("cuda")


def test_qlora_initialization(nf4_layer):
    layer = LoRALinear(
        nf4_layer,
        rank=4,
        alpha=8,
        adapter_dtype=torch.bfloat16,
    )

    assert layer.lora_A.shape == (4, 32)
    assert layer.lora_B.shape == (16, 4)

    assert layer.lora_A.dtype == torch.bfloat16
    assert layer.lora_B.dtype == torch.bfloat16

    assert not layer.base_layer.weight.requires_grad


def test_qlora_forward_shape(nf4_layer):
    layer = LoRALinear(
        nf4_layer,
        rank=4,
        adapter_dtype=torch.bfloat16,
    )

    x = torch.randn(
        2, 8, 32,
        device="cuda",
        dtype=torch.float32,
    )

    output = layer(x)

    assert output.shape == (2, 8, 16)
    assert torch.isfinite(output).all()


def test_qlora_initial_output_matches_base(nf4_layer):
    layer = LoRALinear(
        nf4_layer,
        rank=4,
        adapter_dtype=torch.bfloat16,
    )

    x = torch.randn(
        2, 8, 32,
        device="cuda",
        dtype=torch.float32,
    )

    layer.eval()

    with torch.no_grad():
        base_output = nf4_layer(x)
        qlora_output = layer(x)

    torch.testing.assert_close(
        qlora_output,
        base_output,
        rtol=0,
        atol=0,
    )


def test_qlora_backward(nf4_layer):
    layer = LoRALinear(
        nf4_layer,
        rank=4,
        adapter_dtype=torch.bfloat16,
    )

    x = torch.randn(
        2, 8, 32,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )

    output = layer(x)
    loss = output.float().square().mean()

    loss.backward()

    assert x.grad is not None
    assert layer.lora_A.grad is not None
    assert layer.lora_B.grad is not None

    assert nf4_layer.weight.grad is None


def test_qlora_adapter_parameters_are_trainable(nf4_layer):
    layer = LoRALinear(
        nf4_layer,
        rank=4,
        adapter_dtype=torch.bfloat16,
    )

    assert layer.lora_A.requires_grad
    assert layer.lora_B.requires_grad

    assert not layer.base_layer.weight.requires_grad


def test_invalid_input_dimension(nf4_layer):
    layer = LoRALinear(nf4_layer, rank=4)

    x = torch.randn(2, 8, 30, device="cuda")

    with pytest.raises(ValueError):
        layer(x)
