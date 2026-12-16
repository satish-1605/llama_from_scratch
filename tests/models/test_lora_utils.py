
"""Tests for LoRA integration utilities."""

import pytest
import torch
import torch.nn as nn

from src.models.lora import LoRALinear
from src.models.lora_utils import (
    inject_lora,
    count_trainable_parameters,
    get_lora_state_dict,
    load_lora_state_dict,
)


class DummyAttention(nn.Module):
    """Simulate the GQA attention projection structure."""

    def __init__(self):
        super().__init__()

        self.q_proj = nn.Linear(16, 16, bias=False)
        self.k_proj = nn.Linear(16, 8, bias=False)
        self.v_proj = nn.Linear(16, 8, bias=False)
        self.o_proj = nn.Linear(16, 16, bias=False)


class DummyBlock(nn.Module):
    """Simulate a Transformer block."""

    def __init__(self):
        super().__init__()

        self.attention = DummyAttention()
        self.mlp = nn.Linear(16, 16)


class DummyModel(nn.Module):
    """Simulate a multi-layer LLaMA model."""

    def __init__(self, num_layers=2):
        super().__init__()

        self.embedding = nn.Embedding(32, 16)
        self.layers = nn.ModuleList(
            [DummyBlock() for _ in range(num_layers)]
        )
        self.head = nn.Linear(16, 32)


@pytest.fixture
def model():
    """Create a small dummy Transformer model."""

    return DummyModel(num_layers=2)


# --------------------------------------------------
# Injection tests
# --------------------------------------------------

def test_lora_injection(model):
    """Verify Q and V projections are wrapped."""

    inject_lora(model)

    for layer in model.layers:
        assert isinstance(layer.attention.q_proj, LoRALinear)
        assert isinstance(layer.attention.v_proj, LoRALinear)

        assert isinstance(layer.attention.k_proj, nn.Linear)
        assert isinstance(layer.attention.o_proj, nn.Linear)


def test_injection_preserves_base_outputs(model):
    """Verify zero-initialized LoRA preserves original outputs."""

    x = torch.randn(2, 5, 16)

    expected = [
        (
            layer.attention.q_proj(x),
            layer.attention.v_proj(x),
        )
        for layer in model.layers
    ]

    inject_lora(model)

    model.eval()

    for index, layer in enumerate(model.layers):

        actual_q = layer.attention.q_proj(x)
        actual_v = layer.attention.v_proj(x)

        torch.testing.assert_close(
            actual_q,
            expected[index][0],
        )

        torch.testing.assert_close(
            actual_v,
            expected[index][1],
        )


def test_only_lora_parameters_are_trainable(model):
    """Verify all non-LoRA parameters are frozen."""

    inject_lora(model)

    trainable_names = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    assert len(trainable_names) > 0

    assert all(
        ".lora_A" in name or ".lora_B" in name
        for name in trainable_names
    )


def test_adapter_count(model):
    """Verify expected number of adapters."""

    inject_lora(model)

    adapters = [
        module
        for module in model.modules()
        if isinstance(module, LoRALinear)
    ]

    assert len(adapters) == 4


def test_gqa_projection_dimensions(model):
    """Verify different Q and V output dimensions are preserved."""

    inject_lora(model)

    attention = model.layers[0].attention

    assert attention.q_proj.lora_A.shape == (8, 16)
    assert attention.q_proj.lora_B.shape == (16, 8)

    assert attention.v_proj.lora_A.shape == (8, 16)
    assert attention.v_proj.lora_B.shape == (8, 8)


# --------------------------------------------------
# Parameter statistics
# --------------------------------------------------

def test_trainable_parameter_count(model):
    """Verify only LoRA parameters are counted as trainable."""

    inject_lora(model)

    statistics = count_trainable_parameters(model)

    # Q per layer: 8*16 + 16*8 = 256
    # V per layer: 8*16 + 8*8 = 192
    # Two layers: 2 * (256 + 192) = 896

    assert statistics["trainable_parameters"] == 896

    assert (
        statistics["frozen_parameters"]
        + statistics["trainable_parameters"]
        == statistics["total_parameters"]
    )


# --------------------------------------------------
# Adapter checkpoint tests
# --------------------------------------------------

def test_get_lora_state_dict(model):
    """Verify adapter-only state extraction."""

    inject_lora(model)

    adapter_state = get_lora_state_dict(model)

    assert len(adapter_state) == 8

    assert all(
        "lora_A" in name or "lora_B" in name
        for name in adapter_state
    )


def test_load_lora_state_dict(model):
    """Verify adapter parameters can be restored."""

    inject_lora(model)

    original_state = get_lora_state_dict(model)

    modified_state = {
        name: torch.full_like(tensor, 0.25)
        for name, tensor in original_state.items()
    }

    load_lora_state_dict(model, modified_state)

    restored_state = get_lora_state_dict(model)

    for name in modified_state:
        torch.testing.assert_close(
            restored_state[name],
            modified_state[name],
        )


def test_load_adapter_rejects_missing_keys(model):
    """Verify incomplete adapter checkpoints are rejected."""

    inject_lora(model)

    adapter_state = get_lora_state_dict(model)

    adapter_state.pop(next(iter(adapter_state)))

    with pytest.raises(ValueError, match="keys mismatch"):
        load_lora_state_dict(model, adapter_state)


# --------------------------------------------------
# Error handling
# --------------------------------------------------

def test_repeated_injection_rejected(model):
    """Verify LoRA cannot accidentally be injected twice."""

    inject_lora(model)

    with pytest.raises(RuntimeError, match="already exist"):
        inject_lora(model)


def test_missing_target_rejected(model):
    """Verify invalid projection names are rejected."""

    with pytest.raises(AttributeError, match="does not contain"):
        inject_lora(
            model,
            target_modules=("invalid_proj",),
        )


def test_empty_targets_rejected(model):
    """Verify an empty target list is rejected."""

    with pytest.raises(ValueError, match="cannot be empty"):
        inject_lora(model, target_modules=())


def test_invalid_model_rejected():
    """Verify models without Transformer layers are rejected."""

    with pytest.raises(ValueError, match="model.layers"):
        inject_lora(nn.Linear(16, 16))
