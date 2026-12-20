
"""Tests for custom LLaMA NF4 quantization."""

import pytest
import torch
import torch.nn as nn
import bitsandbytes as bnb

from src.models.llama import Llamma
from configs.model_config import ModelConfig

from src.models.qlora_utils import (
    quantize_llama_model,
    verify_frozen_base_model,
    get_quantization_statistics,
)


@pytest.fixture
def model():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required.")

    config = ModelConfig()

    model = Llamma(config=config)

    return model.to(
        device="cuda",
        dtype=torch.float32,
    )



def test_model_quantization(model):

    quantize_llama_model(
        model,
        compute_dtype=torch.bfloat16,
        quantize_mlp=True,
    )

    statistics = get_quantization_statistics(model)

    assert statistics["quantized_layer_count"] == 42

    assert statistics["standard_linear_count"] == 0

    assert statistics["quantized_weight_elements"] == 9437184
    assert len(statistics["quantized_layer_names"]) == 42

    assert len(statistics["standard_linear_names"]) == 0
    
    verify_frozen_base_model(
        model,
        require_adapters=False,
    )
    verify_frozen_base_model(model)



def test_attention_projection_quantization(model):
    quantize_llama_model(model)

    attention = model.layers[0].attention

    assert isinstance(attention.q_proj, bnb.nn.Linear4bit)
    assert isinstance(attention.k_proj, bnb.nn.Linear4bit)
    assert isinstance(attention.v_proj, bnb.nn.Linear4bit)
    assert isinstance(attention.o_proj, bnb.nn.Linear4bit)


def test_mlp_projection_quantization(model):
    quantize_llama_model(model)

    mlp = model.layers[0].feed_forward

    assert isinstance(mlp.w1, bnb.nn.Linear4bit)
    assert isinstance(mlp.w2, bnb.nn.Linear4bit)
    assert isinstance(mlp.w3, bnb.nn.Linear4bit)


def test_embedding_remains_unquantized(model):
    original_embedding = model.token_embedding

    quantize_llama_model(model)

    assert model.token_embedding is original_embedding


def test_invalid_compute_dtype(model):
    with pytest.raises(ValueError):
        quantize_llama_model(
            model,
            compute_dtype=torch.float32,
        )
