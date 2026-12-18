
"""End-to-end QLoRA model integration smoke test."""

import pytest
import torch
import bitsandbytes as bnb

from configs.model_config import ModelConfig
from src.models.llama import Llamma

from src.models.qlora_utils import (
    quantize_llama_model,
    get_quantization_statistics,
)

from src.models.lora_utils import (
    inject_lora,
    count_trainable_parameters,
)


def test_full_qlora_forward_backward():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required.")

    model = Llamma(
        config=ModelConfig()
    ).to("cuda")

    model.eval()

    model = quantize_llama_model(
        model,
        compute_dtype=torch.bfloat16,
    )

    model = inject_lora(
        model,
        target_modules=("q_proj", "v_proj"),
        rank=8,
        alpha=16,
        dropout=0.05,
        adapter_dtype=torch.bfloat16,
    )

    stats = get_quantization_statistics(model)

    assert stats["quantized_layer_count"] == 42

    parameter_stats = count_trainable_parameters(model)

    assert parameter_stats["trainable_parameters"] == 61440

    assert all(
        isinstance(layer.attention.q_proj.base_layer, bnb.nn.Linear4bit)
        for layer in model.layers
    )

    input_ids = torch.randint(
        0,
        model.vocab_size,
        (2, 16),
        device="cuda",
        dtype=torch.long,
    )

    model.train()

    logits = model(input_ids)

    assert logits.shape == (2, 16, model.vocab_size)
    assert torch.isfinite(logits).all()

    loss = logits.float().square().mean()

    loss.backward()

    trainable = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert trainable
    assert all(parameter.grad is not None for parameter in trainable)

    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if "lora_A" not in name and "lora_B" not in name
    )
