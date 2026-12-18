
"""Test QLoRA adapter checkpoint save/load round-trip."""

import pytest
import torch

from configs.model_config import ModelConfig
from src.models.llama import Llamma

from src.models.lora_utils import inject_lora

from src.models.qlora_utils import (
    quantize_llama_model,
    save_qlora_adapter,
    load_qlora_adapter,
)


@pytest.fixture
def qlora_model():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required.")

    model = Llamma(
        config=ModelConfig()
    ).to(device="cuda", dtype=torch.float32)

    model = quantize_llama_model(
        model,
        compute_dtype=torch.bfloat16,
        quantize_mlp=True,
    )

    model = inject_lora(
        model,
        target_modules=("q_proj", "v_proj"),
        rank=8,
        alpha=16.0,
        dropout=0.05,
        adapter_dtype=torch.bfloat16,
    )

    return model


def test_adapter_checkpoint_round_trip(
    qlora_model,
    tmp_path,
):
    model = qlora_model

    # Simulate trained adapter weights.
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(
                    torch.randn_like(parameter) * 0.001
                )

    expected_state = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    checkpoint_path = tmp_path / "qlora_adapter.pt"

    save_qlora_adapter(
        model=model,
        checkpoint_path=str(checkpoint_path),
        global_step=20,
        rank=8,
        alpha=16.0,
        dropout=0.05,
        base_checkpoint="artifacts/checkpoints/best.pt",
    )

    assert checkpoint_path.is_file()

    # Create a fresh model and recreate the same architecture.
    fresh_model = Llamma(
        config=ModelConfig()
    ).to(device="cuda", dtype=torch.float32)

    fresh_model = quantize_llama_model(
        fresh_model,
        compute_dtype=torch.bfloat16,
        quantize_mlp=True,
    )

    fresh_model = inject_lora(
        fresh_model,
        target_modules=("q_proj", "v_proj"),
        rank=8,
        alpha=16.0,
        dropout=0.05,
        adapter_dtype=torch.bfloat16,
    )

    metadata = load_qlora_adapter(
        model=fresh_model,
        checkpoint_path=str(checkpoint_path),
    )

    assert metadata["global_step"] == 20

    restored_state = {
        name: parameter.detach()
        for name, parameter in fresh_model.named_parameters()
        if parameter.requires_grad
    }

    assert expected_state.keys() == restored_state.keys()

    for name in expected_state:
        torch.testing.assert_close(
            expected_state[name],
            restored_state[name],
            rtol=0,
            atol=0,
        )


def test_invalid_checkpoint_path(qlora_model, tmp_path):

    with pytest.raises(FileNotFoundError):
        load_qlora_adapter(
            model=qlora_model,
            checkpoint_path=str(tmp_path / "missing.pt"),
        )
