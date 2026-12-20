
"""Verify QLoRA adapter save/load round-trip."""

import argparse
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.lora_utils import inject_lora, get_lora_state_dict
from src.models.qlora_utils import (
    quantize_llama_model,
    load_qlora_adapter,
    save_qlora_adapter,
    verify_frozen_base_model,
)
from src.data.lora_dataset import LoRADataset


RANK = 8
ALPHA = 16.0
DROPOUT = 0.05
COMPUTE_DTYPE = torch.bfloat16


def build_qlora_model(
    checkpoint_path: str,
    device: torch.device,
) -> Llamma:
    """Build a fresh NF4-quantized model with LoRA adapters."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model_config = ModelConfig(
        **checkpoint["config"]["model_config"]
    )

    model = Llamma(config=model_config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device=device, dtype=torch.float32)

    quantize_llama_model(
        model=model,
        compute_dtype=COMPUTE_DTYPE,
        quantize_mlp=True,
    )

    inject_lora(
        model=model,
        target_modules=("q_proj", "v_proj"),
        rank=RANK,
        alpha=ALPHA,
        dropout=DROPOUT,
        adapter_dtype=COMPUTE_DTYPE,
    )

    verify_frozen_base_model(
        model,
        require_adapters=True,
    )

    model.eval()

    return model



def load_test_batch(
    token_path: str,
    sequence_length: int = 512,
) -> torch.Tensor:
    """Load deterministic validation input tokens."""

    tokens = torch.load(
        token_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(tokens, torch.Tensor):
        raise TypeError("Expected validation tokens as Tensor.")

    if tokens.ndim != 1:
        raise ValueError(
            "Expected one-dimensional validation tokens."
        )

    dataset = LoRADataset(
        token_ids=tokens.tolist(),
        sequence_length=sequence_length,
    )

    if len(dataset) == 0:
        raise RuntimeError("Validation dataset is empty.")

    sample = dataset[0]

    if not isinstance(sample, dict):
        raise TypeError("Expected dataset sample as dictionary.")

    if "input_ids" not in sample:
        raise KeyError("input_ids missing from dataset sample.")

    input_ids = sample["input_ids"]

    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("input_ids must be a Tensor.")

    if input_ids.shape != (sequence_length,):
        raise ValueError(
            f"Unexpected input shape: {input_ids.shape}"
        )

    return input_ids.unsqueeze(0)


def compare_adapters(model_a, model_b) -> None:
    """Compare adapter parameters between two models."""

    state_a = get_lora_state_dict(model_a)
    state_b = get_lora_state_dict(model_b)

    if state_a.keys() != state_b.keys():
        raise RuntimeError("Adapter state keys do not match.")

    for name in state_a:
        torch.testing.assert_close(
            state_a[name].cpu(),
            state_b[name].cpu(),
            rtol=0,
            atol=0,
            msg=f"Adapter mismatch: {name}",
        )

    logger.success(
        "Adapter equality verified | Tensors={}",
        len(state_a),
    )


def compare_logits(
    model_a,
    model_b,
    input_ids: torch.Tensor,
) -> float:
    """Compare logits produced by independently restored models."""

    model_a.eval()
    model_b.eval()

    with torch.inference_mode():
        logits_a = model_a(input_ids)
        logits_b = model_b(input_ids)

    if logits_a.shape != logits_b.shape:
        raise RuntimeError("Model output shapes do not match.")

    max_difference = (
        logits_a.float() - logits_b.float()
    ).abs().max().item()

    torch.testing.assert_close(
        logits_a.float(),
        logits_b.float(),
        rtol=1e-3,
        atol=1e-3,
    )

    logger.success(
        "Logit equality verified | Max difference={:.8f}",
        max_difference,
    )

    return max_difference


def main() -> None:
    """Execute QLoRA adapter round-trip verification."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-checkpoint",
        default="artifacts/checkpoints/best.pt",
    )

    parser.add_argument(
        "--adapter-checkpoint",
        default=(
            "artifacts/checkpoints/qlora_smoke/final_adapter.pt"
        ),
    )

    parser.add_argument(
        "--validation-tokens",
        default="artifacts/processed/lora/val_tokens.pt",
    )

    parser.add_argument(
        "--output",
        default=(
            "artifacts/checkpoints/qlora_smoke/"
            "roundtrip_adapter.pt"
        ),
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required.")

    device = torch.device("cuda")

    logger.info(
        "Starting QLoRA round-trip verification | GPU={}",
        torch.cuda.get_device_name(0),
    )

    # Model A: Restore original trained adapter.
    model_a = build_qlora_model(
        args.base_checkpoint,
        device,
    )

    load_qlora_adapter(
        model=model_a,
        checkpoint_path=args.adapter_checkpoint,
    )

    # Verify restored adapter parameters exist.
    verify_frozen_base_model(
        model_a,
        require_adapters=True,
    )

    # Save restored adapter to a new checkpoint.
    original_checkpoint = torch.load(
        args.adapter_checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    save_qlora_adapter(
        model=model_a,
        checkpoint_path=args.output,
        global_step=original_checkpoint["global_step"],
        rank=RANK,
        alpha=ALPHA,
        dropout=DROPOUT,
        base_checkpoint=args.base_checkpoint,
    )

    # Model B: Independently reconstruct and load.
    del model_a
    torch.cuda.empty_cache()

    model_b = build_qlora_model(
        args.base_checkpoint,
        device,
    )

    load_qlora_adapter(
        model=model_b,
        checkpoint_path=args.output,
    )

    verify_frozen_base_model(
        model_b,
        require_adapters=True,
    )

    # Load Model A again for independent comparison.
    model_a = build_qlora_model(
        args.base_checkpoint,
        device,
    )

    load_qlora_adapter(
        model=model_a,
        checkpoint_path=args.adapter_checkpoint,
    )

    # Compare exact adapter tensors.
    compare_adapters(model_a, model_b)

    # Compare model outputs on identical tokens.
    input_ids = load_test_batch(
        args.validation_tokens
    ).to(device)

    max_difference = compare_logits(
        model_a,
        model_b,
        input_ids,
    )

    logger.success(
        "QLoRA ROUND-TRIP PASSED | Max logit difference={:.8f}",
        max_difference,
    )


if __name__ == "__main__":
    main()
