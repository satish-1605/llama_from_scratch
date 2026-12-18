
"""Evaluate LoRA fine-tuned LLaMA on the complete WikiText-2 validation set."""

import json
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.lora_utils import inject_lora, count_trainable_parameters
from src.models.loss import CausalLMLoss

from src.data.lora_dataset import LoRADataset
from src.data.dataset import create_dataloader
from src.training.validation import evaluate_model


BASE_CHECKPOINT = "artifacts/checkpoints/best.pt"

LORA_CHECKPOINT = (
    "artifacts/checkpoints/lora_smoke/best.pt"
)

VAL_TOKENS = "artifacts/processed/lora/val_tokens.pt"

OUTPUT_PATH = (
    "artifacts/results/lora/full_evaluation.json"
)


def load_lora_model(device: torch.device) -> Llamma:
    """Load base model and restore trained LoRA parameters."""

    base_path = Path(BASE_CHECKPOINT)
    lora_path = Path(LORA_CHECKPOINT)

    if not base_path.is_file():
        raise FileNotFoundError(f"Base checkpoint missing: {base_path}")

    if not lora_path.is_file():
        raise FileNotFoundError(f"LoRA checkpoint missing: {lora_path}")

    base_checkpoint = torch.load(
        base_path,
        map_location="cpu",
        weights_only=False,
    )

    lora_checkpoint = torch.load(
        lora_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in base_checkpoint:
        raise KeyError("Base model_state_dict missing.")

    if "model_state_dict" not in lora_checkpoint:
        raise KeyError("LoRA model_state_dict missing.")

    model_config_dict = base_checkpoint["config"]["model_config"]
    model_config = ModelConfig(**model_config_dict)

    model = Llamma(config=model_config)

    # Restore original pretrained weights first.
    model.load_state_dict(
        base_checkpoint["model_state_dict"],
        strict=True,
    )

    # Recreate the exact same LoRA architecture.
    inject_lora(
        model=model,
        target_modules=("q_proj", "v_proj"),
        rank=8,
        alpha=16.0,
        dropout=0.05,
    )

    # Restore complete trained model state.
    model.load_state_dict(
        lora_checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    statistics = count_trainable_parameters(model)

    logger.success(
        "LoRA model restored | Step={} | Trainable={}",
        lora_checkpoint.get("global_step", "N/A"),
        statistics["trainable_parameters"],
    )

    return model


def load_validation_dataset() -> LoRADataset:
    """Load the same WikiText-2 validation tokens."""

    token_path = Path(VAL_TOKENS)

    if not token_path.is_file():
        raise FileNotFoundError(
            f"Validation tokens missing: {token_path}"
        )

    tokens = torch.load(
        token_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(tokens, torch.Tensor):
        raise TypeError("Expected validation tokens as Tensor.")

    if tokens.ndim != 1:
        raise ValueError("Validation tokens must be one-dimensional.")

    return LoRADataset(
        token_ids=tokens.tolist(),
        sequence_length=512,
    )


def main():
    """Run full validation evaluation and save metrics."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("Starting full LoRA evaluation | Device={}", device)

    model = load_lora_model(device)

    val_dataset = load_validation_dataset()

    val_loader = create_dataloader(
        dataset=val_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    logger.info(
        "Validation dataset | Sequences={} | Batches={}",
        len(val_dataset),
        len(val_loader),
    )

    criterion = CausalLMLoss()

    # Evaluate ALL validation batches.
    metrics = evaluate_model(
        model=model,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        max_batches=None,
        autocast_dtype=None,
    )

    if metrics["batches"] != len(val_loader):
        raise RuntimeError("Not all validation batches were evaluated.")

    if metrics["valid_tokens"] != 294400:
        raise RuntimeError(
            f"Unexpected token count: {metrics['valid_tokens']}"
        )

    results = {
        "experiment": "lora_full_wikitext2_evaluation",
        "checkpoint": LORA_CHECKPOINT,
        "dataset": "WikiText-2",
        "sequence_length": 512,
        "batch_size": 2,
        "lora_enabled": True,
        "rank": 8,
        "alpha": 16,
        "target_modules": ["q_proj", "v_proj"],
        "total_parameters": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        **metrics,
    }

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    logger.success(
        "FULL LORA EVALUATION COMPLETED | "
        "Loss={:.6f} | Perplexity={:.4f} | Tokens={:,}",
        metrics["val_loss"],
        metrics["perplexity"],
        metrics["valid_tokens"],
    )

    logger.success("Results saved: {}", output_path)


if __name__ == "__main__":
    main()
