
"""Evaluate pretrained base LLaMA on WikiText-2 validation."""

import json
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.loss import CausalLMLoss

from src.data.lora_dataset import LoRADataset
from src.data.dataset import create_dataloader
from src.training.validation import evaluate_model


def load_base_model(
    checkpoint_path: str,
    device: torch.device,
) -> Llamma:
    """Load the original pretrained model without LoRA."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("model_state_dict missing from checkpoint.")

    checkpoint_config = checkpoint.get("config", {})
    model_config_dict = checkpoint_config.get("model_config")

    if model_config_dict is None:
        raise KeyError(
            "config['model_config'] missing from checkpoint."
        )

    model_config = ModelConfig(**model_config_dict)

    model = Llamma(config=model_config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    logger.success(
        "Base model loaded | Device={} | Checkpoint={}",
        device,
        checkpoint_path,
    )

    return model


def load_validation_dataset(
    token_path: str,
    sequence_length: int = 512,
) -> LoRADataset:
    """Load the previously tokenized validation dataset."""

    token_path = Path(token_path)

    if not token_path.is_file():
        raise FileNotFoundError(
            f"Validation tokens not found: {token_path}"
        )

    tokens = torch.load(
        token_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(tokens, torch.Tensor):
        raise TypeError("Saved validation tokens must be a tensor.")

    if tokens.ndim != 1:
        raise ValueError("Validation tokens must be one-dimensional.")

    return LoRADataset(
        token_ids=tokens.tolist(),
        sequence_length=sequence_length,
    )


def main():
    """Run baseline evaluation and save metrics."""

    checkpoint_path = "artifacts/checkpoints/best.pt"

    validation_token_path = (
        "artifacts/processed/lora/val_tokens.pt"
    )

    output_path = Path(
        "artifacts/results/lora/base_baseline.json"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("Starting base model baseline evaluation.")

    # 1. Load original pretrained model.
    model = load_base_model(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    # 2. Load WikiText-2 validation data.
    val_dataset = load_validation_dataset(
        token_path=validation_token_path,
        sequence_length=512,
    )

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

    # 3. Initialize existing causal LM loss.
    criterion = CausalLMLoss()

    # 4. Evaluate the original model.
    metrics = evaluate_model(
        model=model,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        max_batches=None,
        autocast_dtype=None,
    )

    # 5. Save reproducible baseline metrics.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {
        "experiment": "base_model_wikitext2_baseline",
        "checkpoint": checkpoint_path,
        "dataset": "WikiText-2",
        "sequence_length": 512,
        "batch_size": 2,
        "lora_enabled": False,
        "total_parameters": model.count_parameters()[
            "total_parameters"
        ],
        **metrics,
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    logger.success(
        "BASELINE EVALUATION COMPLETED | "
        "Loss={:.6f} | Perplexity={:.4f} | "
        "Tokens={:,}",
        metrics["val_loss"],
        metrics["perplexity"],
        metrics["valid_tokens"],
    )

    logger.success(
        "Baseline results saved: {}",
        output_path,
    )


if __name__ == "__main__":
    main()
