
"""Utilities for comparing pretrained and SFT checkpoints."""

from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch.utils.data import DataLoader

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.loss import CausalLMLoss
from src.training.validation import evaluate_model


def load_evaluation_model(
    checkpoint_path: Path,
    device: torch.device,
    model_config: ModelConfig | None = None,
) -> tuple[Llamma, dict[str, Any]]:
    """Load model weights and checkpoint metadata for evaluation."""

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    config = model_config or ModelConfig()
    model = Llamma(config=config)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a dictionary.")

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"model_state_dict missing in {checkpoint_path}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    metadata = {
        "checkpoint": str(checkpoint_path),
        "global_step": checkpoint.get("global_step"),
        "best_val_loss": checkpoint.get("best_val_loss"),
    }

    logger.info(
        "Checkpoint loaded | Path={} | Step={}",
        checkpoint_path,
        metadata["global_step"],
    )

    return model, metadata


def evaluate_checkpoint(
    checkpoint_path: Path,
    val_loader: DataLoader,
    device: torch.device,
    model_config: ModelConfig | None = None,
) -> dict[str, Any]:
    """Evaluate one checkpoint on the complete assistant-only dataset."""

    model, metadata = load_evaluation_model(
        checkpoint_path=checkpoint_path,
        device=device,
        model_config=model_config,
    )

    criterion = CausalLMLoss()

    metrics = evaluate_model(
        model=model,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        max_batches=None,
        autocast_dtype=None,
    )

    result = {
        **metadata,
        "val_loss": float(metrics["val_loss"]),
        "perplexity": float(metrics["perplexity"]),
        "valid_tokens": int(metrics["valid_tokens"]),
        "batches": int(metrics["batches"]),
    }

    logger.success(
        "Checkpoint evaluation | {} | Loss={:.6f} | PPL={:.4f} | "
        "Tokens={}",
        checkpoint_path.name,
        result["val_loss"],
        result["perplexity"],
        result["valid_tokens"],
    )

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def compare_checkpoints(
    checkpoints: dict[str, Path],
    val_loader: DataLoader,
    device: torch.device,
    model_config: ModelConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate named checkpoints using the same validation loader."""

    if not checkpoints:
        raise ValueError("At least one checkpoint must be provided.")

    results = {}

    for checkpoint_name, checkpoint_path in checkpoints.items():
        logger.info(
            "Evaluating checkpoint: {}",
            checkpoint_name,
        )

        results[checkpoint_name] = evaluate_checkpoint(
            checkpoint_path=checkpoint_path,
            val_loader=val_loader,
            device=device,
            model_config=model_config,
        )

    return results
