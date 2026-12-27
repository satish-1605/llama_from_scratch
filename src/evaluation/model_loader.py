
"""Model loading utilities for Base vs LoRA evaluation."""

from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.lora_utils import inject_lora


BASE_CHECKPOINT = Path(
    "artifacts/checkpoints/base_model/best.pt"
)

LORA_CHECKPOINT = Path(
    "artifacts/checkpoints/lora/best.pt"
)


def load_checkpoint(path: Path) -> dict:
    """Load and validate a training checkpoint."""

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary.")

    if "model_state_dict" not in checkpoint:
        raise KeyError("model_state_dict missing.")

    if not isinstance(checkpoint.get("config"), dict):
        raise TypeError("Checkpoint config must be a dictionary.")

    return checkpoint


def load_base_model(
    checkpoint_path: Path,
    device: torch.device,
    attention_backend: str = "sdpa",
) -> tuple[Llamma, ModelConfig]:
    """Load the original pretrained base model."""

    checkpoint = load_checkpoint(checkpoint_path)

    model_config_dict = checkpoint["config"].get("model_config")

    if not isinstance(model_config_dict, dict):
        raise ValueError("model_config missing from checkpoint.")

    model_config = ModelConfig(**model_config_dict)
    model_config.attention_backend = attention_backend

    model = Llamma(config=model_config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    logger.success(
        "Base model loaded | Step={} | Val Loss={:.6f}",
        checkpoint["global_step"],
        checkpoint["best_val_loss"],
    )

    return model, model_config


def load_lora_model(
    base_checkpoint_path: Path,
    lora_checkpoint_path: Path,
    device: torch.device,
    attention_backend: str = "sdpa",
) -> tuple[Llamma, ModelConfig]:
    """Load pretrained base model and apply trained LoRA adapters."""

    if device.type != "cuda":
        raise RuntimeError(
            "Current LoRA injection implementation requires CUDA."
        )

    base_checkpoint = load_checkpoint(base_checkpoint_path)
    lora_checkpoint = load_checkpoint(lora_checkpoint_path)

    base_config_dict = base_checkpoint["config"].get("model_config")
    lora_config_dict = lora_checkpoint["config"].get("model_config")

    if not isinstance(base_config_dict, dict):
        raise ValueError("Base model configuration missing.")

    if not isinstance(lora_config_dict, dict):
        raise ValueError("LoRA model configuration missing.")

    if base_config_dict != lora_config_dict:
        raise ValueError(
            "Base and LoRA model configurations do not match."
        )

    model_config = ModelConfig(**base_config_dict)
    model_config.attention_backend = attention_backend

    model = Llamma(config=model_config)

    # 1. Load original pretrained weights.
    model.load_state_dict(
        base_checkpoint["model_state_dict"],
        strict=True,
    )

    # 2. Move to CUDA before LoRA injection.
    model.to(device)

    # 3. Inject adapters into attention projections.
    inject_lora(
        model=model,
        target_modules=("q_proj", "v_proj"),
        rank=8,
        alpha=16.0,
        dropout=0.05,
        adapter_dtype=torch.bfloat16,
    )

    # 4. Load complete fine-tuned model state.
    model.load_state_dict(
        lora_checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    logger.success(
        "LoRA model loaded | Step={} | Val Loss={:.6f}",
        lora_checkpoint["global_step"],
        lora_checkpoint["best_val_loss"],
    )

    return model, model_config
