
"""Checkpoint initialization utilities for reward model training."""

from pathlib import Path

import torch

from loguru import logger

from src.models.llama import Llamma
from src.models.reward_model import RewardModel


def initialize_reward_model(
    sft_checkpoint_path: str | Path,
    backbone: Llamma,
    device: str | torch.device = "cpu",
) -> RewardModel:
    """
    Initialize a reward model from an existing SFT checkpoint.

    The SFT checkpoint initializes the LLaMA backbone.
    The scalar reward head retains its random initialization.

    Args:
        sft_checkpoint_path: Existing SFT best.pt checkpoint.
        backbone: Newly initialized LLaMA architecture.
        device: Checkpoint loading device.

    Returns:
        Initialized RewardModel.
    """
    checkpoint_path = Path(sft_checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"SFT checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "SFT checkpoint does not contain model_state_dict."
        )

    backbone.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    reward_model = RewardModel(backbone)

    reward_model.to(device)

    logger.success(
        "Reward model initialized from SFT checkpoint | "
        "Checkpoint={} | SFT Step={}",
        checkpoint_path,
        checkpoint.get("global_step", "unknown"),
    )

    return reward_model
