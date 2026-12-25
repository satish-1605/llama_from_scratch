
"""Checkpoint utilities for PPO-based RLHF training."""

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from src.rlhf_ppo.ppo_trainer import PPOTrainer


CHECKPOINT_VERSION = 1


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, CPU and CUDA random states."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore previously captured random states."""
    if not isinstance(state, dict):
        raise TypeError("RNG state must be a dictionary.")

    required = {"python", "numpy", "torch"}
    missing = required - set(state)

    if missing:
        raise KeyError(f"RNG state missing keys: {missing}")

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])

    logger.info("PPO RNG states restored.")


def _validate_trainer(trainer: PPOTrainer) -> None:
    """Validate the supplied PPO trainer."""
    if not isinstance(trainer, PPOTrainer):
        raise TypeError("trainer must be a PPOTrainer instance.")

    if trainer.global_step < 0:
        raise ValueError("Trainer global_step cannot be negative.")


def save_ppo_checkpoint(
    path: str | Path,
    trainer: PPOTrainer,
    config: dict[str, Any] | None = None,
) -> Path:
    """Save all PPO models, optimizers, configuration and RNG states.

    The checkpoint is written atomically using a temporary file.
    """
    _validate_trainer(trainer)

    if config is not None and not isinstance(config, dict):
        raise TypeError("config must be a dictionary or None.")

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,

        "policy_model_state_dict":
            trainer.policy_model.state_dict(),

        "reference_model_state_dict":
            trainer.reference_model.state_dict(),

        "reward_model_state_dict":
            trainer.reward_model.state_dict(),

        "value_model_state_dict":
            trainer.value_model.state_dict(),

        "policy_optimizer_state_dict":
            trainer.policy_optimizer.state_dict(),

        "value_optimizer_state_dict":
            trainer.value_optimizer.state_dict(),

        "global_step": trainer.global_step,

        "rng_state": capture_rng_state(),

        "config": config or {},

        "ppo_hyperparameters": {
            "beta": trainer.beta,
            "gamma": trainer.gamma,
            "gae_lambda": trainer.gae_lambda,
            "clip_epsilon": trainer.clip_epsilon,
            "value_coefficient": trainer.value_coefficient,
            "entropy_coefficient": trainer.entropy_coefficient,
            "max_grad_norm": trainer.max_grad_norm,
            "ppo_epochs": trainer.ppo_epochs,
            "minibatch_size": trainer.minibatch_size,
            "max_new_tokens": trainer.max_new_tokens,
            "temperature": trainer.temperature,
            "top_k": trainer.top_k,
        },
    }

    temporary_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix + ".tmp"
    )

    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(checkpoint_path)

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    logger.success(
        "PPO checkpoint saved | Path={} | Global step={}",
        checkpoint_path,
        trainer.global_step,
    )

    return checkpoint_path


def load_ppo_checkpoint(
    path: str | Path,
    trainer: PPOTrainer,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore a complete PPO training checkpoint.

    The trainer architecture and optimizer objects must already
    be initialized before calling this function.
    """
    _validate_trainer(trainer)

    checkpoint_path = Path(path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"PPO checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=trainer.device,
        weights_only=False,
    )

    required_keys = {
        "checkpoint_version",
        "policy_model_state_dict",
        "reference_model_state_dict",
        "reward_model_state_dict",
        "value_model_state_dict",
        "policy_optimizer_state_dict",
        "value_optimizer_state_dict",
        "global_step",
        "rng_state",
    }

    missing_keys = required_keys - set(checkpoint)

    if missing_keys:
        raise KeyError(
            f"PPO checkpoint missing keys: {missing_keys}"
        )

    if checkpoint["checkpoint_version"] != CHECKPOINT_VERSION:
        raise ValueError(
            "Unsupported PPO checkpoint version: "
            f"{checkpoint['checkpoint_version']}"
        )

    global_step = checkpoint["global_step"]

    if (
        not isinstance(global_step, int)
        or isinstance(global_step, bool)
        or global_step < 0
    ):
        raise ValueError("Invalid global_step in PPO checkpoint.")

    # Restore all four models.
    trainer.policy_model.load_state_dict(
        checkpoint["policy_model_state_dict"],
        strict=True,
    )

    trainer.reference_model.load_state_dict(
        checkpoint["reference_model_state_dict"],
        strict=True,
    )

    trainer.reward_model.load_state_dict(
        checkpoint["reward_model_state_dict"],
        strict=True,
    )

    trainer.value_model.load_state_dict(
        checkpoint["value_model_state_dict"],
        strict=True,
    )

    # Restore both optimizers.
    trainer.policy_optimizer.load_state_dict(
        checkpoint["policy_optimizer_state_dict"]
    )

    trainer.value_optimizer.load_state_dict(
        checkpoint["value_optimizer_state_dict"]
    )

    trainer.global_step = global_step

    # Reassert the frozen-model invariants.
    trainer._freeze_model(trainer.reference_model)
    trainer._freeze_model(trainer.reward_model)

    trainer.policy_model.train()
    trainer.value_model.train()

    if restore_rng:
        restore_rng_state(checkpoint["rng_state"])

    logger.success(
        "PPO checkpoint restored | Path={} | Global step={}",
        checkpoint_path,
        trainer.global_step,
    )

    return {
        "global_step": trainer.global_step,
        "config": checkpoint.get("config", {}),
        "ppo_hyperparameters": checkpoint.get(
            "ppo_hyperparameters", {}
        ),
    }
