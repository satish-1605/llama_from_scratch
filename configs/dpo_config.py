
"""Configuration for Direct Preference Optimization training."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class DPOConfig:
    """Hyperparameters and paths for DPO training."""

    # Preference optimization
    beta: float = 0.1

    # Training
    learning_rate: float = 5e-7
    weight_decay: float = 0.01
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_steps: int = 500
    warmup_steps: int = 25
    max_grad_norm: float = 1.0

    # Sequence configuration
    max_seq_len: int = 512

    # Logging and checkpointing
    logging_steps: int = 10
    save_steps: int = 100

    # Reproducibility
    seed: int = 42

    # Runtime
    device: str = "cuda"
    use_bf16: bool = True

    # Paths
    policy_checkpoint: str = (
        "artifacts/checkpoints/sft/best.pt"
    )
    preference_train_path: str = (
        "artifacts/preference/processed/train"
    )
    preference_val_path: str = (
        "artifacts/preference/processed/val"
    )
    output_dir: str = (
        "artifacts/checkpoints/dpo"
    )
    log_dir: str = (
        "artifacts/logs/dpo"
    )

    def __post_init__(self) -> None:
        """Validate DPO training configuration."""

        if not 0.0 < self.beta:
            raise ValueError("beta must be positive.")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative.")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if self.gradient_accumulation_steps <= 0:
            raise ValueError(
                "gradient_accumulation_steps must be positive."
            )

        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")

        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError(
                "warmup_steps must be >= 0 and less than max_steps."
            )

        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")

        if self.max_seq_len < 2:
            raise ValueError("max_seq_len must be at least 2.")

        if self.logging_steps <= 0 or self.save_steps <= 0:
            raise ValueError(
                "logging_steps and save_steps must be positive."
            )

        if self.seed < 0:
            raise ValueError("seed cannot be negative.")

        if not self.device:
            raise ValueError("device cannot be empty.")

        if self.use_bf16 and self.device.startswith("cpu"):
            raise ValueError(
                "BF16 training is configured for CUDA in this experiment."
            )

    @property
    def effective_batch_size(self) -> int:
        """Return effective preference-pair batch size."""
        return (
            self.batch_size
            * self.gradient_accumulation_steps
        )

    def create_directories(self) -> None:
        """Create output and logging directories."""
        Path(self.output_dir).mkdir(
            parents=True,
            exist_ok=True,
        )
        Path(self.log_dir).mkdir(
            parents=True,
            exist_ok=True,
        )
