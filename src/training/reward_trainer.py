
"""Training pipeline for pairwise reward models."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torch.optim import Optimizer
from torch.utils.data import DataLoader

from loguru import logger

from src.models.reward_model import RewardModel
from src.training.reward_loss import pairwise_reward_loss


class RewardTrainer:
    """Train and evaluate a reward model using preference pairs."""

    def __init__(
        self,
        model: RewardModel,
        optimizer: Optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        device: str | torch.device,
        checkpoint_dir: str | Path,
        max_grad_norm: float = 1.0,
    ) -> None:
        """
        Initialize the reward model trainer.

        Args:
            model: Initialized reward model.
            optimizer: Optimizer for trainable reward model parameters.
            train_loader: Training preference DataLoader.
            val_loader: Optional validation DataLoader.
            device: Training device.
            checkpoint_dir: Directory for reward checkpoints.
            max_grad_norm: Maximum gradient norm.
        """
        if not isinstance(model, RewardModel):
            raise TypeError("model must be a RewardModel.")

        if not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be a PyTorch Optimizer.")

        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.checkpoint_dir = Path(checkpoint_dir)
        self.max_grad_norm = max_grad_norm

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.global_step = 0
        self.best_val_loss = float("inf")

        logger.info(
            "RewardTrainer initialized | Device={} | "
            "Train batches={} | Validation batches={}",
            self.device,
            len(train_loader),
            len(val_loader) if val_loader is not None else 0,
        )

    def _move_batch(
        self,
        batch: dict[str, Any],
    ) -> dict[str, Any]:
        """Move tensor batch fields to the configured device."""
        return {
            key: value.to(self.device, non_blocking=True)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in batch.items()
        }

    def _compute_batch(
        self,
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Calculate chosen/rejected rewards and pairwise loss.

        Returns:
            loss, chosen_rewards, rejected_rewards.
        """
        chosen_rewards = self.model(
            input_ids=batch["chosen_input_ids"],
            attention_mask=batch["chosen_attention_mask"],
        )

        rejected_rewards = self.model(
            input_ids=batch["rejected_input_ids"],
            attention_mask=batch["rejected_attention_mask"],
        )

        loss = pairwise_reward_loss(
            chosen_rewards,
            rejected_rewards,
        )

        return loss, chosen_rewards, rejected_rewards

    def train_epoch(self) -> dict[str, float]:
        """Train the reward model for one epoch."""
        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_examples = 0

        for batch in self.train_loader:
            batch = self._move_batch(batch)

            self.optimizer.zero_grad(set_to_none=True)

            loss, chosen_rewards, rejected_rewards = (
                self._compute_batch(batch)
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite reward loss at step {self.global_step}."
                )

            loss.backward()

            nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.max_grad_norm,
            )

            self.optimizer.step()

            batch_size = chosen_rewards.size(0)

            total_loss += loss.detach().item() * batch_size

            total_correct += (
                chosen_rewards.detach() > rejected_rewards.detach()
            ).sum().item()

            total_examples += batch_size
            self.global_step += 1

            if self.global_step % 10 == 0:
                logger.info(
                    "Reward training | Step={} | Loss={:.6f}",
                    self.global_step,
                    loss.item(),
                )

        if total_examples == 0:
            raise ValueError("Training DataLoader produced no examples.")

        metrics = {
            "loss": total_loss / total_examples,
            "preference_accuracy": total_correct / total_examples,
        }

        logger.success(
            "Reward training epoch completed | Loss={:.6f} | "
            "Preference Accuracy={:.4f}",
            metrics["loss"],
            metrics["preference_accuracy"],
        )

        return metrics

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """Evaluate pairwise reward loss and preference accuracy."""
        if self.val_loader is None:
            raise ValueError("Validation DataLoader is not configured.")

        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_examples = 0

        for batch in self.val_loader:
            batch = self._move_batch(batch)

            loss, chosen_rewards, rejected_rewards = (
                self._compute_batch(batch)
            )

            batch_size = chosen_rewards.size(0)

            total_loss += loss.item() * batch_size

            total_correct += (
                chosen_rewards > rejected_rewards
            ).sum().item()

            total_examples += batch_size

        if total_examples == 0:
            raise ValueError("Validation DataLoader produced no examples.")

        metrics = {
            "loss": total_loss / total_examples,
            "preference_accuracy": total_correct / total_examples,
        }

        logger.info(
            "Reward validation | Loss={:.6f} | "
            "Preference Accuracy={:.4f}",
            metrics["loss"],
            metrics["preference_accuracy"],
        )

        return metrics

    def save_checkpoint(
        self,
        filename: str = "latest.pt",
        epoch: int = 0,
        metrics: dict[str, float] | None = None,
    ) -> Path:
        """Save reward model and optimizer states atomically."""
        if Path(filename).name != filename:
            raise ValueError("filename must be a plain filename.")

        checkpoint_path = self.checkpoint_dir / filename
        temporary_path = checkpoint_path.with_suffix(
            checkpoint_path.suffix + ".tmp"
        )

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
            "metrics": metrics or {},
        }

        try:
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(checkpoint_path)
        except Exception:
            if temporary_path.exists():
                temporary_path.unlink()
            raise

        logger.success(
            "Reward checkpoint saved | Path={} | Step={}",
            checkpoint_path,
            self.global_step,
        )

        return checkpoint_path

    def fit(self, epochs: int) -> list[dict[str, Any]]:
        """Train and validate the reward model across epochs."""
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer.")

        history = []

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch()

            val_metrics = (
                self.evaluate()
                if self.val_loader is not None
                else None
            )

            epoch_result = {
                "epoch": epoch,
                "train": train_metrics,
                "validation": val_metrics,
            }

            history.append(epoch_result)

            self.save_checkpoint(
                filename="latest.pt",
                epoch=epoch,
                metrics={
                    **{
                        f"train_{key}": value
                        for key, value in train_metrics.items()
                    },
                    **{
                        f"val_{key}": value
                        for key, value in (val_metrics or {}).items()
                    },
                },
            )

            if (
                val_metrics is not None
                and val_metrics["loss"] < self.best_val_loss
            ):
                self.best_val_loss = val_metrics["loss"]

                self.save_checkpoint(
                    filename="best.pt",
                    epoch=epoch,
                    metrics=val_metrics,
                )

        logger.success(
            "Reward model training completed | Epochs={} | Steps={}",
            epochs,
            self.global_step,
        )

        return history
