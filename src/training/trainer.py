
"""
Single-GPU training loop for decoder-only language models.

The trainer consumes pre-packed input_ids and labels directly.
No additional next-token shifting is performed.

Features:
    - AdamW optimizer integration
    - Warmup + cosine scheduler integration
    - Causal language modeling loss
    - Gradient accumulation
    - Gradient clipping
    - Max optimizer step-based training
    - Training metrics and logging
"""

from typing import Iterable, List, Tuple, Union

import torch
import torch.nn as nn

from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from loguru import logger

from configs.train_config import TrainConfig
from src.models.loss import CausalLMLoss


BatchType = Union[Tuple[Tensor, Tensor], List[Tensor]]


class Trainer:
    """Trainer for single-GPU decoder-only language model training."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        train_loader: Iterable,
        config: TrainConfig,
        scheduler: LRScheduler = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        """
        Initialize the single-GPU trainer.

        Args:
            model: Decoder-only language model.
            optimizer: PyTorch optimizer.
            train_loader: DataLoader returning (input_ids, labels).
            config: Training configuration.
            scheduler: Optional learning rate scheduler.
            device: CPU or CUDA device.
        """

        if not isinstance(model, nn.Module):
            raise TypeError("model must be an nn.Module.")

        if not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be a PyTorch Optimizer.")

        if not isinstance(config, TrainConfig):
            raise TypeError("config must be a TrainConfig instance.")

        if scheduler is not None and not isinstance(
            scheduler, LRScheduler
        ):
            raise TypeError("scheduler must be a PyTorch LRScheduler.")

        if not isinstance(device, (str, torch.device)):
            raise TypeError("device must be a string or torch.device.")

        if (
            isinstance(config.max_steps, bool)
            or not isinstance(config.max_steps, int)
        ):
            raise TypeError("max_steps must be an integer.")

        if config.max_steps < 1:
            raise ValueError("max_steps must be greater than zero.")

        if (
            isinstance(config.gradient_accumulation_step, bool)
            or not isinstance(config.gradient_accumulation_step, int)
        ):
            raise TypeError(
                "gradient_accumulation_step must be an integer."
            )

        if config.gradient_accumulation_step < 1:
            raise ValueError(
                "gradient_accumulation_step must be greater than zero."
            )

        if (
            isinstance(config.max_grad_norm, bool)
            or not isinstance(config.max_grad_norm, (int, float))
        ):
            raise TypeError("max_grad_norm must be numeric.")

        if (
            not torch.isfinite(torch.tensor(float(config.max_grad_norm)))
            or config.max_grad_norm <= 0
        ):
            raise ValueError(
                "max_grad_norm must be finite and greater than zero."
            )

        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.scheduler = scheduler
        self.config = config

        self.device = torch.device(device)

        self.criterion = CausalLMLoss()

        self.global_step = 0

        self.model.to(self.device)

        logger.info(
            "Trainer initialized | "
            f"Device={self.device} | "
            f"Max Steps={config.max_steps} | "
            f"Accumulation Steps={config.gradient_accumulation_step}"
        )

    def _prepare_batch(
        self,
        batch: BatchType,
    ) -> Tuple[Tensor, Tensor]:
        """
        Move pre-packed input_ids and labels to the training device.

        No sequence shifting is performed.

        Args:
            batch: Tuple containing input_ids and labels.

        Returns:
            input_ids: [B, T]
            labels: [B, T]
        """

        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise TypeError(
                "Expected batch as (input_ids, labels)."
            )

        input_ids, labels = batch

        if not isinstance(input_ids, Tensor) or not isinstance(
            labels, Tensor
        ):
            raise TypeError(
                "input_ids and labels must be torch.Tensor."
            )

        if input_ids.ndim != 2 or labels.ndim != 2:
            raise ValueError(
                "input_ids and labels must have shape [B, T]."
            )

        if input_ids.shape != labels.shape:
            raise ValueError(
                "input_ids and labels must have identical shapes."
            )

        if input_ids.numel() == 0:
            raise ValueError("Training batch cannot be empty.")

        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs.")

        if labels.dtype not in (torch.int32, torch.int64):
            raise TypeError("labels must contain integer token IDs.")

        input_ids = input_ids.to(
            device=self.device,
            dtype=torch.long,
        )

        labels = labels.to(
            device=self.device,
            dtype=torch.long,
        )

        return input_ids, labels

    def _get_next_batch(self, data_iterator):
        """
        Get the next batch and restart the DataLoader when exhausted.

        Args:
            data_iterator: Current DataLoader iterator.

        Returns:
            Next batch and updated iterator.
        """

        try:
            batch = next(data_iterator)

        except StopIteration:
            data_iterator = iter(self.train_loader)

            try:
                batch = next(data_iterator)

            except StopIteration as exc:
                raise RuntimeError(
                    "Training DataLoader is empty."
                ) from exc

        return batch, data_iterator

    def train(self) -> List[float]:
        """
        Execute training for config.max_steps optimizer updates.

        Each optimizer update accumulates gradients over the configured
        number of micro-batches.

        Returns:
            List of training losses, one per optimizer update.
        """

        self.model.train()

        data_iterator = iter(self.train_loader)

        self.optimizer.zero_grad(set_to_none=True)

        step_losses = []

        accumulation_steps = (
            self.config.gradient_accumulation_step
        )

        logger.info(
            "Training started | "
            f"Max Steps={self.config.max_steps}"
        )

        for step in range(self.config.max_steps):

            accumulated_loss = 0.0
            accumulated_tokens = 0

            for _ in range(accumulation_steps):

                batch, data_iterator = self._get_next_batch(
                    data_iterator
                )

                input_ids, labels = self._prepare_batch(batch)

                # Forward pass.
                logits = self.model(input_ids)

                if not isinstance(logits, Tensor):
                    raise TypeError(
                        "Model must return logits as a Tensor."
                    )

                if logits.ndim != 3:
                    raise ValueError(
                        "Logits must have shape [B, T, V]."
                    )

                if logits.shape[:2] != labels.shape:
                    raise ValueError(
                        "Logits and labels dimensions do not match."
                    )

                # Causal LM loss.
                # Labels are already shifted in packed dataset.
                loss = self.criterion(logits, labels)

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss detected at step {step + 1}."
                    )

                # Gradient accumulation.
                scaled_loss = loss / accumulation_steps

                scaled_loss.backward()

                valid_tokens = labels.ne(-100).sum().item()

                accumulated_loss += (
                    loss.detach().item() * valid_tokens
                )

                accumulated_tokens += valid_tokens

            if accumulated_tokens == 0:
                raise RuntimeError(
                    "No valid target tokens found in accumulated batches."
                )

            # Gradient clipping after all micro-batches.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.max_grad_norm,
            )

            if not torch.isfinite(grad_norm):
                raise RuntimeError(
                    f"Non-finite gradient norm at step {step + 1}."
                )

            # Update model parameters.
            self.optimizer.step()

            # Scheduler advances once per optimizer update.
            if self.scheduler is not None:
                self.scheduler.step()

            self.optimizer.zero_grad(set_to_none=True)

            self.global_step += 1

            average_loss = accumulated_loss / accumulated_tokens

            step_losses.append(average_loss)

            current_lr = self.optimizer.param_groups[0]["lr"]

            logger.info(
                f"Step [{self.global_step}/{self.config.max_steps}] | "
                f"Loss={average_loss:.4f} | "
                f"Grad Norm={grad_norm.item():.4f} | "
                f"LR={current_lr:.8e}"
            )

        logger.success(
            "Training completed | "
            f"Optimizer Steps={self.global_step} | "
            f"Final Loss={step_losses[-1]:.4f}"
        )

        return step_losses