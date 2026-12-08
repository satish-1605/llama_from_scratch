
"""
Training loop for decoder-only language models.

Supports:
    - Single-process training.
    - Single-GPU training.
    - Multi-GPU Distributed Data Parallel training.
    - Gradient accumulation with DDP no_sync().
    - DistributedSampler epoch management.
    - Rank-zero validation, logging and checkpointing.
"""

from contextlib import nullcontext
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Iterable, List, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn

from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from loguru import logger

from configs.train_config import TrainConfig
from src.models.loss import CausalLMLoss
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.training.validation import evaluate_model
from src.training.distributed import DistributedContext


BatchType = Union[Tuple[Tensor, Tensor], List[Tensor]]


class Trainer:
    """Trainer supporting single-process and DDP execution."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        train_loader: Iterable,
        config: TrainConfig,
        scheduler: LRScheduler = None,
        val_loader: Iterable = None,
        device: Union[str, torch.device] = "cpu",
        checkpoint_dir: str = "artifacts/checkpoints",
        distributed_context: DistributedContext = None,
    ) -> None:

        if not isinstance(model, nn.Module):
            raise TypeError("model must be an nn.Module.")

        if not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be a PyTorch Optimizer.")

        if not isinstance(config, TrainConfig):
            raise TypeError("config must be a TrainConfig instance.")

        if scheduler is not None and not isinstance(scheduler, LRScheduler):
            raise TypeError("scheduler must be a PyTorch LRScheduler.")

        if not isinstance(device, (str, torch.device)):
            raise TypeError("device must be a string or torch.device.")

        if distributed_context is not None and not isinstance(
            distributed_context, DistributedContext
        ):
            raise TypeError(
                "distributed_context must be a DistributedContext."
            )

        if config.max_steps < 1:
            raise ValueError("max_steps must be greater than zero.")

        if config.gradient_accumulation_step < 1:
            raise ValueError(
                "gradient_accumulation_step must be greater than zero."
            )

        if config.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")

        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.config = config
        self.device = torch.device(device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.distributed_context = distributed_context

        self.rank = (
            distributed_context.rank
            if distributed_context is not None else 0
        )

        self.world_size = (
            distributed_context.world_size
            if distributed_context is not None else 1
        )

        self.is_distributed = (
            self.world_size > 1
            and isinstance(self.model, DDP)
        )

        self.is_main_process = self.rank == 0

        self.criterion = CausalLMLoss()

        self.global_step = 0
        self.best_val_loss = float("inf")

        self.checkpoint_dir = Path(checkpoint_dir)

        if self.is_main_process:
            self.checkpoint_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

        # Model is already moved to its device before DDP wrapping.
        # Avoid moving a DDP model again here.

        logger.info(
            "Trainer initialized | Rank={} | World Size={} | "
            "Device={} | DDP={}",
            self.rank,
            self.world_size,
            self.device,
            self.is_distributed,
        )

    @property
    def model_without_ddp(self) -> nn.Module:
        """Return the underlying model without the DDP wrapper."""

        if isinstance(self.model, DDP):
            return self.model.module

        return self.model

    def _prepare_batch(
        self,
        batch: BatchType,
    ) -> Tuple[Tensor, Tensor]:
        """Move input_ids and labels to the training device."""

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
            non_blocking=True,
        )

        labels = labels.to(
            device=self.device,
            dtype=torch.long,
            non_blocking=True,
        )

        return input_ids, labels

    
    def _save_checkpoint(self, filename: str) -> None:
        """Save checkpoint on global rank zero only."""

        if not self.is_main_process:
            return

        checkpoint_path = self.checkpoint_dir / filename

        model_config = getattr(
            self.model_without_ddp,
            "config",
            None,
        )

        saved_config = {
            "train_config": asdict(self.config),
            "model_config": (
                asdict(model_config)
                if model_config is not None
                and is_dataclass(model_config)
                else None
            ),
        }

        save_checkpoint(
            path=str(checkpoint_path),
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            global_step=self.global_step,
            best_val_loss=self.best_val_loss,
            config=saved_config,
        )

        logger.info(
            "Checkpoint saved | Rank={} | File={}",
            self.rank,
            filename,
        )

    def _synchronize_processes(self) -> None:
        """Wait until all distributed processes reach this point."""

        if self.is_distributed:
            dist.barrier()

    def resume_from_checkpoint(self, path: str) -> None:
        """Restore model, optimizer, scheduler and training progress."""

        metadata = load_checkpoint(
            path=path,
            model=self.model_without_ddp,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            device=str(self.device),
            restore_rng=False,
        )

        self.global_step = int(metadata["global_step"])
        self.best_val_loss = float(metadata["best_val_loss"])

        if self.is_distributed:
            dist.barrier()

        if self.global_step > self.config.max_steps:
            raise ValueError(
                "Checkpoint global_step exceeds configured max_steps."
            )

        if self.is_main_process:
            logger.success(
                "Training resumed | Step={} | Best Val Loss={:.6f}",
                self.global_step,
                self.best_val_loss,
            )

        self._synchronize_processes()

    def evaluate(self):
        """
        Evaluate on rank zero and distribute metrics to all ranks.

        Other ranks wait for the validation result.
        """

        if self.val_loader is None:
            raise RuntimeError(
                "Validation DataLoader is not configured."
            )

        if not self.is_distributed:
            return evaluate_model(
                model=self.model_without_ddp,
                val_loader=self.val_loader,
                criterion=self.criterion,
                device=self.device,
                max_batches=self.config.eval_steps,
            )

        payload = [None]

        if self.is_main_process:
            try:
                metrics = evaluate_model(
                    model=self.model_without_ddp,
                    val_loader=self.val_loader,
                    criterion=self.criterion,
                    device=self.device,
                    max_batches=self.config.eval_steps,
                )

                payload[0] = {
                    "status": "success",
                    "metrics": metrics,
                }

            except Exception as exc:
                payload[0] = {
                    "status": "error",
                    "message": repr(exc),
                }

        dist.broadcast_object_list(
            payload,
            src=0,
            device=self.device,
        )

        result = payload[0]

        if result["status"] == "error":
            raise RuntimeError(
                f"Rank-zero validation failed: {result['message']}"
            )

        return result["metrics"]

    def _get_sampler(self):
        """Return DistributedSampler when configured."""

        sampler = getattr(self.train_loader, "sampler", None)

        if isinstance(sampler, DistributedSampler):
            return sampler

        return None

    def train(self) -> List[float]:
        """
        Execute training for max_steps optimizer updates.

        DDP synchronizes gradients automatically on the final
        micro-batch of each gradient accumulation cycle.
        """

        if self.global_step >= self.config.max_steps:
            if self.is_main_process:
                logger.warning(
                    "Training target already reached | Step={}",
                    self.global_step,
                )
            return []

        self.model.train()

        sampler = self._get_sampler()
        epoch = 0

        if sampler is not None:
            sampler.set_epoch(epoch)

        data_iterator = iter(self.train_loader)

        self.optimizer.zero_grad(set_to_none=True)

        step_losses = []
        last_eval_step = None

        accumulation_steps = (
            self.config.gradient_accumulation_step
        )

        if self.is_main_process:
            logger.info(
                "Training started | Step={} | Target={} | World Size={}",
                self.global_step,
                self.config.max_steps,
                self.world_size,
            )

        while self.global_step < self.config.max_steps:

            accumulated_loss = 0.0
            accumulated_tokens = 0

            for micro_step in range(accumulation_steps):

                try:
                    batch = next(data_iterator)

                except StopIteration:
                    epoch += 1

                    if sampler is not None:
                        sampler.set_epoch(epoch)

                    data_iterator = iter(self.train_loader)

                    try:
                        batch = next(data_iterator)

                    except StopIteration as exc:
                        raise RuntimeError(
                            "Training DataLoader is empty."
                        ) from exc

                input_ids, labels = self._prepare_batch(batch)

                # Synchronize only on the final micro-batch.
                should_sync = (
                    micro_step == accumulation_steps - 1
                )

                if isinstance(self.model, DDP) and not should_sync:
                    sync_context = self.model.no_sync()
                else:
                    sync_context = nullcontext()

                with sync_context:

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

                    loss = self.criterion(logits, labels)

                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f"Non-finite loss at step "
                            f"{self.global_step + 1}."
                        )

                    (loss / accumulation_steps).backward()

                valid_tokens = labels.ne(-100).sum().item()

                accumulated_loss += (
                    loss.detach().item() * valid_tokens
                )

                accumulated_tokens += valid_tokens

            if accumulated_tokens == 0:
                raise RuntimeError(
                    "No valid target tokens found."
                )

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.max_grad_norm,
            )

            if not torch.isfinite(grad_norm):
                raise RuntimeError(
                    "Non-finite gradient norm detected."
                )

            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            self.optimizer.zero_grad(set_to_none=True)

            self.global_step += 1

            average_loss = (
                accumulated_loss / accumulated_tokens
            )

            step_losses.append(average_loss)

            current_lr = self.optimizer.param_groups[0]["lr"]

            if self.is_main_process:
                logger.info(
                    "Step [{}/{}] | Loss={:.4f} | "
                    "Grad Norm={:.4f} | LR={:.8e}",
                    self.global_step,
                    self.config.max_steps,
                    average_loss,
                    grad_norm.item(),
                    current_lr,
                )

            # Validation
            if (
                self.val_loader is not None
                and self.config.eval_interval > 0
                and self.global_step % self.config.eval_interval == 0
            ):
                metrics = self.evaluate()
                val_loss = metrics["val_loss"]

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss

                    self._save_checkpoint("best.pt")

                    if self.is_main_process:
                        logger.success(
                            "New best checkpoint | Step={} | "
                            "Val Loss={:.6f}",
                            self.global_step,
                            val_loss,
                        )

                last_eval_step = self.global_step

                self.model.train()

                self._synchronize_processes()

            # Periodic latest checkpoint
            if (
                self.config.save_interval > 0
                and self.global_step % self.config.save_interval == 0
            ):
                self._save_checkpoint("latest.pt")
                self._synchronize_processes()

        # Final validation
        if (
            self.val_loader is not None
            and last_eval_step != self.global_step
        ):
            metrics = self.evaluate()
            val_loss = metrics["val_loss"]

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save_checkpoint("best.pt")

                if self.is_main_process:
                    logger.success(
                        "New best checkpoint | Step={} | Val Loss={:.6f}",
                        self.global_step,
                        val_loss,
                    )

            self.model.train()

            self._synchronize_processes()

        # Final checkpoint
        self._save_checkpoint("latest.pt")
        self._synchronize_processes()

        if self.is_main_process:
            logger.success(
                "Training completed | Optimizer Steps={} | "
                "Final Loss={:.4f}",
                self.global_step,
                step_losses[-1],
            )

        return step_losses
