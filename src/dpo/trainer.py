
"""Complete training utilities for Direct Preference Optimization."""

from pathlib import Path
from configs.model_config import ModelConfig
from src.models.llama import Llamma
from contextlib import nullcontext
from dataclasses import asdict
from itertools import islice
from typing import Any, Iterable, Union

import torch
import torch.nn as nn

from loguru import logger

from configs.dpo_config import DPOConfig
from src.dpo.log_probs import compute_sequence_log_probs
from src.dpo.dpo_loss import compute_dpo_loss
from src.training.optimizer import create_adamw_optimizer
from src.training.scheduler import create_warmup_cosine_scheduler
from src.training.checkpoint import save_checkpoint, load_checkpoint


class DPOTrainer:
    """Train a policy model using Direct Preference Optimization."""

    def __init__(
        self,
        policy_model: nn.Module,
        reference_model: nn.Module,
        train_loader: Iterable,
        val_loader: Iterable,
        config: DPOConfig,
        device: str | torch.device | None = None,
    ) -> None:
        """Initialize DPO training components."""

        if not isinstance(policy_model, nn.Module):
            raise TypeError("policy_model must be an nn.Module.")

        if not isinstance(reference_model, nn.Module):
            raise TypeError("reference_model must be an nn.Module.")

        if policy_model is reference_model:
            raise ValueError("Policy and reference must be independent.")

        if not isinstance(config, DPOConfig):
            raise TypeError("config must be a DPOConfig instance.")

        if train_loader is None or val_loader is None:
            raise ValueError("Train and validation loaders are required.")

        policy_parameters = {
            id(p) for p in policy_model.parameters()
        }
        reference_parameters = {
            id(p) for p in reference_model.parameters()
        }

        if policy_parameters.intersection(reference_parameters):
            raise ValueError("Policy and reference parameters must be independent.")

        if any(p.requires_grad for p in reference_model.parameters()):
            raise ValueError("Reference model must be frozen.")

        if reference_model.training:
            raise ValueError("Reference model must be in evaluation mode.")

        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = torch.device(
            device if device is not None else config.device
        )

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

        if config.use_bf16:
            if self.device.type != "cuda":
                raise ValueError("BF16 training requires CUDA.")

            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("This CUDA device does not support BF16.")

        self.policy_model = policy_model.to(self.device)
        self.reference_model = reference_model.to(self.device)

        self.policy_model.requires_grad_(True)
        self.policy_model.train()

        self.reference_model.requires_grad_(False)
        self.reference_model.eval()

        self.optimizer = create_adamw_optimizer(
            model=self.policy_model,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.scheduler = create_warmup_cosine_scheduler(
            optimizer=self.optimizer,
            total_steps=config.max_steps,
            warmup_steps=config.warmup_steps,
            min_lr_ratio=0.1,
        )

        self.global_step = 0
        self.best_val_loss = float("inf")

        self.output_dir = Path(config.output_dir)
        self.log_dir = Path(config.log_dir)

        config.create_directories()

        logger.info(
            "DPOTrainer initialized | Device={} | "
            "Effective batch size={} | Max steps={}",
            self.device,
            config.effective_batch_size,
            config.max_steps,
        )

    def _autocast_context(self):
        """Return the appropriate mixed-precision context."""

        if self.config.use_bf16:
            return torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            )

        return torch.autocast(
            device_type=self.device.type,
            enabled=False,
        )

    def _prepare_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Move model inputs and masks to the training device."""

        required = (
            "chosen_input_ids",
            "chosen_attention_mask",
            "chosen_response_mask",
            "rejected_input_ids",
            "rejected_attention_mask",
            "rejected_response_mask",
        )

        if not isinstance(batch, dict):
            raise TypeError("Every DPO batch must be a dictionary.")

        missing = set(required) - set(batch)

        if missing:
            raise ValueError(
                f"Missing DPO batch fields: {sorted(missing)}"
            )

        prepared = {}

        for key in required:
            value = batch[key]

            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{key} must be a tensor.")

            prepared[key] = value.to(
                device=self.device,
                dtype=torch.long,
                non_blocking=True,
            )

        batch_size = prepared["chosen_input_ids"].shape[0]

        for key in required:
            if prepared[key].shape[0] != batch_size:
                raise ValueError("Inconsistent batch dimensions.")

        return prepared

    def _compute_batch(
        self,
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Calculate DPO loss and preference metrics for one batch."""

        batch = self._prepare_batch(batch)

        with self._autocast_context():
            chosen_logits = self.policy_model(
                batch["chosen_input_ids"]
            )

            rejected_logits = self.policy_model(
                batch["rejected_input_ids"]
            )

            policy_chosen_logps, _ = compute_sequence_log_probs(
                logits=chosen_logits,
                input_ids=batch["chosen_input_ids"],
                response_mask=batch["chosen_response_mask"],
                attention_mask=batch["chosen_attention_mask"],
            )

            policy_rejected_logps, _ = compute_sequence_log_probs(
                logits=rejected_logits,
                input_ids=batch["rejected_input_ids"],
                response_mask=batch["rejected_response_mask"],
                attention_mask=batch["rejected_attention_mask"],
            )

        with torch.no_grad():
            with self._autocast_context():
                reference_chosen_logits = self.reference_model(
                    batch["chosen_input_ids"]
                )

                reference_rejected_logits = self.reference_model(
                    batch["rejected_input_ids"]
                )

                reference_chosen_logps, _ = compute_sequence_log_probs(
                    logits=reference_chosen_logits,
                    input_ids=batch["chosen_input_ids"],
                    response_mask=batch["chosen_response_mask"],
                    attention_mask=batch["chosen_attention_mask"],
                )

                reference_rejected_logps, _ = compute_sequence_log_probs(
                    logits=reference_rejected_logits,
                    input_ids=batch["rejected_input_ids"],
                    response_mask=batch["rejected_response_mask"],
                    attention_mask=batch["rejected_attention_mask"],
                )

        losses, chosen_rewards, rejected_rewards = compute_dpo_loss(
            policy_chosen_logps=policy_chosen_logps,
            policy_rejected_logps=policy_rejected_logps,
            reference_chosen_logps=reference_chosen_logps,
            reference_rejected_logps=reference_rejected_logps,
            beta=self.config.beta,
        )

        metrics = {
            "loss": losses.detach().float().mean(),
            "chosen_reward": chosen_rewards.detach().float().mean(),
            "rejected_reward": rejected_rewards.detach().float().mean(),
            "reward_margin": (
                chosen_rewards - rejected_rewards
            ).detach().float().mean(),
            "reward_accuracy": (
                chosen_rewards > rejected_rewards
            ).float().mean(),
        }

        return losses.mean(), metrics

    def _next_batch(self, iterator, loader):
        """Return the next batch and restart the loader when exhausted."""

        try:
            batch = next(iterator)
            return batch, iterator

        except StopIteration:
            iterator = iter(loader)

            try:
                batch = next(iterator)
            except StopIteration as error:
                raise RuntimeError("DataLoader is empty.") from error

            return batch, iterator

    def _train_optimizer_step(
        self,
        batches: list[dict[str, Any]],
    ) -> dict[str, float]:
        """Accumulate gradients and perform one optimizer update."""

        if not batches:
            raise ValueError("At least one micro-batch is required.")

        prepared_batches = [
            self._prepare_batch(batch)
            for batch in batches
        ]

        total_examples = sum(
            batch["chosen_input_ids"].shape[0]
            for batch in prepared_batches
        )

        if total_examples == 0:
            raise ValueError("Accumulated batch cannot be empty.")

        self.optimizer.zero_grad(set_to_none=True)

        metric_sums = {
            "loss": 0.0,
            "chosen_reward": 0.0,
            "rejected_reward": 0.0,
            "reward_margin": 0.0,
            "reward_accuracy": 0.0,
        }

        for batch in prepared_batches:
            batch_size = batch["chosen_input_ids"].shape[0]

            loss, metrics = self._compute_batch(batch)

            # Weight each micro-batch by its actual example count.
            weighted_loss = loss * (batch_size / total_examples)
            weighted_loss.backward()

            for key, value in metrics.items():
                metric_sums[key] += (
                    value.item() * batch_size / total_examples
                )

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.policy_model.parameters(),
            max_norm=self.config.max_grad_norm,
        )

        if not torch.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("Non-finite gradient norm detected.")

        self.optimizer.step()
        self.scheduler.step()

        self.global_step += 1

        metric_sums["grad_norm"] = grad_norm.detach().float().item()
        metric_sums["learning_rate"] = float(
            self.optimizer.param_groups[0]["lr"]
        )

        return metric_sums

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """Evaluate DPO objective and reward metrics on validation data."""

        previous_mode = self.policy_model.training

        self.policy_model.eval()
        self.reference_model.eval()

        metric_sums = {
            "loss": 0.0,
            "chosen_reward": 0.0,
            "rejected_reward": 0.0,
            "reward_margin": 0.0,
            "reward_accuracy": 0.0,
        }

        total_examples = 0

        try:
            for raw_batch in self.val_loader:
                batch = self._prepare_batch(raw_batch)

                _, metrics = self._compute_batch(batch)

                batch_size = batch["chosen_input_ids"].shape[0]
                total_examples += batch_size

                for key, value in metrics.items():
                    metric_sums[key] += value.item() * batch_size

        finally:
            self.policy_model.train(previous_mode)
            self.reference_model.eval()

        if total_examples == 0:
            raise RuntimeError("Validation DataLoader is empty.")

        return {
            key: value / total_examples
            for key, value in metric_sums.items()
        }

    def _save(self, filename: str) -> None:
        """Save complete policy training state."""

        save_checkpoint(
            path=str(self.output_dir / filename),
            model=self.policy_model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            global_step=self.global_step,
            best_val_loss=self.best_val_loss,
            config=asdict(self.config),
        )

    def resume_from_checkpoint(self, path: str | Path) -> None:
        """Restore policy, optimizer, scheduler and training progress."""

        metadata = load_checkpoint(
            path=str(path),
            model=self.policy_model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            device=str(self.device),
            restore_rng=True,
        )

        self.global_step = int(metadata["global_step"])
        self.best_val_loss = float(metadata["best_val_loss"])

        if self.global_step > self.config.max_steps:
            raise ValueError(
                "Checkpoint step exceeds configured max_steps."
            )

        logger.success(
            "DPO training resumed | Step={} | Best Val Loss={}",
            self.global_step,
            self.best_val_loss,
        )

    def train(self) -> list[dict[str, float]]:
        """Run the complete DPO training loop."""

        self.policy_model.train()
        self.reference_model.eval()

        history = []
        train_iterator = iter(self.train_loader)

        logger.info(
            "Starting DPO training | Steps={} | Accumulation={} | "
            "Effective batch size={}",
            self.config.max_steps,
            self.config.gradient_accumulation_steps,
            self.config.effective_batch_size,
        )

        while self.global_step < self.config.max_steps:

            micro_batches = []

            for _ in range(self.config.gradient_accumulation_steps):
                batch, train_iterator = self._next_batch(
                    train_iterator,
                    self.train_loader,
                )
                micro_batches.append(batch)

            metrics = self._train_optimizer_step(micro_batches)
            history.append(metrics)

            step = self.global_step

            if step % self.config.logging_steps == 0:
                logger.info(
                    "DPO Step [{}/{}] | Loss={:.5f} | "
                    "Chosen Reward={:.4f} | Rejected Reward={:.4f} | "
                    "Margin={:.4f} | Accuracy={:.4f} | LR={:.3e}",
                    step,
                    self.config.max_steps,
                    metrics["loss"],
                    metrics["chosen_reward"],
                    metrics["rejected_reward"],
                    metrics["reward_margin"],
                    metrics["reward_accuracy"],
                    metrics["learning_rate"],
                )

            if step % self.config.save_steps == 0:
                self._save("latest.pt")

            if step % self.config.save_steps == 0:
                val_metrics = self.evaluate()

                logger.info(
                    "DPO Validation | Step={} | Loss={:.5f} | "
                    "Margin={:.4f} | Accuracy={:.4f}",
                    step,
                    val_metrics["loss"],
                    val_metrics["reward_margin"],
                    val_metrics["reward_accuracy"],
                )

                if val_metrics["loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["loss"]
                    self._save("best.pt")

                    logger.success(
                        "New best DPO checkpoint | Step={} | Loss={:.5f}",
                        step,
                        self.best_val_loss,
                    )

                self.policy_model.train()
                self.reference_model.eval()

        # Always perform final validation.
        val_metrics = self.evaluate()

        if val_metrics["loss"] < self.best_val_loss:
            self.best_val_loss = val_metrics["loss"]
            self._save("best.pt")

        self._save("final.pt")
        self._save("latest.pt")

        logger.success(
            "DPO training completed | Steps={} | "
            "Final Train Loss={:.5f} | Best Val Loss={:.5f}",
            self.global_step,
            history[-1]["loss"] if history else float("nan"),
            self.best_val_loss,
        )

        return history


def initialize_policy_and_reference(
    model_config: ModelConfig,
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cuda",
) -> tuple[Llamma, Llamma]:
    """Initialize policy and frozen reference models from an SFT checkpoint.

    Both models receive identical SFT weights but maintain independent
    parameter storage.

    The policy model remains trainable and is placed in training mode.
    The reference model is frozen and placed in evaluation mode.

    Args:
        model_config: Configuration of the LLaMA architecture.
        checkpoint_path: Path to the SFT checkpoint.
        device: Target device for both models.

    Returns:
        A tuple containing (policy_model, reference_model).

    Raises:
        TypeError: If configuration or arguments have invalid types.
        ValueError: If the checkpoint structure is invalid.
        FileNotFoundError: If the checkpoint does not exist.
        RuntimeError: If CUDA is unavailable or model weights mismatch.
    """
    # --------------------------------------------------
    # 1. Validate inputs
    # --------------------------------------------------

    if not isinstance(model_config, ModelConfig):
        raise TypeError(
            "model_config must be a ModelConfig instance."
        )

    if not isinstance(checkpoint_path, (str, Path)):
        raise TypeError(
            "checkpoint_path must be a string or Path."
        )

    if not isinstance(device, (str, torch.device)):
        raise TypeError(
            "device must be a string or torch.device."
        )

    checkpoint_path = Path(checkpoint_path)
    device = torch.device(device)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"SFT checkpoint not found: {checkpoint_path}"
        )

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested but CUDA is unavailable."
        )

    if device.type == "cuda" and device.index is not None:
        if device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {device.index} is unavailable."
            )

    logger.info(
        "Initializing DPO models | Checkpoint={} | Device={}",
        checkpoint_path,
        device,
    )

    # --------------------------------------------------
    # 2. Load SFT checkpoint
    # --------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Checkpoint must contain a dictionary."
        )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint is missing 'model_state_dict'."
        )

    model_state_dict = checkpoint["model_state_dict"]

    if not isinstance(model_state_dict, dict):
        raise ValueError(
            "'model_state_dict' must be a dictionary."
        )

    if not model_state_dict:
        raise ValueError(
            "'model_state_dict' cannot be empty."
        )

    # --------------------------------------------------
    # 3. Initialize independent models
    # --------------------------------------------------

    policy_model = Llamma(config=model_config)
    reference_model = Llamma(config=model_config)

    # --------------------------------------------------
    # 4. Load identical SFT weights
    # --------------------------------------------------

    policy_model.load_state_dict(
        model_state_dict,
        strict=True,
    )

    reference_model.load_state_dict(
        model_state_dict,
        strict=True,
    )

    # --------------------------------------------------
    # 5. Move models to target device
    # --------------------------------------------------

    policy_model = policy_model.to(device)
    reference_model = reference_model.to(device)

    # --------------------------------------------------
    # 6. Configure policy model
    # --------------------------------------------------

    policy_model.requires_grad_(True)
    policy_model.train()

    # --------------------------------------------------
    # 7. Configure reference model
    # --------------------------------------------------

    reference_model.requires_grad_(False)
    reference_model.eval()

    # --------------------------------------------------
    # 8. Verify model parameter independence
    # --------------------------------------------------

    policy_parameters = dict(
        policy_model.named_parameters()
    )

    reference_parameters = dict(
        reference_model.named_parameters()
    )

    if policy_parameters.keys() != reference_parameters.keys():
        raise RuntimeError(
            "Policy and reference model parameter structures differ."
        )

    with torch.no_grad():

        for name in policy_parameters:

            policy_param = policy_parameters[name]
            reference_param = reference_parameters[name]

            if policy_param.data_ptr() == reference_param.data_ptr():
                raise RuntimeError(
                    f"Shared parameter storage detected: {name}"
                )

            if not torch.equal(
                policy_param,
                reference_param,
            ):
                raise RuntimeError(
                    f"Initial parameter mismatch: {name}"
                )

            if not policy_param.requires_grad:
                raise RuntimeError(
                    f"Policy parameter unexpectedly frozen: {name}"
                )

            if reference_param.requires_grad:
                raise RuntimeError(
                    f"Reference parameter unexpectedly trainable: {name}"
                )

    # --------------------------------------------------
    # 9. Log initialization summary
    # --------------------------------------------------

    total_parameters = sum(
        parameter.numel()
        for parameter in policy_model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in policy_model.parameters()
        if parameter.requires_grad
    )

    reference_parameters_count = sum(
        parameter.numel()
        for parameter in reference_model.parameters()
    )

    logger.success(
        "DPO model initialization completed | "
        "Policy Parameters={} | "
        "Policy Trainable={} | "
        "Reference Frozen={}",
        total_parameters,
        trainable_parameters,
        reference_parameters_count,
    )

    return policy_model, reference_model



def dpo_train_step(
    policy_model: nn.Module,
    reference_model: nn.Module,
    batch: dict,
    optimizer: torch.optim.Optimizer,
    beta: float = 0.1,
    max_grad_norm: float = 1.0,
    scheduler=None,
    use_bf16: bool = False,
) -> dict:
    """Execute one complete DPO optimization step.

    Performs policy and reference forward passes for chosen and
    rejected sequences, calculates DPO loss, backpropagates,
    clips gradients and updates the policy optimizer.

    Args:
        policy_model: Trainable policy model.
        reference_model: Frozen reference model.
        batch: Batch returned by DPOCollator.
        optimizer: Optimizer containing policy parameters only.
        beta: DPO temperature parameter.
        max_grad_norm: Maximum gradient norm.
        scheduler: Optional learning-rate scheduler.
        use_bf16: Whether to use BF16 autocast.

    Returns:
        Dictionary containing training loss and reward metrics.
    """
    if not isinstance(policy_model, nn.Module):
        raise TypeError("policy_model must be an nn.Module.")

    if not isinstance(reference_model, nn.Module):
        raise TypeError("reference_model must be an nn.Module.")

    if not isinstance(batch, dict):
        raise TypeError("batch must be a dictionary.")

    if beta <= 0:
        raise ValueError("beta must be positive.")

    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive.")

    policy_parameter_ids = {
        id(parameter)
        for parameter in policy_model.parameters()
    }

    optimizer_parameter_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    if not optimizer_parameter_ids.issubset(policy_parameter_ids):
        raise ValueError(
            "Optimizer must contain policy parameters only."
        )

    required_keys = {
        "chosen_input_ids",
        "chosen_attention_mask",
        "chosen_response_mask",
        "rejected_input_ids",
        "rejected_attention_mask",
        "rejected_response_mask",
    }

    missing = required_keys - set(batch)

    if missing:
        raise ValueError(
            f"Missing DPO batch fields: {sorted(missing)}"
        )

    # 1. Validate independent model instances.
    if policy_model is reference_model:
        raise ValueError(
            "Policy and reference models must be independent."
        )

    # 2. Validate independent parameter storage.
    policy_parameter_ids = {
        id(parameter)
        for parameter in policy_model.parameters()
    }

    reference_parameter_ids = {
        id(parameter)
        for parameter in reference_model.parameters()
    }

    if policy_parameter_ids.intersection(reference_parameter_ids):
        raise ValueError(
            "Policy and reference models must have independent parameters."
        )

    # 3. Validate reference evaluation mode.
    if reference_model.training:
        raise ValueError(
            "Reference model must be in evaluation mode."
        )

    # 4. Validate frozen reference.
    if any(p.requires_grad for p in reference_model.parameters()):
        raise ValueError(
            "Reference model must be frozen."
        )

    if any(
        id(parameter) in {
            id(p)
            for p in reference_model.parameters()
        }
        for parameter in policy_model.parameters()
    ):
        raise ValueError(
            "Policy and reference must have independent parameters."
        )

    device = next(policy_model.parameters()).device

    for key in required_keys:
        if not isinstance(batch[key], torch.Tensor):
            raise TypeError(f"Batch field {key} must be a tensor.")

        batch[key] = batch[key].to(device)

    # Ensure models are in their intended modes.
    policy_model.train()
    reference_model.eval()

    # Clear gradients from the previous optimization step.
    optimizer.zero_grad(set_to_none=True)

    autocast_context = (
        torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
        )
        if use_bf16
        else nullcontext()
    )

    # --------------------------------------------------
    # 1. Policy forward passes
    # --------------------------------------------------

    with autocast_context:

        policy_chosen_logits = policy_model(
            batch["chosen_input_ids"]
        )

        policy_rejected_logits = policy_model(
            batch["rejected_input_ids"]
        )

        policy_chosen_logps, _ = compute_sequence_log_probs(
            logits=policy_chosen_logits,
            input_ids=batch["chosen_input_ids"],
            response_mask=batch["chosen_response_mask"],
            attention_mask=batch["chosen_attention_mask"],
        )

        policy_rejected_logps, _ = compute_sequence_log_probs(
            logits=policy_rejected_logits,
            input_ids=batch["rejected_input_ids"],
            response_mask=batch["rejected_response_mask"],
            attention_mask=batch["rejected_attention_mask"],
        )

    # --------------------------------------------------
    # 2. Reference forward passes
    # --------------------------------------------------

    with torch.no_grad():

        with autocast_context:

            reference_chosen_logits = reference_model(
                batch["chosen_input_ids"]
            )

            reference_rejected_logits = reference_model(
                batch["rejected_input_ids"]
            )

            reference_chosen_logps, _ = compute_sequence_log_probs(
                logits=reference_chosen_logits,
                input_ids=batch["chosen_input_ids"],
                response_mask=batch["chosen_response_mask"],
                attention_mask=batch["chosen_attention_mask"],
            )

            reference_rejected_logps, _ = compute_sequence_log_probs(
                logits=reference_rejected_logits,
                input_ids=batch["rejected_input_ids"],
                response_mask=batch["rejected_response_mask"],
                attention_mask=batch["rejected_attention_mask"],
            )

    # --------------------------------------------------
    # 3. DPO objective
    # --------------------------------------------------

    losses, chosen_rewards, rejected_rewards = compute_dpo_loss(
        policy_chosen_logps=policy_chosen_logps,
        policy_rejected_logps=policy_rejected_logps,
        reference_chosen_logps=reference_chosen_logps,
        reference_rejected_logps=reference_rejected_logps,
        beta=beta,
    )

    loss = losses.mean()

    # --------------------------------------------------
    # 4. Backpropagation
    # --------------------------------------------------

    loss.backward()

    # --------------------------------------------------
    # 5. Gradient clipping
    # --------------------------------------------------

    grad_norm = torch.nn.utils.clip_grad_norm_(
        policy_model.parameters(),
        max_norm=max_grad_norm,
    )

    # --------------------------------------------------
    # 6. Policy optimizer update
    # --------------------------------------------------

    optimizer.step()

    if scheduler is not None:
        scheduler.step()

    # --------------------------------------------------
    # 7. Training metrics
    # --------------------------------------------------

    with torch.no_grad():

        reward_margin = (
            chosen_rewards - rejected_rewards
        )

        reward_accuracy = (
            chosen_rewards > rejected_rewards
        ).float().mean()

    current_lr = optimizer.param_groups[0]["lr"]

    metrics = {
        "loss": loss.detach().float().item(),
        "chosen_reward": chosen_rewards.mean().float().item(),
        "rejected_reward": rejected_rewards.mean().float().item(),
        "reward_margin": reward_margin.mean().float().item(),
        "reward_accuracy": reward_accuracy.float().item(),
        "grad_norm": float(grad_norm.detach().float().item()),
        "learning_rate": float(current_lr),
    }

    return metrics
