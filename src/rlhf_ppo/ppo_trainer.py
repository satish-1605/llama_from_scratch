
"""PPO trainer for LLaMA-based RLHF."""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from src.models.llama import Llamma
from src.rlhf_ppo.value_model import ValueModel
from src.rlhf_ppo.rollout import RolloutBatch, collect_rollouts
from src.rlhf_ppo.reward_shaping import build_ppo_rewards
from src.rlhf_ppo.gae import compute_gae
from src.rlhf_ppo.losses import compute_ppo_losses


class PPOTrainer:
    """Train a policy and value model using PPO-based RLHF."""

    def __init__(
        self,
        policy_model: Llamma,
        reference_model: Llamma,
        reward_model: nn.Module,
        value_model: ValueModel,
        policy_optimizer: torch.optim.Optimizer,
        value_optimizer: torch.optim.Optimizer,
        device: torch.device,
        beta: float = 0.1,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coefficient: float = 0.5,
        entropy_coefficient: float = 0.01,
        max_grad_norm: float = 1.0,
        ppo_epochs: int = 4,
        minibatch_size: int = 4,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> None:
        """Initialize PPO training components and hyperparameters."""
        super().__init__()

        if not isinstance(policy_model, Llamma):
            raise TypeError("policy_model must be a Llamma instance.")

        if not isinstance(reference_model, Llamma):
            raise TypeError("reference_model must be a Llamma instance.")

        if not isinstance(value_model, ValueModel):
            raise TypeError("value_model must be a ValueModel instance.")

        if policy_model is reference_model:
            raise ValueError("Policy and reference models must be independent.")

        if policy_model is value_model.backbone:
            raise ValueError("Policy and value backbones must be independent.")

        if not isinstance(device, torch.device):
            raise TypeError("device must be a torch.device.")

        if ppo_epochs <= 0 or minibatch_size <= 0:
            raise ValueError("ppo_epochs and minibatch_size must be positive.")

        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")

        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1.")

        if not 0 <= gae_lambda <= 1:
            raise ValueError("gae_lambda must be between 0 and 1.")

        if beta < 0:
            raise ValueError("beta cannot be negative.")

        if not 0 < clip_epsilon < 1:
            raise ValueError("clip_epsilon must be between 0 and 1.")

        if value_coefficient < 0 or entropy_coefficient < 0:
            raise ValueError("Loss coefficients cannot be negative.")

        self.policy_model = policy_model.to(device)
        self.reference_model = reference_model.to(device)
        self.reward_model = reward_model.to(device)
        self.value_model = value_model.to(device)

        self.policy_optimizer = policy_optimizer
        self.value_optimizer = value_optimizer

        self.device = device

        self.beta = beta
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.clip_epsilon = clip_epsilon
        self.value_coefficient = value_coefficient
        self.entropy_coefficient = entropy_coefficient

        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size

        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k

        self.global_step = 0

        # Reference and Reward Models must never receive gradients.
        self._freeze_model(self.reference_model)
        self._freeze_model(self.reward_model)

        self.policy_model.train()
        self.value_model.train()

        logger.info(
            "PPOTrainer initialized | Epochs={} | Minibatch={} | "
            "Beta={} | Clip epsilon={}",
            ppo_epochs,
            minibatch_size,
            beta,
            clip_epsilon,
        )

    @staticmethod
    def _freeze_model(model: nn.Module) -> None:
        """Freeze all parameters of a model."""
        model.eval()

        for parameter in model.parameters():
            parameter.requires_grad_(False)

    def _validate_prompts(self, prompts: torch.Tensor) -> None:
        """Validate prompt batches before rollout collection."""
        if not isinstance(prompts, torch.Tensor):
            raise TypeError("prompts must be a torch.Tensor.")

        if prompts.ndim != 2:
            raise ValueError("prompts must have shape [B, P].")

        if prompts.dtype != torch.long:
            raise TypeError("prompts must have dtype torch.long.")

        if prompts.shape[0] == 0 or prompts.shape[1] == 0:
            raise ValueError("Prompt batch cannot be empty.")

        if prompts.device != self.device:
            raise ValueError("Prompts must be on the trainer device.")

    def _collect_rollouts(
        self,
        prompts: torch.Tensor,
        eos_token_id: int,
    ) -> RolloutBatch:
        """Collect responses and model predictions."""
        rollout = collect_rollouts(
            policy_model=self.policy_model,
            reference_model=self.reference_model,
            reward_model=self.reward_model,
            value_model=self.value_model,
            prompts=prompts,
            eos_token_id=eos_token_id,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
        )

        # Convert inference tensors into ordinary detached tensors.
        # These tensors will be used during subsequent autograd operations.
        return RolloutBatch(
            **{
                name: tensor.detach().clone()
                for name, tensor in rollout.__dict__.items()
            }
        )

    def _prepare_advantages(
        self,
        rollout: RolloutBatch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate shaped rewards, GAE advantages and returns."""
        rewards = build_ppo_rewards(
            rm_scores=rollout.rm_scores,
            old_log_probs=rollout.old_log_probs,
            ref_log_probs=rollout.ref_log_probs,
            response_mask=rollout.response_mask,
            beta=self.beta,
        )

        advantages, returns = compute_gae(
            rewards=rewards,
            values=rollout.old_values,
            dones=rollout.dones,
            response_mask=rollout.response_mask,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        return advantages.detach(), returns.detach()

    @staticmethod
    def _normalize_advantages(
        advantages: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize advantages using valid response tokens only."""
        valid_advantages = advantages[response_mask.bool()]

        if valid_advantages.numel() == 0:
            raise ValueError("Cannot normalize an empty advantage tensor.")

        mean = valid_advantages.mean()
        std = valid_advantages.std(unbiased=False)

        normalized = (advantages - mean) / (std + 1e-8)

        return normalized * response_mask.to(normalized.dtype)

    def _forward_minibatch(
        self,
        input_ids: torch.Tensor,
        response_ids: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculate current policy log-probs, values and entropy."""
        prompt_length = input_ids.shape[1] - response_ids.shape[1]

        if prompt_length <= 0:
            raise ValueError("Invalid prompt length in rollout batch.")

        logits = self.policy_model(
            input_ids=input_ids,
            use_cache=False,
        )

        response_length = response_ids.shape[1]

        response_logits = logits[
            :,
            prompt_length - 1 : prompt_length + response_length - 1,
            :,
        ]

        if response_logits.shape[:2] != response_ids.shape:
            raise ValueError("Policy logits and response IDs are misaligned.")

        log_distribution = F.log_softmax(
            response_logits.float(),
            dim=-1,
        )

        new_log_probs = log_distribution.gather(
            dim=-1,
            index=response_ids.unsqueeze(-1),
        ).squeeze(-1)

        probabilities = log_distribution.exp()

        entropy = -(
            probabilities * log_distribution
        ).sum(dim=-1)

        all_values = self.value_model(input_ids)

        new_values = all_values[
            :,
            prompt_length - 1 : prompt_length + response_length - 1,
        ]

        mask = response_mask.to(new_log_probs.dtype)

        new_log_probs = new_log_probs * mask
        new_values = new_values * mask
        entropy = entropy * mask

        return new_log_probs, new_values, entropy

    def _optimize_minibatch(
        self,
        rollout: RolloutBatch,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        indices: torch.Tensor,
    ) -> dict[str, float]:
        """Perform one PPO optimization update on a minibatch."""
        input_ids = rollout.input_ids[indices]
        response_ids = rollout.response_ids[indices]
        response_mask = rollout.response_mask[indices]

        old_log_probs = rollout.old_log_probs[indices]
        old_values = rollout.old_values[indices]

        minibatch_advantages = advantages[indices]
        minibatch_returns = returns[indices]

        self.policy_optimizer.zero_grad(set_to_none=True)
        self.value_optimizer.zero_grad(set_to_none=True)

        new_log_probs, new_values, entropy = self._forward_minibatch(
            input_ids=input_ids,
            response_ids=response_ids,
            response_mask=response_mask,
        )

        losses = compute_ppo_losses(
            new_log_probs=new_log_probs,
            old_log_probs=old_log_probs,
            advantages=minibatch_advantages,
            predicted_values=new_values,
            returns=minibatch_returns,
            entropy=entropy,
            response_mask=response_mask,
            clip_epsilon=self.clip_epsilon,
            value_coef=self.value_coefficient,
            entropy_coef=self.entropy_coefficient,
        )

        losses["total_loss"].backward()

        policy_parameters = [
            p for p in self.policy_model.parameters()
            if p.requires_grad and p.grad is not None
        ]

        value_parameters = [
            p for p in self.value_model.parameters()
            if p.requires_grad and p.grad is not None
        ]

        if policy_parameters:
            torch.nn.utils.clip_grad_norm_(
                policy_parameters,
                self.max_grad_norm,
            )

        if value_parameters:
            torch.nn.utils.clip_grad_norm_(
                value_parameters,
                self.max_grad_norm,
            )

        self.policy_optimizer.step()
        self.value_optimizer.step()

        self.global_step += 1

        return {
            name: float(value.detach().item())
            for name, value in losses.items()
        }

    def train_step(
        self,
        prompts: torch.Tensor,
        eos_token_id: int,
    ) -> dict[str, float]:
        """Collect one rollout and optimize the policy and value models."""
        self._validate_prompts(prompts)

        rollout = self._collect_rollouts(
            prompts=prompts,
            eos_token_id=eos_token_id,
        )

        advantages, returns = self._prepare_advantages(rollout)

        advantages = self._normalize_advantages(
            advantages,
            rollout.response_mask,
        )

        batch_size = prompts.shape[0]
        metrics: dict[str, list[float]] = {}

        for epoch in range(self.ppo_epochs):
            permutation = torch.randperm(
                batch_size,
                device=self.device,
            )

            for start in range(0, batch_size, self.minibatch_size):
                indices = permutation[
                    start : start + self.minibatch_size
                ]

                minibatch_metrics = self._optimize_minibatch(
                    rollout=rollout,
                    advantages=advantages,
                    returns=returns,
                    indices=indices,
                )

                for name, value in minibatch_metrics.items():
                    metrics.setdefault(name, []).append(value)

            logger.debug(
                "PPO epoch completed | Epoch={}/{}",
                epoch + 1,
                self.ppo_epochs,
            )

        averaged_metrics = {
            name: sum(values) / len(values)
            for name, values in metrics.items()
        }

        averaged_metrics.update({
            "global_step": float(self.global_step),
            "mean_reward": float(rollout.rm_scores.mean().item()),
            "mean_response_length": float(
                rollout.response_mask.sum(dim=1).float().mean().item()
            ),
            "mean_kl": float(
                (
                    (rollout.old_log_probs - rollout.ref_log_probs)
                    * rollout.response_mask
                ).sum(dim=1).mean().item()
            ),
        })

        logger.info(
            "PPO update | Step={} | Policy loss={:.6f} | "
            "Value loss={:.6f} | Reward={:.6f} | KL={:.6f}",
            self.global_step,
            averaged_metrics["policy_loss"],
            averaged_metrics["value_loss"],
            averaged_metrics["mean_reward"],
            averaged_metrics["mean_kl"],
        )

        return averaged_metrics
