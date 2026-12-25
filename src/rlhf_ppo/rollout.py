
"""Rollout collection utilities for PPO-based RLHF."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from loguru import logger

from src.models.llama import Llamma
from src.rlhf_ppo.value_model import ValueModel
from src.models.reward_model import RewardModel


@dataclass
class RolloutBatch:
    """Store all tensors required for one PPO optimization batch."""

    input_ids: torch.Tensor
    response_ids: torch.Tensor
    response_mask: torch.Tensor
    dones: torch.Tensor
    old_log_probs: torch.Tensor
    ref_log_probs: torch.Tensor
    old_values: torch.Tensor
    rm_scores: torch.Tensor

    def to(self, device: torch.device) -> "RolloutBatch":
        """Move all rollout tensors to the requested device."""
        return RolloutBatch(
            **{
                name: value.to(device)
                for name, value in self.__dict__.items()
            }
        )


def _get_response_log_probs(
    model: Llamma,
    input_ids: torch.Tensor,
    prompt_length: int,
    response_ids: torch.Tensor,
) -> torch.Tensor:
    """Calculate selected response-token log probabilities."""
    logits = model(input_ids=input_ids, use_cache=False)

    response_length = response_ids.shape[1]

    response_logits = logits[
        :,
        prompt_length - 1 : prompt_length + response_length - 1,
        :,
    ]

    if response_logits.shape[:2] != response_ids.shape:
        raise ValueError("Response logits and response IDs are misaligned.")

    log_probs = F.log_softmax(
        response_logits.float(),
        dim=-1,
    )

    return log_probs.gather(
        dim=-1,
        index=response_ids.unsqueeze(-1),
    ).squeeze(-1)


def _generate_response(
    policy_model: Llamma,
    prompt_ids: torch.Tensor,
    eos_token_id: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
) -> torch.Tensor:
    """Generate one response using autoregressive sampling."""
    generated = []

    current_ids = prompt_ids

    for _ in range(max_new_tokens):
        logits = policy_model(
            input_ids=current_ids,
            use_cache=False,
        )

        next_token_logits = logits[:, -1, :].float() / temperature

        if top_k is not None:
            threshold = torch.topk(
                next_token_logits,
                k=min(top_k, next_token_logits.shape[-1]),
                dim=-1,
            ).values[:, -1:]

            next_token_logits = next_token_logits.masked_fill(
                next_token_logits < threshold,
                float("-inf"),
            )

        probabilities = torch.softmax(next_token_logits, dim=-1)

        next_token = torch.multinomial(
            probabilities,
            num_samples=1,
        )

        generated.append(next_token)

        current_ids = torch.cat(
            [current_ids, next_token],
            dim=1,
        )

        if next_token.item() == eos_token_id:
            break

    if not generated:
        raise RuntimeError("Response generation produced no tokens.")

    return torch.cat(generated, dim=1)


@torch.inference_mode()
def collect_rollouts(
    policy_model: Llamma,
    reference_model: Llamma,
    reward_model: RewardModel,
    value_model: ValueModel,
    prompts: torch.Tensor,
    eos_token_id: int,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> RolloutBatch:
    """Generate responses and collect PPO rollout information.

    Prompts must be right-padded-free: every row must contain only valid
    prompt tokens. All prompts must have equal length in this initial
    implementation.

    Args:
        policy_model: Current trainable rollout policy.
        reference_model: Frozen SFT reference model.
        reward_model: Frozen Task 29 reward model.
        value_model: Trainable PPO value model.
        prompts: Prompt token IDs, shape [B, P].
        eos_token_id: Tokenizer EOS token ID.
        max_new_tokens: Maximum response length.
        temperature: Sampling temperature.
        top_k: Optional top-k sampling parameter.

    Returns:
        RolloutBatch containing response tokens, masks, old/reference
        log probabilities, old values, and reward-model scores.
    """
    if not isinstance(prompts, torch.Tensor):
        raise TypeError("prompts must be a torch.Tensor.")

    if prompts.ndim != 2:
        raise ValueError("prompts must have shape [B, P].")

    if prompts.dtype != torch.long:
        raise TypeError("prompts must have dtype torch.long.")

    if prompts.shape[0] == 0 or prompts.shape[1] == 0:
        raise ValueError("Prompt batch and prompt length must be positive.")

    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool):
        raise TypeError("max_new_tokens must be an integer.")

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")

    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        raise TypeError("temperature must be numeric.")

    if temperature <= 0:
        raise ValueError("temperature must be positive.")

    if top_k is not None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer or None.")

    models = (
        policy_model,
        reference_model,
        reward_model,
        value_model,
    )

    for model in models:
        if next(model.parameters()).device != prompts.device:
            raise ValueError("All models and prompts must be on the same device.")

    prompt_length = prompts.shape[1]

    # Preserve model modes and restore them after rollout collection.
    model_modes = [(model, model.training) for model in models]

    try:
        for model in models:
            model.eval()

        response_list = []

        for prompt in prompts:
            response = _generate_response(
                policy_model=policy_model,
                prompt_ids=prompt.unsqueeze(0),
                eos_token_id=eos_token_id,
                max_new_tokens=max_new_tokens,
                temperature=float(temperature),
                top_k=top_k,
            )

            response_list.append(response.squeeze(0))

        # Right-pad generated responses.
        batch_size = prompts.shape[0]
        max_response_length = max(
            response.numel() for response in response_list
        )

        response_ids = torch.zeros(
            batch_size,
            max_response_length,
            dtype=torch.long,
            device=prompts.device,
        )

        response_mask = torch.zeros_like(response_ids)

        for index, response in enumerate(response_list):
            length = response.numel()
            response_ids[index, :length] = response
            response_mask[index, :length] = 1

        # Each sequence ends at EOS or at the configured generation limit.
        dones = torch.zeros_like(response_mask)

        last_indices = response_mask.sum(dim=1) - 1
        batch_indices = torch.arange(batch_size, device=prompts.device)

        dones[batch_indices, last_indices] = 1

        full_input_ids = torch.cat(
            [prompts, response_ids],
            dim=1,
        )

        # Prevent padded response positions from entering model scoring.
        old_log_probs = []
        ref_log_probs = []
        old_values = []
        rm_scores = []

        for index in range(batch_size):
            response_length = int(response_mask[index].sum().item())

            sequence = torch.cat(
                [
                    prompts[index],
                    response_ids[index, :response_length],
                ],
                dim=0,
            ).unsqueeze(0)

            valid_response = response_ids[
                index, :response_length
            ].unsqueeze(0)

            policy_log_probs = _get_response_log_probs(
                policy_model,
                sequence,
                prompt_length,
                valid_response,
            )

            reference_log_probs = _get_response_log_probs(
                reference_model,
                sequence,
                prompt_length,
                valid_response,
            )

            # Value at position t predicts the state before response action t.
            all_values = value_model(sequence)

            response_values = all_values[
                :,
                prompt_length - 1 : prompt_length + response_length - 1,
            ]

            attention_mask = torch.ones_like(sequence)

            reward_score = reward_model(
                input_ids=sequence,
                attention_mask=attention_mask,
            )

            old_log_probs.append(policy_log_probs.squeeze(0))
            ref_log_probs.append(reference_log_probs.squeeze(0))
            old_values.append(response_values.squeeze(0))
            rm_scores.append(reward_score.squeeze(0))

        # Restore right-padded tensors.
        def pad_sequences(sequences: list[torch.Tensor]) -> torch.Tensor:
            """Right-pad one-dimensional tensors to a common length."""
            return torch.nn.utils.rnn.pad_sequence(
                sequences,
                batch_first=True,
                padding_value=0.0,
            )

        batch = RolloutBatch(
            input_ids=full_input_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            dones=dones,
            old_log_probs=pad_sequences(old_log_probs),
            ref_log_probs=pad_sequences(ref_log_probs),
            old_values=pad_sequences(old_values),
            rm_scores=torch.stack(rm_scores),
        )

        logger.info(
            "PPO rollout collected | Batch={} | Prompt length={} | "
            "Max response length={}",
            batch_size,
            prompt_length,
            max_response_length,
        )

        return batch

    finally:
        for model, was_training in model_modes:
            model.train(was_training)
