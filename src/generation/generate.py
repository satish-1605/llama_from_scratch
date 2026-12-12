
"""
Autoregressive text generation without KV cache.

At every generation step, the complete prompt and generated
sequence are passed through the model again.

KV caching will be implemented separately in Task 19.
"""

from typing import Optional

import torch
import torch.nn as nn

from loguru import logger

from src.generation.decoding import sample_next_token


def generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate tokens autoregressively.

    Args:
        model:
            Trained language model returning logits [B, T, V].

        input_ids:
            Prompt token IDs of shape [B, T].

        max_new_tokens:
            Maximum number of tokens to generate.

        eos_token_id:
            Optional end-of-sequence token ID.

        pad_token_id:
            Token used for already-finished sequences in a batch.
            Defaults to eos_token_id when available.

        do_sample:
            False: greedy decoding.
            True: sampling-based decoding.

        temperature:
            Sampling temperature.

        top_k:
            Optional Top-K filtering.

        top_p:
            Optional Top-P filtering.

        seed:
            Optional random seed for reproducible sampling.

    Returns:
        Tensor of shape [B, prompt_length + generated_length].
    """

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("input_ids must be a torch.Tensor.")

    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [B, T].")

    if input_ids.dtype != torch.long:
        raise TypeError("input_ids must have dtype torch.long.")

    batch_size, prompt_length = input_ids.shape

    if batch_size == 0 or prompt_length == 0:
        raise ValueError("Prompt batch and sequence length must be positive.")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")

    if not hasattr(model, "max_seq_len"):
        raise AttributeError(
            "Model must expose a max_seq_len attribute."
        )

    max_seq_len = model.max_seq_len

    if prompt_length + max_new_tokens > max_seq_len:
        raise ValueError(
            f"Prompt length ({prompt_length}) + "
            f"max_new_tokens ({max_new_tokens}) exceeds "
            f"model context length ({max_seq_len})."
        )

    if eos_token_id is not None and eos_token_id < 0:
        raise ValueError("eos_token_id cannot be negative.")

    if pad_token_id is None:
        pad_token_id = (
            eos_token_id if eos_token_id is not None else 0
        )

    if pad_token_id < 0:
        raise ValueError("pad_token_id cannot be negative.")

    device = next(model.parameters()).device

    if input_ids.device != device:
        raise ValueError(
            f"Input is on {input_ids.device}, "
            f"but model is on {device}."
        )

    generated_ids = input_ids.clone()

    finished_sequences = torch.zeros(
        batch_size,
        dtype=torch.bool,
        device=device,
    )

    generator = None

    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    was_training = model.training

    model.eval()

    try:
        with torch.inference_mode():

            for step in range(max_new_tokens):

                # Full-sequence recomputation:
                # [B, current_seq_len] -> [B, current_seq_len, V]
                logits = model(generated_ids)

                if logits.ndim != 3:
                    raise ValueError(
                        "Model must return logits with shape [B, T, V]."
                    )

                if logits.shape[0] != batch_size:
                    raise ValueError("Unexpected model output batch size.")

                if logits.shape[1] != generated_ids.shape[1]:
                    raise ValueError(
                        "Model output sequence length does not match input."
                    )

                # Next-token prediction uses only the last position.
                next_token_logits = logits[:, -1, :]

                # Keep completed sequences inactive.
                if eos_token_id is not None:
                    next_token_logits = next_token_logits.clone()

                    next_token_logits[finished_sequences] = float("-inf")
                    next_token_logits[finished_sequences, pad_token_id] = 0.0

                next_tokens = sample_next_token(
                    logits=next_token_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=do_sample,
                    generator=generator,
                )

                # Do not add newly sampled tokens to sequences
                # that had already completed in earlier iterations.
                if eos_token_id is not None:
                    next_tokens = torch.where(
                        finished_sequences.unsqueeze(-1),
                        torch.full_like(next_tokens, pad_token_id),
                        next_tokens,
                    )

                generated_ids = torch.cat(
                    [generated_ids, next_tokens],
                    dim=-1,
                )

                if eos_token_id is not None:

                    newly_finished = (
                        next_tokens.squeeze(-1) == eos_token_id
                    )

                    finished_sequences |= newly_finished

                    if finished_sequences.all():
                        logger.info(
                            "All sequences finished at generation step {}.",
                            step + 1,
                        )
                        break

    finally:
        # Do not leave the caller's model in eval mode
        # if it was originally training.
        model.train(was_training)

    return generated_ids
