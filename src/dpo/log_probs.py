
"""Utilities for computing response-token and sequence log probabilities."""

import torch
import torch.nn.functional as F


def compute_sequence_log_probs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute completion-only token and sequence log probabilities.

    Args:
        logits: Model logits with shape [batch_size, seq_len, vocab_size].
        input_ids: Input token IDs with shape [batch_size, seq_len].
        response_mask: Binary mask aligned with input_ids. Response tokens,
            including EOS, are 1; prompt and padding tokens are 0.
        attention_mask: Optional binary mask aligned with input_ids.
            Real tokens are 1 and padding tokens are 0. If omitted,
            all input positions are treated as valid.

    Returns:
        A tuple containing:
            - sequence_log_probs: Completion log-probability sums
              with shape [batch_size].
            - token_log_probs: Completion token log probabilities
              with shape [batch_size, seq_len - 1]. Positions outside
              the completion mask are set to zero.

    Raises:
        ValueError: If tensor shapes, dtypes, masks, or sequence contents
            are invalid.
    """
    if logits.ndim != 3:
        raise ValueError("logits must have shape [B, S, V].")

    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [B, S].")

    if response_mask.ndim != 2:
        raise ValueError("response_mask must have shape [B, S].")

    batch_size, seq_len, vocab_size = logits.shape

    if seq_len < 2:
        raise ValueError("Sequence length must be at least 2.")

    if input_ids.shape != (batch_size, seq_len):
        raise ValueError("input_ids shape must match logits batch and sequence dimensions.")

    if response_mask.shape != input_ids.shape:
        raise ValueError("response_mask shape must match input_ids.")

    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must have an integer dtype.")

    if not torch.is_floating_point(logits):
        raise ValueError("logits must have a floating-point dtype.")

    if not torch.isfinite(logits).all():
        raise ValueError("logits must contain only finite values.")

    if input_ids.numel() > 0:
        if input_ids.min() < 0 or input_ids.max() >= vocab_size:
            raise ValueError("input_ids contain token IDs outside the vocabulary.")

    if response_mask.dtype != torch.bool:
        if response_mask.dtype not in (torch.uint8, torch.int8, torch.int16,
                                       torch.int32, torch.int64):
            raise ValueError("response_mask must be boolean or integer.")
        if not torch.all((response_mask == 0) | (response_mask == 1)):
            raise ValueError("response_mask must contain only 0 and 1.")

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask shape must match input_ids.")

        if attention_mask.dtype != torch.bool:
            if attention_mask.dtype not in (
                torch.uint8, torch.int8, torch.int16,
                torch.int32, torch.int64
            ):
                raise ValueError("attention_mask must be boolean or integer.")
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError("attention_mask must contain only 0 and 1.")

    if logits.device != input_ids.device:
        raise ValueError("logits and input_ids must be on the same device.")

    if response_mask.device != input_ids.device:
        raise ValueError("response_mask and input_ids must be on the same device.")

    if attention_mask.device != input_ids.device:
        raise ValueError("attention_mask and input_ids must be on the same device.")

    response_mask = response_mask.bool()
    attention_mask = attention_mask.bool()

    if torch.any(response_mask & ~attention_mask):
        raise ValueError("Response tokens cannot be marked as padding.")

    # Causal next-token prediction alignment.
    shifted_logits = logits[:, :-1, :]
    shifted_labels = input_ids[:, 1:]

    # Masks must align with the tokens being predicted.
    shifted_response_mask = response_mask[:, 1:]
    shifted_attention_mask = attention_mask[:, 1:]

    completion_mask = shifted_response_mask & shifted_attention_mask

    # Every sequence must contain at least one completion target.
    if not torch.all(completion_mask.any(dim=1)):
        raise ValueError("Every sequence must contain at least one valid response token.")

    # Compute log probabilities in FP32 for numerical stability.
    log_probs = F.log_softmax(shifted_logits.float(), dim=-1)

    # Select the log probability assigned to each actual next token.
    token_log_probs = log_probs.gather(
        dim=-1,
        index=shifted_labels.long().unsqueeze(-1),
    ).squeeze(-1)

    # Exclude prompt and padding positions from the sequence score.
    token_log_probs = token_log_probs.masked_fill(
        ~completion_mask,
        0.0,
    )

    # DPO uses the sum of completion-token log probabilities.
    sequence_log_probs = token_log_probs.sum(dim=-1)

    return sequence_log_probs, token_log_probs
