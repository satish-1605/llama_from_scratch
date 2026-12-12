
"""
Logit processing and token selection strategies.

Supported strategies:
    1. Greedy decoding
    2. Temperature sampling
    3. Top-K sampling
    4. Top-P (nucleus) sampling
    5. Combined Top-K + Top-P sampling
"""

from typing import Optional

import torch


def apply_temperature(
    logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """
    Scale logits using temperature.

    Lower temperature makes the distribution sharper.
    Higher temperature makes the distribution flatter.
    """

    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")

    return logits / temperature


def apply_top_k(
    logits: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """
    Retain only the top-k logits.

    All remaining logits are replaced with negative infinity.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    vocab_size = logits.size(-1)
    top_k = min(top_k, vocab_size)

    threshold = torch.topk(
        logits,
        k=top_k,
        dim=-1,
    ).values[..., -1, None]

    return logits.masked_fill(
        logits < threshold,
        float("-inf"),
    )


def apply_top_p(
    logits: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    """
    Apply nucleus sampling.

    Retain the smallest set of tokens whose cumulative probability
    reaches or exceeds top_p.

    The token that crosses the threshold is retained.
    """

    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in the interval (0, 1].")

    if top_p == 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(
        logits,
        descending=True,
        dim=-1,
    )

    sorted_probs = torch.softmax(
        sorted_logits,
        dim=-1,
    )

    cumulative_probs = torch.cumsum(
        sorted_probs,
        dim=-1,
    )

    # Remove tokens only after the cumulative probability
    # has crossed the requested threshold.
    sorted_indices_to_remove = cumulative_probs > top_p

    # Shift the removal mask right so that the first token
    # crossing the threshold is retained.
    sorted_indices_to_remove[..., 1:] = (
        sorted_indices_to_remove[..., :-1].clone()
    )

    sorted_indices_to_remove[..., 0] = False

    indices_to_remove = torch.zeros_like(
        sorted_indices_to_remove
    ).scatter(
        dim=-1,
        index=sorted_indices,
        src=sorted_indices_to_remove,
    )

    return logits.masked_fill(
        indices_to_remove,
        float("-inf"),
    )


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    do_sample: bool = True,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Select the next token from model logits.

    Args:
        logits:
            Tensor of shape [B, vocab_size].

        temperature:
            Sampling temperature.

        top_k:
            Optional Top-K filtering value.

        top_p:
            Optional nucleus sampling threshold.

        do_sample:
            False selects greedy decoding.

        generator:
            Optional PyTorch random generator for reproducibility.

    Returns:
        Next token IDs of shape [B, 1].
    """

    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor.")

    if logits.ndim != 2:
        raise ValueError(
            f"Expected logits [B, V], got {tuple(logits.shape)}."
        )

    if logits.size(0) == 0 or logits.size(1) == 0:
        raise ValueError("Logits dimensions must be non-empty.")

    if not torch.isfinite(logits).any(dim=-1).all():
        raise ValueError(
            "Every batch row must contain at least one finite logit."
        )

    if not do_sample:
        return torch.argmax(
            logits,
            dim=-1,
            keepdim=True,
        )

    processed_logits = apply_temperature(
        logits=logits,
        temperature=temperature,
    )

    if top_k is not None:
        processed_logits = apply_top_k(
            logits=processed_logits,
            top_k=top_k,
        )

    if top_p is not None:
        processed_logits = apply_top_p(
            logits=processed_logits,
            top_p=top_p,
        )

    probabilities = torch.softmax(
        processed_logits,
        dim=-1,
    )

    if not torch.isfinite(probabilities).all():
        raise ValueError(
            "Invalid probability distribution after logit processing."
        )

    if torch.any(probabilities.sum(dim=-1) <= 0):
        raise ValueError("Probability distribution has zero mass.")

    next_token = torch.multinomial(
        probabilities,
        num_samples=1,
        generator=generator,
    )

    return next_token
