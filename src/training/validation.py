
"""
Validation utilities for decoder-only language models.
"""

import math
from contextlib import nullcontext
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn

from loguru import logger

from src.models.loss import CausalLMLoss


def evaluate_model(
    model: nn.Module,
    val_loader: Iterable,
    criterion: CausalLMLoss,
    device: torch.device,
    max_batches: Optional[int] = None,
    autocast_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    """
    Evaluate a language model on validation batches.

    Loss is aggregated by valid target-token count rather than
    averaging batch-level mean losses.
    """

    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive.")

    device = torch.device(device)

    if autocast_dtype is not None and device.type == "cpu":
        if autocast_dtype == torch.float16:
            raise ValueError("CPU FP16 validation is unsupported.")

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_valid_tokens = 0
    evaluated_batches = 0

    autocast_context = (
        nullcontext()
        if autocast_dtype is None
        else torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
        )
    )

    try:
        with torch.inference_mode():

            for batch_index, batch in enumerate(val_loader):

                if (
                    max_batches is not None
                    and batch_index >= max_batches
                ):
                    break

                if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                    raise TypeError(
                        "Expected validation batch as (input_ids, labels)."
                    )

                input_ids, labels = batch

                input_ids = input_ids.to(
                    device=device,
                    dtype=torch.long,
                    non_blocking=True,
                )

                labels = labels.to(
                    device=device,
                    dtype=torch.long,
                    non_blocking=True,
                )

                if input_ids.ndim != 2 or labels.ndim != 2:
                    raise ValueError(
                        "Validation tensors must have shape [B, T]."
                    )

                if input_ids.shape != labels.shape:
                    raise ValueError(
                        "Validation input and label shapes must match."
                    )

                valid_tokens = labels[:, 1:].ne(-100).sum().item()

                if valid_tokens == 0:
                    continue

                with autocast_context:
                    logits = model(input_ids)

                    if not isinstance(logits, torch.Tensor):
                        raise TypeError(
                            "Model must return logits as a Tensor."
                        )

                    if logits.ndim != 3:
                        raise ValueError(
                            "Model logits must have shape [B, T, V]."
                        )

                    if logits.shape[:2] != labels.shape:
                        raise ValueError(
                            "Logits and labels dimensions do not match."
                        )

                    batch_loss = criterion(logits, labels)

                if not torch.isfinite(batch_loss):
                    raise RuntimeError(
                        "Non-finite validation loss detected."
                    )

                total_loss += batch_loss.item() * valid_tokens
                total_valid_tokens += valid_tokens
                evaluated_batches += 1

    finally:
        model.train(was_training)

    if total_valid_tokens == 0:
        raise RuntimeError(
            "Validation did not contain any valid target tokens."
        )

    average_loss = total_loss / total_valid_tokens

    try:
        perplexity = math.exp(average_loss)
    except OverflowError:
        perplexity = float("inf")

    metrics = {
        "val_loss": average_loss,
        "perplexity": perplexity,
        "valid_tokens": total_valid_tokens,
        "batches": evaluated_batches,
    }

    logger.info(
        "Validation | Batches={} | Tokens={:,} | "
        "Loss={:.6f} | Perplexity={:.4f}",
        evaluated_batches,
        total_valid_tokens,
        average_loss,
        perplexity,
    )

    return metrics
