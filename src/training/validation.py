import math
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
from loguru import logger

from src.models.loss import CausalLMLoss

def evaluate_model(
        model : nn.Module,
        val_loader : Iterable,
        criterion : CausalLMLoss,
        device : torch.device,
        max_batches: int = None,
        )-> Dict[str, float]:

    """
    Evaluate a language model on validation batches.

    Loss is aggregated by valid target-token count rather than
    averaging batch-level mean losses.

    Args:
        model: Language model to evaluate.
        val_loader: Validation DataLoader.
        criterion: Causal language-model loss.
        device: Evaluation device.
        max_batches: Optional maximum number of validation batches.

    Returns:
        Dictionary containing validation loss and perplexity.
    """

    if max_batches is not None and max_batches < 1:
        raise ValueError("Max values must be positve")

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_valid_tokens = 0
    evaluated_batches = 0

    try:
        with torch.inference_mode():
            for batch_index, batch in enumerate(val_loader):
                if max_batches is not None and batch_index >= max_batches:
                    break

                if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                    raise TypeError(
                        "Expected validation batch as (input_ids, labels)."
                    )

                input_ids, labels = batch
                input_ids = input_ids.to(device=device, dtype = torch.long)
                labels = labels.to(device=device, dtype = torch.long)

                if input_ids.ndim != 2 or labels.ndim != 2:
                    raise ValueError(
                        "Validation tensors must have shape [B, T]."
                    )

                if input_ids.shape != labels.shape:
                    raise ValueError(
                        "Validation input and label shapes must match."
                    )

                logits = model(input_ids)
                if not isinstance(logits, torch.Tensor):
                    raise TypeError("Model must return logits as a Tensor.")

                if logits.ndim != 3:
                    raise ValueError(
                        "Model logits must have shape [B, T, V]."
                    )

                if logits.shape[:2] != labels.shape:
                    raise ValueError(
                        "Logits and labels dimensions do not match."
                    )

                valid_tokens = logits.ne(-100).sum().item()

                if valid_tokens == 0:
                    continue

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
        raise RuntimeError("Validation did not contain any valid target tokens")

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