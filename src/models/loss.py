
"""Causal language modelling loss utilities."""

import torch
import torch.nn as nn


class CausalLMLoss(nn.Module):
    """Calculate next-token cross-entropy loss with ignored labels."""

    def __init__(self, ignore_index: int = -100):
        """Initialize the causal language modelling loss."""

        super().__init__()
        self.ignore_index = ignore_index

        self.loss_fn = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
        )

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate shifted next-token prediction loss."""

        if logits.ndim != 3:
            raise ValueError(
                f"Expected logits [B,T,V], got {tuple(logits.shape)}."
            )

        if labels.ndim != 2:
            raise ValueError(
                f"Expected labels [B,T], got {tuple(labels.shape)}."
            )

        if logits.shape[:2] != labels.shape:
            raise ValueError(
                "Logits and labels dimensions do not match."
            )

        if labels.dtype != torch.long:
            raise TypeError("labels must have dtype torch.long.")

        if logits.shape[1] < 2:
            raise ValueError(
                "Sequence length must be at least 2 for causal loss."
            )

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        valid_targets = shift_labels.ne(self.ignore_index).sum()

        if valid_targets.item() == 0:
            raise ValueError(
                "No valid next-token targets found after shifting."
            )

        batch_size, sequence_length, vocab_size = (
            shift_logits.shape
        )

        return self.loss_fn(
            shift_logits.reshape(
                batch_size * sequence_length,
                vocab_size,
            ),
            shift_labels.reshape(
                batch_size * sequence_length,
            ),
        )
