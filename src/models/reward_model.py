
"""Reward model architecture for preference-based training."""

import torch
import torch.nn as nn

from loguru import logger

from src.models.llama import Llamma


class RewardHead(nn.Module):
    """Project a sequence representation into a scalar reward."""

    def __init__(self, hidden_size: int) -> None:
        """
        Initialize the scalar reward projection.

        Args:
            hidden_size: Dimension of the Transformer hidden representation.

        Raises:
            ValueError: If hidden_size is not positive.
        """
        super().__init__()

        if hidden_size <= 0:
            raise ValueError(
                f"hidden_size must be positive, received {hidden_size}."
            )

        self.projection = nn.Linear(hidden_size, 1)

        logger.info(
            "RewardHead initialized | Hidden size={}",
            hidden_size,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Convert selected hidden representations into scalar rewards.

        Args:
            hidden_states: Tensor of shape [batch_size, hidden_size].

        Returns:
            Scalar rewards with shape [batch_size].
        """
        if hidden_states.ndim != 2:
            raise ValueError(
                "RewardHead expects a 2D tensor with shape "
                "[batch_size, hidden_size]."
            )

        return self.projection(hidden_states).squeeze(-1)


class RewardModel(nn.Module):
    """LLaMA-based reward model for scoring prompt-response sequences."""

    def __init__(self, backbone: Llamma) -> None:
        """
        Initialize the reward model using an existing LLaMA backbone.

        Args:
            backbone: An initialized LLaMA model.

        Raises:
            TypeError: If backbone is not a Llamma instance.
        """
        super().__init__()

        if not isinstance(backbone, Llamma):
            raise TypeError(
                "backbone must be an instance of Llamma."
            )

        self.backbone = backbone
        self.hidden_size = backbone.hidden_size

        self.reward_head = RewardHead(self.hidden_size)

        logger.info(
            "RewardModel initialized | Hidden size={}",
            self.hidden_size,
        )

    def _get_last_valid_token_indices(
        self,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Find the final non-padding token index for every sequence.

        Args:
            attention_mask: Binary mask of shape [batch_size, sequence_length].
                Valid tokens are 1 and padding tokens are 0.

        Returns:
            Tensor of shape [batch_size] containing final valid token indices.

        Raises:
            ValueError: If the mask is invalid or a sequence is fully padded.
        """
        if attention_mask.ndim != 2:
            raise ValueError(
                "attention_mask must have shape [batch_size, sequence_length]."
            )

        if not torch.all(
            (attention_mask == 0) | (attention_mask == 1)
        ):
            raise ValueError(
                "attention_mask must contain only binary values 0 and 1."
            )

        valid_tokens = attention_mask.bool()

        if not torch.all(valid_tokens.any(dim=1)):
            raise ValueError(
                "Every sequence must contain at least one valid token."
            )

        positions = torch.arange(
            attention_mask.size(1),
            device=attention_mask.device,
        ).unsqueeze(0)

        positions = positions.expand_as(attention_mask)

        last_valid_indices = positions.masked_fill(
            ~valid_tokens,
            -1,
        ).max(dim=1).values

        return last_valid_indices

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Calculate one scalar reward for each prompt-response sequence.

        Args:
            input_ids: Token IDs with shape [batch_size, sequence_length].
            attention_mask: Optional binary mask with the same shape.
                Use 1 for valid tokens and 0 for padding.

        Returns:
            Reward scores with shape [batch_size].
        """
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch_size, sequence_length]."
            )

        batch_size, sequence_length = input_ids.shape

        if sequence_length == 0:
            raise ValueError("input_ids cannot have an empty sequence.")

        if attention_mask is None:
            last_valid_indices = torch.full(
                (batch_size,),
                sequence_length - 1,
                dtype=torch.long,
                device=input_ids.device,
            )
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "attention_mask shape must match input_ids shape. "
                    f"Received {tuple(attention_mask.shape)} and "
                    f"{tuple(input_ids.shape)}."
                )

            if attention_mask.device != input_ids.device:
                raise ValueError(
                    "attention_mask and input_ids must be on the same device."
                )

            last_valid_indices = self._get_last_valid_token_indices(
                attention_mask
            )

        # [B, T, hidden_size]
        hidden_states = self.backbone.forward_hidden_states(input_ids)

        # [B, hidden_size]
        batch_indices = torch.arange(
            batch_size,
            device=hidden_states.device,
        )

        final_hidden_states = hidden_states[
            batch_indices,
            last_valid_indices,
        ]

        # [B]
        rewards = self.reward_head(final_hidden_states)

        logger.debug(
            "Reward scores generated | Batch size={} | Shape={}",
            batch_size,
            tuple(rewards.shape),
        )

        return rewards
