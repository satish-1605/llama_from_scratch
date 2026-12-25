
"""Value model for PPO-based RLHF training."""

import torch
import torch.nn as nn

from loguru import logger

from src.models.llama import Llamma


class ValueHead(nn.Module):
    """Project Transformer hidden states into scalar value predictions."""

    def __init__(self, hidden_size: int) -> None:
        """Initialize the scalar value projection."""
        super().__init__()

        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool):
            raise TypeError("hidden_size must be an integer.")

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        self.projection = nn.Linear(hidden_size, 1)

        logger.info(
            "ValueHead initialized | Hidden size={}",
            hidden_size,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Convert hidden states [B, T, H] into values [B, T]."""
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError("hidden_states must be a torch.Tensor.")

        if hidden_states.ndim != 3:
            raise ValueError(
                "Expected hidden_states with shape [B, T, H]."
            )

        if hidden_states.shape[-1] != self.projection.in_features:
            raise ValueError(
                f"Expected hidden size {self.projection.in_features}, "
                f"received {hidden_states.shape[-1]}."
            )

        return self.projection(hidden_states).squeeze(-1)


class ValueModel(nn.Module):
    """LLaMA-based value model used by PPO."""

    def __init__(self, backbone: Llamma) -> None:
        """Initialize the value model around an existing LLaMA backbone."""
        super().__init__()

        if not isinstance(backbone, Llamma):
            raise TypeError("backbone must be an instance of Llamma.")

        self.backbone = backbone
        self.hidden_size = backbone.hidden_size
        self.value_head = ValueHead(self.hidden_size)

        logger.info(
            "ValueModel initialized | Hidden size={}",
            self.hidden_size,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return token-level value predictions [B, T]."""
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor.")

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [B, T]."
            )

        hidden_states = self.backbone.forward_hidden_states(
            input_ids=input_ids,
            use_cache=False,
        )

        values = self.value_head(hidden_states)

        logger.debug(
            "Value predictions generated | Input={} | Output={}",
            tuple(input_ids.shape),
            tuple(values.shape),
        )

        return values
