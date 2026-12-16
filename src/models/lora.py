"""Low-Rank Adaptation (LoRA) modules."""

import math
import torch
import torch.nn as nn
from loguru import logger
import torch.nn.functional as F

class LoRALinear(nn.Module):
    """Apply Low-Rank Adaptation to an existing nn.Linear layer.

    The original linear layer is frozen, while two low-rank matrices
    (A and B) are introduced as trainable parameters.

    Forward computation:
        output = W(x) + (alpha / rank) * B(A(dropout(x)))

    Args:
        base_layer: Existing pretrained nn.Linear layer.
        rank: Rank of the low-rank adaptation matrices.
        alpha: LoRA scaling parameter.
        dropout: Dropout probability applied to the LoRA input branch.

    Raises:
        TypeError: If base_layer is not an nn.Linear instance.
        ValueError: If rank, alpha, or dropout is invalid.
    """

    def __init__(self,
                 base_layer : nn.Module,
                 rank : int = 8,
                 alpha : float = 16.0,
                 dropout : float = 0.0)-> None:
        super().__init__()

        if not isinstance(base_layer, nn.Linear):
            raise TypeError(
                "base_layer must be an instance of nn.Linear."
            )

        if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
            raise ValueError("rank must be a positive integer.")

        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
            raise ValueError("alpha must be a numeric value.")

        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and non-negative.")

        if (
            not isinstance(dropout, (int, float))
            or isinstance(dropout, bool)
            or not math.isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be in the range [0, 1).")

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features

        self.rank = rank
        self.alpha = alpha 
        self.scaling = self.alpha / self.rank

        #freeze pretrained params 
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

        # LoRA A: [rank, in_features]
        # LoRA B: [out_features, rank]

        self.lora_A = nn.Parameter(
            torch.empty(
                rank,
                self.in_features,
                device= self.base_layer.weight.device,
                dtype = self.base_layer.weight.dtype,
            )
        )

        self.lora_B = nn.Parameter(
            torch.empty(
                self.out_features,
                rank,
                device=base_layer.weight.device,
                dtype=base_layer.weight.dtype,
            )
        )

        #standard LORA initialization 
        nn.init.kaiming_uniform_(self.lora_A, a= math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.dropout = nn.Dropout(p = float(dropout))
        logger.info(
            "Initialized LoRALinear | "
            "in_features={} | out_features={} | "
            "rank={} | alpha={} | scaling={} | dropout={}",
            self.in_features,
            self.out_features,
            self.rank,
            self.alpha,
            self.scaling,
            dropout,
        )

    def forward(self, x: torch.Tensor)-> torch.Tensor:
        """Compute the frozen base output plus the LoRA update.

        Args:
            x: Input tensor with shape [..., in_features].

        Returns:
            Output tensor with shape [..., out_features].
        """

        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected input's last dimension to be "
                f"{self.in_features}, got {x.shape[-1]}."
            )

        # Original pretrained Linear layer.
        base_output = self.base_layer(x)

        #lora branch input -> A -> B
        lora_input = self.dropout(x)

        intermediate = F.linear(lora_input, self.lora_A)
        lora_output = F.linear(intermediate, self.lora_B)

        # Combine original output and scaled LoRA update.
        return base_output + self.scaling * lora_output