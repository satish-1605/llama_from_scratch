"""LoRA and QLoRA adapter layers."""

import math
import torch
import torch.nn as nn
from loguru import logger
import torch.nn.functional as F
import bitsandbytes as bnb

class LoRALinear(nn.Module):
    """Apply LoRA to a frozen standard or NF4 linear layer.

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
                 dropout : float = 0.0,
                 adapter_dtype : torch.dtype | None = None)-> None:
        super().__init__()

        supported_layers = (nn.Linear, bnb.nn.Linear4bit)

        if not isinstance(base_layer, supported_layers):
            raise TypeError(
                "base_layer must be nn.Linear or "
                "bnb.nn.Linear4bit."
            )

        if (
            not isinstance(rank, int)
            or isinstance(rank, bool)
            or rank <= 0
        ):
            raise ValueError("rank must be a positive integer.")

        if (
            not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
            or not math.isfinite(alpha)
            or alpha < 0
        ):
            raise ValueError("alpha must be finite and non-negative.")

        if (
            not isinstance(dropout, (int, float))
            or isinstance(dropout, bool)
            or not math.isfinite(dropout)
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("dropout must be in [0, 1).")

        if adapter_dtype is None:
            adapter_dtype = (
                base_layer.compute_dtype
                if isinstance(base_layer, bnb.nn.Linear4bit)
                else base_layer.weight.dtype
            )

        if adapter_dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError("Unsupported adapter dtype.")

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features

        self.rank = rank
        self.alpha = float(alpha) 
        self.scaling = self.alpha / self.rank
        self.adapter_type = adapter_dtype

        #freeze pretrained params 
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

        adapter_device = base_layer.weight.device

        self.lora_A = nn.Parameter(
            torch.empty(
                rank,
                self.in_features,
                device= adapter_device,
                dtype = adapter_dtype,
            )
        )

        self.lora_B = nn.Parameter(
            torch.empty(
                self.out_features,
                rank,
                device=adapter_device,
                dtype=adapter_dtype,
            )
        )

        #standard LORA initialization 
        nn.init.kaiming_uniform_(self.lora_A, a= math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.dropout = nn.Dropout(p = float(dropout))

        logger.info(
            "Initialized LoRALinear | Input={} | Output={} | "
            "Rank={} | Adapter dtype={} | Base={}",
            self.in_features,
            self.out_features,
            rank,
            adapter_dtype,
            type(base_layer).__name__,
        )

    def forward(self, x: torch.Tensor)-> torch.Tensor:
        """Compute the frozen base output plus the LoRA update.

        Args:
            x: Input tensor with shape [..., in_features].

        Returns:
            Output tensor with shape [..., out_features].
        """

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected last input dimension {self.in_features}, "
                f"received {tuple(x.shape)}."
            )

        # Original pretrained Linear layer.
        base_output = self.base_layer(x)

        #lora branch input -> A -> B  ## Keep adapter computation independent of NF4 storage dtype.
        lora_input = self.dropout(x.to(self.adapter_type))

        intermediate = F.linear(lora_input, self.lora_A)
        lora_output = F.linear(intermediate, self.lora_B)

        # Match the base output dtype before addition.
        lora_output = lora_output.to(base_output.dtype)
        return base_output + self.scaling * lora_output