from loguru import logger
import torch
import torch.nn as nn
import math

class TransformerBlock(nn.Module):
    """
    Pre-Norm Decoder Transformer Block.

    Components:
        1. First normalization layer.
        2. Grouped Query Attention (or compatible attention module).
        3. First residual connection.
        4. Second normalization layer.
        5. Feed Forward Network (e.g. SwiGLU).
        6. Second residual connection.

    Expected input/output:
        [batch_size, sequence_length, d_model]

    Args:
        d_model: Model embedding dimension.
        attention: Existing attention/GQA module.
        feed_forward: Existing feed-forward module, e.g. SwiGLU.
        norm1: First normalization module, e.g. RMSNorm.
        norm2: Second normalization module, e.g. RMSNorm.
    """

    def __init__(self, 
                 d_model: int,
                 attention : nn.Module,
                 feed_forward : nn.Module,
                 norm1: nn.Module,
                 norm2: nn.Module,
                 )-> None:
        super().__init__()
        if not isinstance(d_model, int) or isinstance(d_model, bool):
            raise TypeError("d_model must be an integer.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        modules = {
            "attention":attention,
            "feed_forward":feed_forward,
            "norm1":norm1,
            "norm2":norm2
        }

        for name, module in modules.items():
            if not isinstance(module, nn.Module):
                raise ValueError(f"{name} must be a torch.nn.Module")

        self.d_model = d_model

        self.norm1 = norm1        
        self.attention = attention

        self.norm2 = norm2
        self.feed_forward = feed_forward

        logger.info(
            "Initialized TransformerBlock | d_model={} | "
            "attention={} | feed_forward={}",
            d_model,
            attention.__class__.__name__,
            feed_forward.__class__.__name__,
        )

    
    def forward(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor]
    ]:
        """
        Execute Pre-Norm Transformer Block with optional KV cache.

        Args:
            x: [B, T, d_model]
            past_key_value: Layer-specific previous K/V.
            use_cache: Whether to return updated cache.

        Returns:
            Normal mode:
                [B, T, d_model]

            Cache mode:
                (hidden_states, present_key_value)
        """

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input x must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                f"Expected input [B, T, D], got {tuple(x.shape)}."
            )

        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected hidden dimension {self.d_model}, "
                f"got {x.shape[-1]}."
            )

        # 1. Pre-Norm attention
        attention_input = self.norm1(x)

        if use_cache:
            attention_output, present_key_value = self.attention(
                attention_input,
                past_key_value=past_key_value,
                use_cache=True,
            )
        else:
            attention_output = self.attention(attention_input)
            present_key_value = None

        if attention_output.shape != x.shape:
            raise ValueError(
                "Attention output shape must match input shape."
            )

        # 2. Attention residual
        x = x + attention_output

        # 3. Feed-forward
        ffn_output = self.feed_forward(self.norm2(x))

        if ffn_output.shape != x.shape:
            raise ValueError(
                "Feedforward output shape must match input shape."
            )

        # 4. Feed-forward residual
        x = x + ffn_output

        if use_cache:
            return x, present_key_value

        return x