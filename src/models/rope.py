
"""
Rotary Positional Embeddings (RoPE)
===================================

Supports:
    1. Original RoPE
    2. Linear Position Interpolation (PI)
    3. YaRN frequency-dependent interpolation

Tensor conventions:
    Input:  [batch, num_heads, seq_len, head_dim]
    Cos:    [1, 1, seq_len, head_dim]
    Sin:    [1, 1, seq_len, head_dim]

Position IDs are absolute positions, which makes this
implementation compatible with KV-cache incremental decoding.
"""

import math
from typing import Optional

import torch
import torch.nn as nn

from loguru import logger


class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding with optional context scaling.

    Args:
        head_dim: Attention head dimension.
        max_position_embeddings: Maximum supported position.
        base: Original RoPE theta/base.
        scaling_type: none, linear or yarn.
        scaling_factor: Context extension factor.
        original_max_position_embeddings: Original context length.
        beta_fast: YaRN fast correction parameter.
        beta_slow: YaRN slow correction parameter.
        attention_factor: Optional YaRN attention magnitude factor.

    Notes:
        Original RoPE remains the default.
        Scaling changes positional frequencies, not model weights.
    """

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 512,
        base: float = 10000.0,
        scaling_type: str = "none",
        scaling_factor: float = 1.0,
        original_max_position_embeddings: int = 512,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        attention_factor: Optional[float] = None,
    ) -> None:

        super().__init__()

        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be a positive even integer."
            )

        if max_position_embeddings <= 0:
            raise ValueError(
                "max_position_embeddings must be positive."
            )

        if base <= 0:
            raise ValueError("base must be positive.")

        if scaling_type not in ("none", "linear", "yarn"):
            raise ValueError(
                "scaling_type must be one of: none, linear, yarn."
            )

        if scaling_factor < 1.0:
            raise ValueError(
                "scaling_factor must be >= 1.0."
            )

        if original_max_position_embeddings <= 0:
            raise ValueError(
                "original_max_position_embeddings must be positive."
            )

        if scaling_type in ("linear", "yarn"):

            if scaling_factor <= 1.0:
                raise ValueError(
                    "Linear and YaRN require scaling_factor > 1."
                )

            expected_factor = (
                max_position_embeddings
                / original_max_position_embeddings
            )

            if not math.isclose(
                scaling_factor,
                expected_factor,
                rel_tol=1e-5,
                abs_tol=1e-8,
            ):
                raise ValueError(
                    "scaling_factor must equal "
                    "max_position_embeddings / "
                    "original_max_position_embeddings."
                )

        elif scaling_factor != 1.0:
            raise ValueError(
                "Original RoPE requires scaling_factor=1.0."
            )

        if beta_fast <= 0 or beta_slow <= 0:
            raise ValueError("YaRN beta values must be positive.")

        if beta_fast <= beta_slow:
            raise ValueError(
                "beta_fast must be greater than beta_slow."
            )

        if attention_factor is not None and attention_factor <= 0:
            raise ValueError(
                "attention_factor must be positive."
            )

        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = float(base)

        self.scaling_type = scaling_type
        self.scaling_factor = float(scaling_factor)

        self.original_max_position_embeddings = (
            original_max_position_embeddings
        )

        self.beta_fast = float(beta_fast)
        self.beta_slow = float(beta_slow)

        # --------------------------------------------------
        # Original inverse frequencies
        # --------------------------------------------------

        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(
                    0,
                    head_dim,
                    2,
                    dtype=torch.float32,
                )
                / head_dim
            )
        )

        # --------------------------------------------------
        # Apply scaling strategy
        # --------------------------------------------------

        if scaling_type == "none":

            scaled_inv_freq = inv_freq

            self.attention_factor = 1.0

        elif scaling_type == "linear":

            scaled_inv_freq = (
                inv_freq / self.scaling_factor
            )

            self.attention_factor = 1.0

        else:

            scaled_inv_freq = self._apply_yarn_scaling(
                inv_freq=inv_freq,
                attention_factor=attention_factor,
            )

        self.register_buffer(
            "inv_freq",
            scaled_inv_freq,
            persistent=False,
        )

        logger.info(
            "RoPE initialized: type={}, head_dim={}, "
            "context={}, scaling_factor={}, attention_factor={}",
            self.scaling_type,
            self.head_dim,
            self.max_position_embeddings,
            self.scaling_factor,
            self.attention_factor,
        )

    # ------------------------------------------------------
    # YaRN correction helpers
    # ------------------------------------------------------

    @staticmethod
    def _correction_dimension(
        num_rotations: float,
        head_dim: int,
        base: float,
        original_context: int,
    ) -> float:
        """
        Calculate the YaRN correction dimension.

        Formula:
            d * ln(original_context / (2*pi*num_rotations))
            ------------------------------------------------
                         2 * ln(base)
        """

        if num_rotations <= 0:
            raise ValueError(
                "num_rotations must be positive."
            )

        return (
            head_dim
            * math.log(
                original_context
                / (2.0 * math.pi * num_rotations)
            )
            / (2.0 * math.log(base))
        )

    @staticmethod
    def _correction_range(
        beta_fast: float,
        beta_slow: float,
        head_dim: int,
        base: float,
        original_context: int,
    ) -> tuple[int, int]:

        low = math.floor(
            RotaryEmbedding._correction_dimension(
                beta_fast,
                head_dim,
                base,
                original_context,
            )
        )

        high = math.ceil(
            RotaryEmbedding._correction_dimension(
                beta_slow,
                head_dim,
                base,
                original_context,
            )
        )

        max_index = head_dim // 2 - 1

        low = max(0, min(low, max_index))
        high = max(0, min(high, max_index))

        if high <= low:
            high = min(low + 1, max_index)

        if high <= low:
            return 0, head_dim // 2

        return low, high

    def _apply_yarn_scaling(
        self,
        inv_freq: torch.Tensor,
        attention_factor: Optional[float],
    ) -> torch.Tensor:
        """
        Apply YaRN frequency-dependent interpolation.

        Low frequency indices preserve original frequencies.
        Higher indices transition towards interpolated frequencies.
        """

        low, high = self._correction_range(
            beta_fast=self.beta_fast,
            beta_slow=self.beta_slow,
            head_dim=self.head_dim,
            base=self.base,
            original_context=self.original_max_position_embeddings,
        )

        indices = torch.arange(
            self.head_dim // 2,
            dtype=torch.float32,
            device=inv_freq.device,
        )

        # Smooth ramp from original to interpolated frequencies.
        ramp = (
            indices - low
        ) / max(high - low, 1)

        ramp = ramp.clamp(0.0, 1.0)

        interpolated_inv_freq = (
            inv_freq / self.scaling_factor
        )

        scaled_inv_freq = (
            inv_freq * (1.0 - ramp)
            + interpolated_inv_freq * ramp
        )

        # YaRN default magnitude correction.
        if attention_factor is None:

            attention_factor = (
                1.0 + 0.1 * math.log(self.scaling_factor)
            )

        self.attention_factor = float(attention_factor)

        logger.info(
            "YaRN correction range: low={}, high={}, "
            "attention_factor={:.6f}",
            low,
            high,
            self.attention_factor,
        )

        return scaled_inv_freq

    # ------------------------------------------------------
    # Position generation
    # ------------------------------------------------------

    def _build_position_ids(
        self,
        seq_len: int,
        device: torch.device,
        position_offset: int = 0,
    ) -> torch.Tensor:

        if seq_len <= 0:
            raise ValueError("seq_len must be positive.")

        if position_offset < 0:
            raise ValueError(
                "position_offset cannot be negative."
            )

        end_position = position_offset + seq_len

        if end_position > self.max_position_embeddings:
            raise ValueError(
                f"Requested positions up to {end_position}, "
                f"but maximum supported context is "
                f"{self.max_position_embeddings}."
            )

        return torch.arange(
            position_offset,
            end_position,
            device=device,
            dtype=torch.long,
        )

    # ------------------------------------------------------
    # Forward
    # ------------------------------------------------------

    def forward(
        self,
        seq_len: Optional[int] = None,
        position_offset: int = 0,
        position_ids: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate rotary cosine and sine embeddings.

        Returns:
            cos: [1, 1, seq_len, head_dim]
            sin: [1, 1, seq_len, head_dim]

        position_ids can be supplied directly for cached decoding
        or non-standard position layouts.
        """

        if position_ids is not None:

            if position_ids.ndim != 1:
                raise ValueError(
                    "position_ids must be a 1D tensor."
                )

            if position_ids.numel() == 0:
                raise ValueError(
                    "position_ids cannot be empty."
                )

            if position_ids.dtype not in (
                torch.int32,
                torch.int64,
            ):
                raise TypeError(
                    "position_ids must have integer dtype."
                )

            if torch.any(position_ids < 0):
                raise ValueError(
                    "position_ids cannot contain negative values."
                )

            if torch.any(
                position_ids >= self.max_position_embeddings
            ):
                raise ValueError(
                    "position_ids exceed maximum context length."
                )

            positions = position_ids

        else:

            if seq_len is None:
                raise ValueError(
                    "Provide either seq_len or position_ids."
                )

            if device is None:
                device = self.inv_freq.device

            positions = self._build_position_ids(
                seq_len=seq_len,
                device=device,
                position_offset=position_offset,
            )

        if device is not None:
            positions = positions.to(device)

        # Compute frequencies in float32 for numerical stability.
        inv_freq = self.inv_freq.float()

        positions = positions.float()

        freqs = torch.outer(
            positions,
            inv_freq,
        )

        # Duplicate frequency values for both dimensions
        # of each rotary pair.
        emb = torch.cat(
            [freqs, freqs],
            dim=-1,
        )

        cos = emb.cos()
        sin = emb.sin()

        # Applying this factor to both Q and K's cos/sin
        # scales their dot-product magnitude by factor squared.
        if self.attention_factor != 1.0:

            cos = cos * self.attention_factor
            sin = sin * self.attention_factor

        # [1, 1, seq_len, head_dim]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        if dtype is not None:

            cos = cos.to(dtype=dtype)
            sin = sin.to(dtype=dtype)

        return cos, sin

    # ------------------------------------------------------
    # Rotation helpers
    # ------------------------------------------------------

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        """
        Rotate the last dimension by splitting it into halves.

        Input:
            [..., head_dim]

        Output:
            [..., head_dim]
        """

        half_dim = x.shape[-1] // 2

        x1 = x[..., :half_dim]
        x2 = x[..., half_dim:]

        return torch.cat(
            [-x2, x1],
            dim=-1,
        )

    @staticmethod
    def apply_rotary_emb(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply rotary transformation.

        Args:
            x: [B, H, S, D]
            cos: [1, 1, S, D]
            sin: [1, 1, S, D]

        Returns:
            Rotated tensor with the same shape as x.
        """

        if x.ndim != 4:
            raise ValueError(
                "x must have shape [B, H, S, D]."
            )

        if x.shape[-1] % 2 != 0:
            raise ValueError(
                "The last dimension of x must be even."
            )

        if cos.shape[-2:] != x.shape[-2:]:
            raise ValueError(
                "cos dimensions must match sequence and head dimensions."
            )

        if sin.shape != cos.shape:
            raise ValueError(
                "sin and cos must have identical shapes."
            )

        return (
            x * cos
            + RotaryEmbedding.rotate_half(x) * sin
        )
