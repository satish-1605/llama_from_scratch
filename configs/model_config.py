
from dataclasses import dataclass
import math


@dataclass
class ModelConfig:
    """
    Configuration for the LLaMA-style decoder-only Transformer.

    Supports:
        1. Original RoPE
        2. Linear RoPE Scaling (Position Interpolation)
        3. YaRN RoPE Scaling

    max_seq_len:
        Original training context length.

    max_position_embeddings:
        Maximum inference context length.

    Note:
        RoPE scaling does not modify model parameters.
    """

    # --------------------------------------------------
    # Model architecture
    # --------------------------------------------------

    vocab_size: int = 32000
    hidden_size: int = 384
    num_layers: int = 6

    num_attn_heads: int = 6
    num_kv_heads: int = 2

    intermediate_size: int = 1024

    # Original training context length
    max_seq_len: int = 512

    # --------------------------------------------------
    # Normalization and positional encoding
    # --------------------------------------------------

    norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    # --------------------------------------------------
    # RoPE scaling configuration
    # --------------------------------------------------

    # Supported: none, linear, yarn
    rope_scaling_type: str = "none"

    # Context extension factor
    rope_scaling_factor: float = 1.0

    # Original context length used for scaling
    original_max_position_embeddings: int = 512

    # Maximum supported inference context
    max_position_embeddings: int = 512

    # YaRN correction parameters
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0

    # YaRN attention magnitude scaling
    yarn_attention_factor: float | None = None

    # --------------------------------------------------
    # Embedding and projection configuration
    # --------------------------------------------------

    tie_word_embedding: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False

    embedding_init_std: float = 0.02

    # --------------------------------------------------
    # Attention backend
    # --------------------------------------------------

    attention_backend: str = "sdpa"

    def __post_init__(self):

        # --------------------------------------------------
        # Basic architecture validation
        # --------------------------------------------------

        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        if self.num_attn_heads <= 0:
            raise ValueError("num_attn_heads must be positive.")

        if self.num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be positive.")

        if self.intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive.")

        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")

        if self.hidden_size % self.num_attn_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by num_attn_heads."
            )

        if self.num_attn_heads % self.num_kv_heads != 0:
            raise ValueError(
                "num_attn_heads must be divisible by num_kv_heads."
            )

        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive.")

        # --------------------------------------------------
        # RoPE scaling validation
        # --------------------------------------------------

        valid_scaling_types = (
            "none",
            "linear",
            "yarn",
        )

        if self.rope_scaling_type not in valid_scaling_types:
            raise ValueError(
                f"Unsupported RoPE scaling type: "
                f"{self.rope_scaling_type}. "
                f"Supported types: {valid_scaling_types}"
            )

        if self.rope_scaling_factor < 1.0:
            raise ValueError(
                "rope_scaling_factor must be >= 1.0."
            )

        if self.original_max_position_embeddings <= 0:
            raise ValueError(
                "original_max_position_embeddings must be positive."
            )

        if self.max_position_embeddings <= 0:
            raise ValueError(
                "max_position_embeddings must be positive."
            )

        if (
            self.max_position_embeddings
            < self.original_max_position_embeddings
        ):
            raise ValueError(
                "max_position_embeddings cannot be smaller "
                "than original_max_position_embeddings."
            )

        # --------------------------------------------------
        # Scaling factor consistency
        # --------------------------------------------------

        if self.rope_scaling_type in ("linear", "yarn"):

            if self.rope_scaling_factor <= 1.0:
                raise ValueError(
                    "Linear and YaRN scaling require "
                    "rope_scaling_factor > 1.0."
                )

            expected_factor = (
                self.max_position_embeddings
                / self.original_max_position_embeddings
            )

            if not math.isclose(
                self.rope_scaling_factor,
                expected_factor,
                rel_tol=1e-5,
                abs_tol=1e-8,
            ):
                raise ValueError(
                    "rope_scaling_factor must match "
                    "max_position_embeddings / "
                    "original_max_position_embeddings. "
                    f"Expected {expected_factor}, "
                    f"got {self.rope_scaling_factor}."
                )

        elif self.rope_scaling_factor != 1.0:
            raise ValueError(
                "Original RoPE requires rope_scaling_factor=1.0."
            )

        # --------------------------------------------------
        # YaRN-specific validation
        # --------------------------------------------------

        if self.yarn_beta_fast <= 0:
            raise ValueError(
                "yarn_beta_fast must be positive."
            )

        if self.yarn_beta_slow <= 0:
            raise ValueError(
                "yarn_beta_slow must be positive."
            )

        if self.yarn_beta_fast <= self.yarn_beta_slow:
            raise ValueError(
                "yarn_beta_fast must be greater than "
                "yarn_beta_slow."
            )

        if self.yarn_attention_factor is not None:

            if self.yarn_attention_factor <= 0:
                raise ValueError(
                    "yarn_attention_factor must be positive."
                )

        # --------------------------------------------------
        # Attention backend validation
        # --------------------------------------------------

        if self.attention_backend not in (
            "sdpa",
            "triton_flash",
        ):
            raise ValueError(
                f"Unsupported attention backend: "
                f"{self.attention_backend}"
            )

        if self.attention_backend == "triton_flash":

            if self.hidden_size // self.num_attn_heads != 64:
                raise ValueError(
                    "Triton FlashAttention currently requires "
                    "head_dim=64."
                )

    # --------------------------------------------------
    # Derived architecture properties
    # --------------------------------------------------

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attn_heads

    @property
    def num_query_groups(self):
        return self.num_attn_heads // self.num_kv_heads

    @property
    def rope_scaling_enabled(self):
        return self.rope_scaling_type != "none"