
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    hidden_size: int = 384
    num_layers: int = 6

    num_attn_heads: int = 6
    num_kv_heads: int = 2

    intermediate_size: int = 1024
    max_seq_len: int = 512

    norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    tie_word_embedding: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False

    embedding_init_std: float = 0.02

    # Attention backend selection
    attention_backend: str = "sdpa"

    def __post_init__(self):

        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        if self.num_attn_heads <= 0:
            raise ValueError("num_attn_heads must be positive.")

        if self.num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be positive.")

        if self.hidden_size % self.num_attn_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by num_attn_heads."
            )

        if self.num_attn_heads % self.num_kv_heads != 0:
            raise ValueError(
                "num_attn_heads must be divisible by num_kv_heads."
            )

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

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attn_heads

    @property
    def num_query_groups(self):
        return self.num_attn_heads // self.num_kv_heads
