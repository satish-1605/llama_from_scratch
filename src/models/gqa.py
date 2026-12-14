
"""Grouped Query Attention with configurable RoPE scaling."""

import torch
import torch.nn as nn

from loguru import logger

from src.models.attention import ScaledDotProductAttention
from src.models.rope import RotaryEmbedding

from src.ops.flash_attention_triton import flash_attention_triton


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention with Original RoPE, Linear PI and YaRN.

    Input:
        [B, T, hidden_dim]

    Q:
        [B, Hq, T, head_dim]

    K/V:
        [B, Hkv, T, head_dim]

    KV cache:
        (key, value)
    """

    def __init__(
        self,
        hidden_dim: int,
        num_query_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        attention_backend: str = "sdpa",
        max_position_embeddings: int = 512,
        rope_scaling_type: str = "none",
        rope_scaling_factor: float = 1.0,
        original_max_position_embeddings: int = 512,
        yarn_beta_fast: float = 32.0,
        yarn_beta_slow: float = 1.0,
        yarn_attention_factor: float | None = None,
    ) -> None:

        super().__init__()

        # --------------------------------------------------
        # Validation
        # --------------------------------------------------

        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")

        if num_query_heads <= 0:
            raise ValueError("num_query_heads must be positive.")

        if num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be positive.")

        if hidden_dim % num_query_heads != 0:
            raise ValueError(
                "hidden_dim must be divisible by num_query_heads."
            )

        if num_query_heads % num_kv_heads != 0:
            raise ValueError(
                "num_query_heads must be divisible by num_kv_heads."
            )

        if attention_backend not in ("sdpa", "triton_flash"):
            raise ValueError(
                f"Unsupported attention backend: {attention_backend}"
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        # --------------------------------------------------
        # Architecture dimensions
        # --------------------------------------------------

        self.hidden_dim = hidden_dim
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads

        self.head_dim = hidden_dim // num_query_heads

        self.num_query_groups = (
            num_query_heads // num_kv_heads
        )

        self.kv_dim = num_kv_heads * self.head_dim

        self.attention_backend = attention_backend

        # --------------------------------------------------
        # Projection layers
        # --------------------------------------------------

        self.q_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.k_proj = nn.Linear(
            hidden_dim,
            self.kv_dim,
            bias=False,
        )

        self.v_proj = nn.Linear(
            hidden_dim,
            self.kv_dim,
            bias=False,
        )

        self.o_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        # --------------------------------------------------
        # Configurable RoPE
        # --------------------------------------------------

        self.rope = RotaryEmbedding(
            head_dim=self.head_dim,
            base=rope_base,
            max_position_embeddings=max_position_embeddings,
            scaling_type=rope_scaling_type,
            scaling_factor=rope_scaling_factor,
            original_max_position_embeddings=(
                original_max_position_embeddings
            ),
            beta_fast=yarn_beta_fast,
            beta_slow=yarn_beta_slow,
            attention_factor=yarn_attention_factor,
        )

        # --------------------------------------------------
        # Attention
        # --------------------------------------------------

        self.attention = ScaledDotProductAttention(
            dropout=dropout
        )

        logger.info(
            "Initialized GQA | hidden_dim={} | "
            "query_heads={} | kv_heads={} | "
            "head_dim={} | backend={} | RoPE={}",
            hidden_dim,
            num_query_heads,
            num_kv_heads,
            self.head_dim,
            attention_backend,
            rope_scaling_type,
        )

    # ------------------------------------------------------
    # Query head splitting
    # ------------------------------------------------------

    def split_query_heads(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Convert [B,T,D] into [B,Hq,T,Dh]."""

        if x.ndim != 3:
            raise ValueError("Expected a 3D tensor [B,T,D].")

        batch_size, seq_len, hidden_dim = x.shape

        if hidden_dim != self.hidden_dim:
            raise ValueError("Invalid hidden dimension.")

        x = x.reshape(
            batch_size,
            seq_len,
            self.num_query_heads,
            self.head_dim,
        )

        return x.transpose(1, 2)

    # ------------------------------------------------------
    # KV head splitting
    # ------------------------------------------------------

    def split_kv_heads(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Convert [B,T,Hkv*Dh] into [B,Hkv,T,Dh]."""

        if x.ndim != 3:
            raise ValueError("Expected a 3D tensor [B,T,Dkv].")

        batch_size, seq_len, kv_dim = x.shape

        if kv_dim != self.kv_dim:
            raise ValueError("Invalid KV dimension.")

        x = x.reshape(
            batch_size,
            seq_len,
            self.num_kv_heads,
            self.head_dim,
        )

        return x.transpose(1, 2)

    # ------------------------------------------------------
    # Query grouping
    # ------------------------------------------------------

    def group_query_heads(
        self,
        q: torch.Tensor,
    ) -> torch.Tensor:
        """Organize Query heads by their corresponding KV groups."""

        if q.ndim != 4:
            raise ValueError("Expected Q with four dimensions.")

        batch_size, num_heads, seq_len, head_dim = q.shape

        if num_heads != self.num_query_heads:
            raise ValueError("Invalid Query head count.")

        if head_dim != self.head_dim:
            raise ValueError("Invalid Query head dimension.")

        return q.reshape(
            batch_size,
            self.num_kv_heads,
            self.num_query_groups,
            seq_len,
            head_dim,
        )

    # ------------------------------------------------------
    # Merge Query heads
    # ------------------------------------------------------

    def merge_query_heads(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Convert [B,Hq,T,Dh] into [B,T,D]."""

        if x.ndim != 4:
            raise ValueError("Expected a 4D attention output.")

        batch_size, num_heads, seq_len, head_dim = x.shape

        if num_heads != self.num_query_heads:
            raise ValueError("Invalid Query head count.")

        if head_dim != self.head_dim:
            raise ValueError("Invalid head dimension.")

        return (
            x.transpose(1, 2)
            .contiguous()
            .reshape(batch_size, seq_len, self.hidden_dim)
        )

    # ------------------------------------------------------
    # Output projection
    # ------------------------------------------------------

    def project_output(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Merge attention heads and apply output projection."""

        return self.o_proj(
            self.merge_query_heads(x)
        )

    # ------------------------------------------------------
    # Forward
    # ------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = True,
        position_offset: int | None = None,
        past_key_value: tuple[
            torch.Tensor, torch.Tensor
        ] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input x must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError("Expected input [B,T,D].")

        if x.size(-1) != self.hidden_dim:
            raise ValueError("Invalid hidden dimension.")

        if x.size(0) == 0 or x.size(1) == 0:
            raise ValueError("Batch and sequence dimensions must be positive.")

        if not isinstance(use_cache, bool):
            raise TypeError("use_cache must be a boolean.")

        if not isinstance(is_causal, bool):
            raise TypeError("is_causal must be a boolean.")

        if past_key_value is not None and not use_cache:
            raise ValueError(
                "use_cache=True is required with past_key_value."
            )

        if use_cache and self.attention_backend != "sdpa":
            raise RuntimeError(
                "KV Cache currently supports SDPA only."
            )

        batch_size, seq_len, _ = x.shape

        # --------------------------------------------------
        # 1. Validate previous cache
        # --------------------------------------------------

        past_length = 0

        if past_key_value is not None:

            if not isinstance(past_key_value, (tuple, list)):
                raise TypeError("past_key_value must be a K/V pair.")

            if len(past_key_value) != 2:
                raise ValueError("Cache must contain K and V.")

            past_key, past_value = past_key_value

            expected_shape = (
                batch_size,
                self.num_kv_heads,
            )

            if past_key.ndim != 4 or past_value.ndim != 4:
                raise ValueError("Cached K/V must be 4D tensors.")

            if past_key.shape != past_value.shape:
                raise ValueError("Cached K/V shapes must match.")

            if past_key.shape[:2] != expected_shape:
                raise ValueError("Invalid cached batch or KV head count.")

            if past_key.shape[-1] != self.head_dim:
                raise ValueError("Invalid cached head dimension.")

            if past_key.device != x.device or past_value.device != x.device:
                raise ValueError("Cached K/V must be on the input device.")

            if past_key.dtype != x.dtype or past_value.dtype != x.dtype:
                raise ValueError("Cached K/V dtype must match input dtype.")

            past_length = past_key.shape[-2]

        # --------------------------------------------------
        # 2. Resolve position offset
        # --------------------------------------------------

        if position_offset is None:
            position_offset = past_length

        if not isinstance(position_offset, int) or isinstance(
            position_offset, bool
        ):
            raise TypeError("position_offset must be an integer.")

        if position_offset < 0:
            raise ValueError("position_offset cannot be negative.")

        # --------------------------------------------------
        # 3. Q/K/V projections
        # --------------------------------------------------

        q = self.split_query_heads(self.q_proj(x))
        k = self.split_kv_heads(self.k_proj(x))
        v = self.split_kv_heads(self.v_proj(x))

        # Q: [B,Hq,T,Dh]
        # K: [B,Hkv,T,Dh]
        # V: [B,Hkv,T,Dh]

        # --------------------------------------------------
        # 4. Apply RoPE to NEW Q and K only
        # --------------------------------------------------

        cos, sin = self.rope(
            seq_len=seq_len,
            device=q.device,
            dtype=q.dtype,
            position_offset=position_offset,
        )

        q= self.rope.apply_rotary_emb(
            x= q,        
            cos=cos,
            sin=sin,
        )

        k= self.rope.apply_rotary_emb(
                    x= k,            
                    cos=cos,
                    sin=sin,
                )

        # --------------------------------------------------
        # 5. Append previous KV cache
        # --------------------------------------------------

        if past_key_value is not None:

            k = torch.cat(
                [past_key, k],
                dim=-2,
            )

            v = torch.cat(
                [past_value, v],
                dim=-2,
            )

        present_key_value = (
            (k, v) if use_cache else None
        )

        # --------------------------------------------------
        # 6. Attention
        # --------------------------------------------------       
        
        if self.attention_backend == "sdpa":

            # Cached decoding:
            # Attention module already supports offset-aware
            # causal masking using seq_k - seq_q.

            attention_output = self.attention(
                q,
                k,
                v,
                is_causal=is_causal,
            )

        elif self.attention_backend == "triton_flash":

            if not is_causal:
                raise ValueError(
                    "Triton FlashAttention supports causal attention only."
                )

            if past_length > 0:
                raise RuntimeError(
                    "Triton FlashAttention does not support KV Cache."
                )

            if self.training or torch.is_grad_enabled():
                raise RuntimeError(
                    "Triton FlashAttention requires eval mode "
                    "and gradients disabled."
                )

            attention_output = flash_attention_triton(q, k, v)


        else:
            raise RuntimeError(
                f"Invalid attention backend: {self.attention_backend}"
            )

        # --------------------------------------------------
        # 7. Merge heads and output projection
        # --------------------------------------------------

        output = self.project_output(attention_output)

        logger.debug(
            "GQA completed | Q={} | K={} | V={} | output={} | "
            "past_length={} | cache={}",
            tuple(q.shape),
            tuple(k.shape),
            tuple(v.shape),
            tuple(output.shape),
            past_length,
            use_cache,
        )

        if use_cache:
            return output, present_key_value

        return output