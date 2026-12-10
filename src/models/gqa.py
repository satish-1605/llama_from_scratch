from loguru import logger
import torch
import torch.nn as nn

from src.models.attention import ScaledDotProductAttention
from src.models.rope import (RotaryEmbedding, apply_rotary_pos_emb)

from src.ops.flash_attention_triton import flash_attention_triton

class GroupedQueryAttention(nn.Module):
    """
    Implements GQA projections and tensor transformations.

    Multiple Query heads share a single Key and Value head.

    Args:
        hidden_dim (int): Input and output hidden dimension.
        num_query_heads (int): Number of Query heads.
        num_kv_heads (int): Number of Key/Value heads.

    Attributes:
        head_dim (int): Dimension of each attention head.
        num_query_groups (int): Query heads per KV head.
        kv_dim (int): Combined dimension of all KV heads.

    Expected input:
        [batch_size, sequence_length, hidden_dim]

    Query output:
        [batch_size, num_query_heads, sequence_length, head_dim]

    Key and Value output:
        [batch_size, num_kv_heads, sequence_length, head_dim]

    Grouped Query output:
        [batch_size, num_kv_heads, num_query_groups,
         sequence_length, head_dim]
    """

    def __init__(self, hidden_dim:int, 
                 num_query_heads:int, 
                 num_kv_heads:int,
                 dropout : float = 0.0,
                 rope_base : float = 10000.0,
                 attention_backend : str = "sdpa"
                 )->None:
        super().__init__()

        if hidden_dim <= 0:
            raise ValueError(
                f"hidden_dim must be positive, got {hidden_dim}"
            )

        if num_query_heads <= 0:
            raise ValueError(
                f"num_query_heads must be positive, "
                f"got {num_query_heads}"
            )

        if num_kv_heads <= 0:
            raise ValueError(
                f"num_kv_heads must be positive, got {num_kv_heads}"
            )

        if hidden_dim % num_query_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible "
                f"by num_query_heads ({num_query_heads})."
            )

        if num_query_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_query_heads ({num_query_heads}) must be "
                f"divisible by num_kv_heads ({num_kv_heads})."
            )

        if attention_backend not in ("sdpa", "triton_flash"):
            raise ValueError(
                f"Unsupported attention backend: {attention_backend}. "
                "Supported: sdpa, triton_flash."
            )

        self.hidden_dim = hidden_dim
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads

        self.head_dim = hidden_dim // num_query_heads

        self.num_query_groups = (num_query_heads // num_kv_heads)

        self.kv_dim = num_kv_heads * self.head_dim

        self.attention_backend = attention_backend

        # query projection D -> Hq * Dh
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # k and v  projection D -> Hkv * Dh
        self.k_proj = nn.Linear(hidden_dim, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.kv_dim, bias=False)

        # output proj D -> D
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        #rope 
        self.rope = RotaryEmbedding(
            head_dim=self.head_dim,
            base=rope_base
        )

        # attention
        self.attention = ScaledDotProductAttention(dropout=dropout)

        logger.info(
        "Initialized GQA | hidden_dim={} | "
        "query_heads={} | kv_heads={} | "
        "head_dim={} | backend={}",
        self.hidden_dim,
        self.num_query_heads,
        self.num_kv_heads,
        self.head_dim,
        self.attention_backend,
        )

    def split_query_heads(self, x:torch.Tensor)->torch.Tensor:
        """
        Split Query projection into multiple attention heads.

        Input:
            [B, T, D]

        Output:
            [B, Hq, T, Dh]
        """

        if x.ndim != 3:
            raise ValueError(f"Expected a 3D tensor [B, T, D], got {x.shape}")

        batch_size, seq_len, hidden_dim = x.shape

        if hidden_dim != self.hidden_dim:
            raise ValueError(
                f"Expected hidden dimension {self.hidden_dim}, "
                f"got {hidden_dim}"
            )
        # [B, T, D] => [B, T, Hq, Dh]
        x = x.reshape(batch_size, seq_len, self.num_query_heads, self.head_dim)

        # [B, T, Hq, Dh] => [B, Hq, T, Dh]
        x = x.transpose(1, 2)

        return x

    def split_kv_heads(self, x:torch.Tensor)-> torch.Tensor:
        """
        Split Key or Value projection into KV heads.

        Input:
            [B, T, Hkv * Dh]

        Output:
            [B, Hkv, T, Dh]
        """

        if x.ndim != 3:
            raise ValueError(
                f"Expected a 3D tensor [B, T, Dkv], got {x.shape}"
            )

        batch_size, seq_len, kv_dim = x.shape

        if kv_dim != self.kv_dim:
            raise ValueError(
                f"Expected KV dimension {self.kv_dim}, got {kv_dim}"
            )

        x = x.reshape(
            batch_size,
            seq_len,
            self.num_kv_heads,
            self.head_dim,
        )

        x = x.transpose(1, 2)

        return x

    def group_query_heads(self, q:torch.Tensor)-> torch.Tensor:
        """
        Organize Query heads according to their shared KV heads.

        Input:
            [B, Hq, T, Dh]

        Output:
            [B, Hkv, G, T, Dh]

        G represents the number of Query heads per KV head.

        This is a logical reshape only. It does not modify values
        or repeat Key/Value tensors.
        """

        if q.ndim != 4:
            raise ValueError(
                f"Expected a 4D tensor [B, Hq, T, Dh], got {q.shape}"
            )

        batch_size, num_heads, seq_len, head_dim = q.shape

        if num_heads != self.num_query_heads:
            raise ValueError(
                f"Expected {self.num_query_heads} Query heads, "
                f"got {num_heads}"
            )

        if head_dim != self.head_dim:
            raise ValueError(
                f"Expected head_dim {self.head_dim}, got {head_dim}"
            )

        q =q.reshape(batch_size, 
                     self.num_kv_heads, 
                     self.num_query_groups, 
                     seq_len, 
                     head_dim)
        return q

    def merge_query_heads(self, x:torch.Tensor)->torch.Tensor:
        """
        Merge Query heads back into the hidden dimension.

        Input:
            [B, Hq, T, Dh]

        Output:
            [B, T, D]
        """

        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D tensor [B, Hq, T, Dh], got {x.shape}"
            )

        batch_size, num_heads, seq_len, head_dim = x.shape

        if num_heads != self.num_query_heads:
            raise ValueError(
                f"Expected {self.num_query_heads} Query heads, "
                f"got {num_heads}"
            )

        if head_dim != self.head_dim:
            raise ValueError(
                f"Expected head_dim {self.head_dim}, got {head_dim}"
            )

        x = x.transpose(1, 2).contiguous()
        x = x.reshape(
            batch_size,
            seq_len,
            self.hidden_dim,
        )
        return x

    def project_output(self, x:torch.Tensor)->torch.Tensor:
        """
        Merge Query heads and apply the output projection.

        This method expects the output of attention computation
        to have shape [B, Hq, T, Dh].
        """

        x = self.merge_query_heads(x)

        x = self.o_proj(x)

        return x

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = True,
        position_offset : int = 0,
    ) -> torch.Tensor:

        """
        Execute Grouped Query Attention.

        Supports:
            - Existing PyTorch attention backend.
            - Native GQA Triton FlashAttention forward backend.

        Input:
            x: [B, T, hidden_dim]

        Output:
            [B, T, hidden_dim]
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input x must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                f"Expected input [B, T, D], got {x.shape}"
            )

        if x.size(-1) != self.hidden_dim:
            raise ValueError(
                f"Expected hidden dimension {self.hidden_dim}, "
                f"got {x.size(-1)}"
            )

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = self.split_query_heads(q)
        k = self.split_kv_heads(k)
        v = self.split_kv_heads(v)

        # Generate RoPE embeddings
        cos, sin = self.rope(
            seq_len = q.shape[-2],
            device = q.device,
            dtype = q.dtype,
            position_offset = position_offset,
        )
        #Apply RoPE to Q and K
        q, k = apply_rotary_pos_emb(
            q=q,
            k=k, 
            cos=cos,
            sin=sin
        )

        # Select attention backend
        if self.attention_backend == "sdpa":
            attention_output = self.attention(
                q, k, v, is_causal=is_causal
            )
        elif self.attention_backend == "triton_flash":
            if not is_causal:
                raise ValueError(
                "Triton FlashAttention currently supports "
                "causal attention only."
            )

            if self.training:
                raise RuntimeError(
                    "Triton FlashAttention is forward-only. "
                    "Use sdpa backend during training."
                )

            if torch.is_grad_enabled():
                raise RuntimeError(
                    "Triton FlashAttention requires gradients to be "
                    "disabled. Use torch.inference_mode() or "
                    "torch.no_grad()."
                )

            attention_output = flash_attention_triton(q, k, v)

        else:
            raise RuntimeError(
                f"Invalid attention backend: {self.attention_backend}"
            )

        # Merge heads + output projection
        output = self.project_output(attention_output)
        return output