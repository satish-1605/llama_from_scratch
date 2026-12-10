
"""
Native GQA FlashAttention forward implementation using Triton.

Supports:
    - Grouped Query Attention
    - Causal self-attention
    - Online Softmax
    - FP16 and BF16
    - Head dimension 64

Forward-only educational implementation.
Custom backward is not implemented.
"""

import math
import torch
import triton
import triton.language as tl

from loguru import logger

@triton.jit
def _gqa_flash_attention_kernel(
    Q, 
    K, 
    V, 
    O, 
    T: tl.constexpr, 
    D: tl.constexpr, 
    H_Q: tl.constexpr,
    H_KV: tl.constexpr, 
    SCALE : tl.constexpr,
    BLOCK_M : tl.constexpr, 
    BLOCK_N : tl.constexpr, 
    BLOCK_D : tl.constexpr
    ):

    """
    One program processes one query tile for one query head.
    The corresponding KV head is selected without repetition.
    """
    #A One program per query tile
    q_block_idx = tl.program_id(0)  
    bh_q = tl.program_id(1)

    # Decode batch and query-head indices
    batch_idx = bh_q // H_Q
    query_head_idx = bh_q % H_Q

    queries_per_kv_head = H_Q // H_KV
    kv_head_idx = query_head_idx // queries_per_kv_head

    # query pos and feature dim
    q_pos = (q_block_idx * BLOCK_M + tl.arange(0, BLOCK_M))
    d = tl.arange(0, BLOCK_D)

    # Independent Q and KV memory offsets
    q_base =  (
        (batch_idx * H_Q + query_head_idx)
        * T * D
    )

    kv_base = (
        (batch_idx * H_KV + kv_head_idx)
        * T * D
    )

    #load query tile: each triton program will process 1 query block and 1 batch head combination
    #loading tiles from HBM memory
    q = tl.load(
        Q + q_base + q_pos[:, None] * D + d[None, :],
        mask = (q_pos[:, None] < T) & (d[None, :] < D),
        other = 0.0,
    )

    # Online Softmax initialization
    m_i = tl.full((BLOCK_M), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    # Iterate over KV blocks up to the current query block
    for kv_block_idx in range(0, q_block_idx+1):
        k_pos = (kv_block_idx * BLOCK_N + tl.arange(0, BLOCK_N))

        # Load K and V from the corresponding KV head 
        k = tl.load(
            K + kv_base + k_pos[:, None] * D + d[None, :],
            mask = (k_pos[:, None] < T) & (d[None, :] < D),
            other = 0.0
        )

        v = tl.load(
            V + kv_base + k_pos[:, None] * D + d[None,:],
            mask = (k_pos[:, None] < T) & (d[None, :] < D),
            other= 0.0
        )

        # Compute attention scores
        scores = tl.dot(q, tl.trans(k)) * SCALE

        #causal mask
        valid_mask = (
            (q_pos[:, None] < T)
            & (k_pos[None, :] < T)
            & (k_pos[None, :] <= q_pos[:, None])
        )

        scores = tl.where(
            valid_mask,
            scores,
            -float("inf")
        )

        # Update running maximum
        block_max = tl.max(scores, axis = 1)
        new_m = tl.maximum(m_i, block_max)

        safe_m = tl.where(
            tl.is_finite(new_m),
            new_m,
            0.0
        )

        # Rescale previous accumulators
        alpha = tl.where(
            tl.is_finite(m_i),
            tl.exp2((m_i - safe_m) * 1.4426950408889634),
            0.0,
           )

        # Current block probabilities
        p = tl.where(
            valid_mask,
            tl.exp2(
                (scores - safe_m[:, None]) * 1.4426950408889634
            ),
            0.0,
        )

        # Update normalization
        l_i = (
            alpha * l_i + tl.sum(p, axis = 1)
        )

        # Update output accumulator
        acc = (
            acc * alpha[:, None] + tl.dot(p.to(v.dtype.element_ty),
            v,
            )
        )

        m_i = new_m 

    #final normalisation
    output = acc / tl.maximum(l_i[:, None], 1.0e-20)

    #store output 
    tl.store(
        O + q_base + q_pos[:, None] * D + d[None, :],
        output,
        mask = (q_pos[:, None] < T) & (d[None, :] < D),
    )

def flash_attention_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_m: int = 64,
    block_n: int = 64,
)-> torch.Tensor:
    """
    Native GQA causal FlashAttention forward pass.

    Args:
        q: [B, Hq, T, D]
        k: [B, Hkv, T, D]
        v: [B, Hkv, T, D]

    Returns:
        Attention output [B, Hq, T, D].

    Note:
        No custom backward implementation.
    """
    tensors = {"q": q, "k": k, "v": v}

    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")

        if tensor.ndim != 4:
            raise ValueError(
                f"{name} must have shape [B, H, T, D]."
            )

        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor.")

    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError("Q, K and V must have the same dtype.")

    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Only FP16 and BF16 are supported.")

    B, H_Q, T, D = q.shape
    B_K, H_KV, T_K, D_K = k.shape
    B_V, H_V, T_V, D_V = v.shape

    if B != B_K or B != B_V:
        raise ValueError("Q, K and V batch sizes must match.")

    if H_KV != H_V:
        raise ValueError("K and V must have the same head count.")

    if T != T_K or T != T_V:
        raise ValueError("Q, K and V sequence lengths must match.")

    if D != D_K or D != D_V:
        raise ValueError("Q, K and V head dimensions must match.")

    if H_Q % H_KV != 0:
        raise ValueError(
            "Query heads must be divisible by KV heads."
        )

    if D != 64:
        raise ValueError("Initial implementation supports head_dim=64.")

    if T <= 0 or H_KV <= 0:
        raise ValueError("Sequence length and KV heads must be positive.")

    if block_m != block_n or block_m not in (32, 64):
        raise ValueError("Use matching block sizes of 32 or 64.")

    if not (q.device == k.device == v.device):
        raise ValueError("Q, K and V must be on the same device.")

    # Kernel expects contiguous [B, H, T, D] layout.
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    output = torch.empty_like(q)

    grid = (
        triton.cdiv(T, block_m),
        B * H_Q,
    )

    _gqa_flash_attention_kernel[grid](
        q, 
        k, 
        v, 
        output, 
        T, 
        D, 
        H_Q,
        H_KV,
        1.0/math.sqrt(D),
        block_m, 
        block_n, 
        triton.next_power_of_2(D),
        num_warps = 4)

    logger.debug(
        "Native GQA FlashAttention executed | "
        "Q={} | K={} | V={} | output={}",
        tuple(q.shape),
        tuple(k.shape),
        tuple(v.shape),
        tuple(output.shape),
    )

    return output