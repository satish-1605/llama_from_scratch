
import torch
import math


def online_attention(q, k, v, block_size=2):
    """
    Compute causal attention using block-wise online softmax.

    Args:
        q: Query tensor [B, H, T, D].
        k: Key tensor [B, H, T, D].
        v: Value tensor [B, H, T, D].
        block_size: Number of KV tokens processed per block.

    Returns:
        Attention output [B, H, T, D].
    """
    B, H, T, D = q.shape
    scale = 1.0 / math.sqrt(D)

    outputs = []

    for i in range(0, T, block_size):
        q_block = q[:, :, i:i + block_size, :]
        rows = q_block.size(-2)

        m = torch.full(
            (B, H, rows, 1), -torch.inf,
            device=q.device, dtype=torch.float32
        )
        l = torch.zeros_like(m)
        o = torch.zeros(
            (B, H, rows, D),
            device=q.device, dtype=torch.float32
        )

        for j in range(0, i + block_size, block_size):
            k_block = k[:, :, j:j + block_size, :]
            v_block = v[:, :, j:j + block_size, :]

            scores = torch.matmul(
                q_block.float(),
                k_block.float().transpose(-2, -1)
            ) * scale

            q_pos = torch.arange(i, i + rows, device=q.device)
            k_pos = torch.arange(
                j, j + k_block.size(-2), device=q.device
            )

            mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            scores = scores.masked_fill(
                ~mask.unsqueeze(0).unsqueeze(0), -torch.inf
            )

            block_max = scores.max(dim=-1, keepdim=True).values
            new_m = torch.maximum(m, block_max)

            safe_m = torch.where(
                  torch.isfinite(new_m), new_m, torch.zeros_like(new_m)
              )
  
            alpha = torch.where(
                  torch.isfinite(m),
                  torch.exp(m - safe_m),
                  torch.zeros_like(m)
              )

            p = torch.exp(scores - safe_m)
            p = torch.where(
                torch.isfinite(scores), p, torch.zeros_like(p)
            )

            l = alpha * l + p.sum(dim=-1, keepdim=True)
            o = alpha * o + torch.matmul(p, v_block.float())

            m = new_m

        outputs.append(o / l)

    return torch.cat(outputs, dim=-2).to(q.dtype)

#---------------------------------
import torch.nn.functional as F

torch.manual_seed(42)

B, H, T, D = 1, 1, 8, 4
block_size = 2

q = torch.randn(B, H, T, D)
k = torch.randn(B, H, T, D)
v = torch.randn(B, H, T, D)

# Our online attention implementation
online_output = online_attention(q, k, v, block_size)

# Standard PyTorch causal attention
reference_output = F.scaled_dot_product_attention(q, k, v, is_causal=True)

# Numerical comparison
max_diff = (online_output - reference_output).abs().max().item()

print("Online output shape:", online_output.shape)
print("Reference output shape:", reference_output.shape)
print("Maximum absolute difference:", max_diff)

assert torch.allclose(
    online_output,
    reference_output,
    atol=1e-5,
    rtol=1e-5
)

print("Online Softmax validation PASSED")
