
import pytest
import torch

from src.models.gqa import GroupedQueryAttention

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for this test"
)

@pytest.fixture
def gqa_modules():

    common = dict(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
        dropout=0.1,
    )

    sdpa = GroupedQueryAttention(
        **common,
        attention_backend="sdpa",
    ).cuda()

    triton = GroupedQueryAttention(
        **common,
        attention_backend="triton_flash",
    ).cuda()

    triton.load_state_dict(sdpa.state_dict())

    return sdpa, triton

@cuda_required
def test_gqa_sdpa_forward_backward(gqa_modules):

    sdpa, _ = gqa_modules

    sdpa.train()

    x = torch.randn(
        2, 128, 384,
        device="cuda",
        requires_grad=True,
    )

    output = sdpa(x)

    assert output.shape == x.shape

    loss = output.float().square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

@cuda_required
def test_gqa_triton_inference(gqa_modules):

    _, triton = gqa_modules

    triton.eval()

    x = torch.randn(
        2, 128, 384,
        device="cuda",
        dtype=torch.bfloat16,
    )

    triton = triton.to(dtype=torch.bfloat16)

    with torch.inference_mode():
        output = triton(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()

@cuda_required
def test_gqa_triton_rejects_training(gqa_modules):

    _, triton = gqa_modules

    triton.train()

    x = torch.randn(
        2, 128, 384,
        device="cuda",
    )

    with torch.inference_mode():

        with pytest.raises(RuntimeError, match="forward-only"):
            triton(x)

@cuda_required
def test_gqa_triton_requires_inference_mode(gqa_modules):

    _, triton = gqa_modules

    triton.eval()

    x = torch.randn(
        2, 128, 384,
        device="cuda",
        dtype=torch.bfloat16,
    )

    with pytest.raises(RuntimeError, match="gradients"):

        triton(x)
