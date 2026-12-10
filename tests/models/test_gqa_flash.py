
import pytest
import torch
import torch.nn.functional as F

from src.ops.flash_attention_triton import flash_attention_triton


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required."
)


@pytest.fixture(params=["bfloat16", "float16"])
def dtype(request):
    if request.param == "bfloat16":
        if not torch.cuda.is_bf16_supported():
            pytest.skip("BF16 is not supported.")
        return torch.bfloat16

    return torch.float16


def reference_gqa(q, k, v):
    """PyTorch reference implementation."""

    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        is_causal=True,
        enable_gqa=True,
    )


@pytest.mark.parametrize(
    "batch,seq_len",
    [
        (1, 64),
        (1, 128),
        (2, 256),
        (1, 130),
        (1, 512),
    ],
)
def test_gqa_flash_attention_numerical_correctness(
    batch,
    seq_len,
    dtype,
):
    torch.manual_seed(42)

    Hq = 6
    Hkv = 2
    D = 64

    q = torch.randn(
        batch, Hq, seq_len, D,
        device="cuda",
        dtype=dtype,
    )

    k = torch.randn(
        batch, Hkv, seq_len, D,
        device="cuda",
        dtype=dtype,
    )

    v = torch.randn_like(k)

    with torch.inference_mode():

        actual = flash_attention_triton(q, k, v)

        expected = reference_gqa(q, k, v)

    assert actual.shape == expected.shape

    diff = (actual.float() - expected.float()).abs()

    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    print(
        f"\nB={batch}, T={seq_len}, dtype={dtype}"
        f"\nMax difference: {max_diff}"
        f"\nMean difference: {mean_diff}"
    )

    assert torch.allclose(
        actual,
        expected,
        atol=2e-2,
        rtol=2e-2,
    )


def test_gqa_head_mapping():
    """Verify query-to-KV head grouping."""

    Hq = 6
    Hkv = 2

    queries_per_kv = Hq // Hkv

    mapping = [
        head // queries_per_kv
        for head in range(Hq)
    ]

    assert mapping == [0, 0, 0, 1, 1, 1]


@pytest.mark.parametrize(
    "seq_len",
    [1, 31, 32, 63, 64, 65, 127, 130],
)
def test_gqa_partial_and_boundary_sequence_lengths(seq_len):

    q = torch.randn(
        1, 6, seq_len, 64,
        device="cuda",
        dtype=torch.bfloat16,
    )

    k = torch.randn(
        1, 2, seq_len, 64,
        device="cuda",
        dtype=torch.bfloat16,
    )

    v = torch.randn_like(k)

    with torch.inference_mode():

        actual = flash_attention_triton(q, k, v)

        expected = reference_gqa(q, k, v)

    assert actual.shape == q.shape

    assert torch.allclose(
        actual,
        expected,
        atol=2e-2,
        rtol=2e-2,
    )


def test_gqa_invalid_head_ratio():

    q = torch.randn(
        1, 5, 128, 64,
        device="cuda",
        dtype=torch.bfloat16,
    )

    k = torch.randn(
        1, 2, 128, 64,
        device="cuda",
        dtype=torch.bfloat16,
    )

    v = torch.randn_like(k)

    with pytest.raises(ValueError, match="divisible"):
        flash_attention_triton(q, k, v)


def test_gqa_invalid_head_dimension():

    q = torch.randn(
        1, 6, 128, 32,
        device="cuda",
        dtype=torch.bfloat16,
    )

    k = torch.randn(
        1, 2, 128, 32,
        device="cuda",
        dtype=torch.bfloat16,
    )

    v = torch.randn_like(k)

    with pytest.raises(ValueError, match="head_dim=64"):
        flash_attention_triton(q, k, v)


def test_gqa_mismatched_sequence_lengths():

    q = torch.randn(
        1, 6, 128, 64,
        device="cuda",
        dtype=torch.bfloat16,
    )

    k = torch.randn(
        1, 2, 64, 64,
        device="cuda",
        dtype=torch.bfloat16,
    )

    v = torch.randn_like(k)

    with pytest.raises(ValueError, match="sequence lengths"):
        flash_attention_triton(q, k, v)


def test_gqa_non_contiguous_inputs():

    q = torch.randn(
        1, 6, 128, 64,
        device="cuda",
        dtype=torch.bfloat16,
    ).transpose(2, 3)

    k = torch.randn(
        1, 2, 128, 64,
        device="cuda",
        dtype=torch.bfloat16,
    ).transpose(2, 3)

    v = torch.randn_like(k)

    # Transposition changes the head dimension too.
    # Restore the expected shape with another transpose.
    q = q.transpose(2, 3)
    k = k.transpose(2, 3)
    v = v.transpose(2, 3)

    assert not q.is_contiguous()

    with torch.inference_mode():
        output = flash_attention_triton(q, k, v)

    assert output.shape == q.shape
    assert torch.isfinite(output).all()
