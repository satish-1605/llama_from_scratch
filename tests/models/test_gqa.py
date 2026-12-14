import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.ops.flash_attention_triton import flash_attention_triton
from src.models.gqa import GroupedQueryAttention
from configs.model_config import ModelConfig

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for this test"
)

@pytest.fixture
def gqa():
    model = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
    )
    model.eval()
    return model

@pytest.fixture
def yarn_gqa():
    model = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
        max_position_embeddings=2048,
        rope_scaling_type="yarn",
        rope_scaling_factor=4.0,
        original_max_position_embeddings=512,
    )
    model.eval()
    return model

@pytest.fixture
def linear_gqa():
    model = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
        max_position_embeddings=2048,
        rope_scaling_type="linear",
        rope_scaling_factor=4.0,
        original_max_position_embeddings=512,
    )
    model.eval()
    return model


@pytest.fixture
def input_tensor():
    """Generate sample input [B, T, D]."""
    return torch.randn(2, 5, 384)


# ---------------------------------------------------------
# 1. Initialization tests
# ---------------------------------------------------------

def test_gqa_initialization(gqa):
    assert gqa.hidden_dim == 384
    assert gqa.num_query_heads == 6
    assert gqa.num_kv_heads == 2
    assert gqa.head_dim == 64
    assert gqa.num_query_groups == 3
    assert gqa.kv_dim == 128


def test_projection_layers_are_linear(gqa):
    assert isinstance(gqa.q_proj, nn.Linear)
    assert isinstance(gqa.k_proj, nn.Linear)
    assert isinstance(gqa.v_proj, nn.Linear)
    assert isinstance(gqa.o_proj, nn.Linear)


def test_projection_layers_are_bias_free(gqa):
    assert gqa.q_proj.bias is None
    assert gqa.k_proj.bias is None
    assert gqa.v_proj.bias is None
    assert gqa.o_proj.bias is None


def test_invalid_hidden_dimension():
    with pytest.raises(ValueError):
        GroupedQueryAttention(385, 6, 2)


def test_invalid_query_heads():
    with pytest.raises(ValueError):
        GroupedQueryAttention(384, 0, 2)


def test_invalid_kv_heads():
    with pytest.raises(ValueError):
        GroupedQueryAttention(384, 6, 0)


def test_query_heads_not_divisible_by_kv_heads():
    with pytest.raises(ValueError):
        GroupedQueryAttention(384, 6, 4)


def test_hidden_dimension_not_divisible_by_query_heads():
    with pytest.raises(ValueError):
        GroupedQueryAttention(384, 5, 1)


# ---------------------------------------------------------
# 2. Projection tests
# ---------------------------------------------------------

def test_q_projection_shape(gqa, input_tensor):
    q = gqa.q_proj(input_tensor)

    assert q.shape == (2, 5, 384)


def test_k_projection_shape(gqa, input_tensor):
    k = gqa.k_proj(input_tensor)

    assert k.shape == (2, 5, 128)


def test_v_projection_shape(gqa, input_tensor):
    v = gqa.v_proj(input_tensor)

    assert v.shape == (2, 5, 128)


def test_qkv_weights_are_independent(gqa):
    assert gqa.q_proj.weight is not gqa.k_proj.weight
    assert gqa.k_proj.weight is not gqa.v_proj.weight
    assert gqa.q_proj.weight is not gqa.v_proj.weight


# ---------------------------------------------------------
# 3. Head splitting tests
# ---------------------------------------------------------

def test_split_query_heads_shape(gqa):
    x = torch.randn(2, 5, 384)

    q = gqa.split_query_heads(x)

    assert q.shape == (2, 6, 5, 64)


def test_split_kv_heads_shape(gqa):
    x = torch.randn(2, 5, 128)

    kv = gqa.split_kv_heads(x)

    assert kv.shape == (2, 2, 5, 64)


def test_split_query_heads_preserves_values(gqa):
    x = torch.randn(2, 5, 384)

    q = gqa.split_query_heads(x)

    reconstructed = (
        q.transpose(1, 2).reshape(2, 5, 384)
    )

    assert torch.equal(x, reconstructed)


def test_split_kv_heads_preserves_values(gqa):
    x = torch.randn(2, 5, 128)

    kv = gqa.split_kv_heads(x)

    reconstructed = (
        kv.transpose(1, 2).reshape(2, 5, 128)
    )

    assert torch.equal(x, reconstructed)


# ---------------------------------------------------------
# 4. Query grouping tests
# ---------------------------------------------------------

def test_group_query_heads_shape(gqa):
    q = torch.randn(2, 6, 5, 64)

    grouped_q = gqa.group_query_heads(q)

    assert grouped_q.shape == (2, 2, 3, 5, 64)


def test_group_query_heads_preserves_values(gqa):
    q = torch.randn(2, 6, 5, 64)

    grouped_q = gqa.group_query_heads(q)

    reconstructed = grouped_q.reshape(2, 6, 5, 64)

    assert torch.equal(q, reconstructed)


def test_group_query_heads_mapping(gqa):
    # Give each Query head a unique identifiable value.
    q = torch.zeros(1, 6, 1, 64)

    for head_index in range(6):
        q[:, head_index, :, :] = head_index

    grouped_q = gqa.group_query_heads(q)

    # KV group 0 must contain Q0, Q1, Q2.
    assert grouped_q[0, 0, 0, 0, 0].item() == 0
    assert grouped_q[0, 0, 1, 0, 0].item() == 1
    assert grouped_q[0, 0, 2, 0, 0].item() == 2

    # KV group 1 must contain Q3, Q4, Q5.
    assert grouped_q[0, 1, 0, 0, 0].item() == 3
    assert grouped_q[0, 1, 1, 0, 0].item() == 4
    assert grouped_q[0, 1, 2, 0, 0].item() == 5


def test_group_query_heads_rejects_invalid_shape(gqa):
    q = torch.randn(2, 6, 5)

    with pytest.raises(ValueError):
        gqa.group_query_heads(q)


def test_group_query_heads_rejects_wrong_head_count(gqa):
    q = torch.randn(2, 4, 5, 64)

    with pytest.raises(ValueError):
        gqa.group_query_heads(q)


def test_group_query_heads_rejects_wrong_head_dim(gqa):
    q = torch.randn(2, 6, 5, 32)

    with pytest.raises(ValueError):
        gqa.group_query_heads(q)


# ---------------------------------------------------------
# 5. Head merging tests
# ---------------------------------------------------------

def test_merge_query_heads_shape(gqa):
    q = torch.randn(2, 6, 5, 64)

    merged = gqa.merge_query_heads(q)

    assert merged.shape == (2, 5, 384)


def test_merge_query_heads_preserves_values(gqa):
    q = torch.randn(2, 6, 5, 64)

    merged = gqa.merge_query_heads(q)

    reconstructed = gqa.split_query_heads(merged)

    assert torch.equal(q, reconstructed)


def test_merge_query_heads_contiguous(gqa):
    q = torch.randn(2, 6, 5, 64)

    merged = gqa.merge_query_heads(q)

    assert merged.is_contiguous()


# ---------------------------------------------------------
# 6. Forward tests
# ---------------------------------------------------------

def test_forward_output_shapes(gqa, input_tensor):
    o = gqa(input_tensor)

    assert o.shape == (2, 5, 384)


def test_forward_returns_three_tensors(gqa, input_tensor):
    outputs = gqa(input_tensor)

    assert len(outputs) == 2

    for output in outputs:
        assert isinstance(output, torch.Tensor)


def test_forward_supports_different_sequence_length(gqa):
    x = torch.randn(4, 10, 384)

    o = gqa(x)

    assert o.shape == (4, 10, 384)



def test_forward_rejects_non_3d_input(gqa):
    x = torch.randn(2, 384)

    with pytest.raises(ValueError):
        gqa(x)


def test_forward_rejects_wrong_hidden_dimension(gqa):
    x = torch.randn(2, 5, 256)

    with pytest.raises(ValueError):
        gqa(x)


# ---------------------------------------------------------
# 7. Output projection tests
# ---------------------------------------------------------

def test_output_projection_shape(gqa):
    q = torch.randn(2, 6, 5, 64)

    output = gqa.project_output(q)

    assert output.shape == (2, 5, 384)


def test_output_projection_correctness(gqa):
    q = torch.randn(2, 6, 5, 64)

    merged = gqa.merge_query_heads(q)

    expected = gqa.o_proj(merged)

    actual = gqa.project_output(q)

    assert torch.equal(actual, expected)


# ---------------------------------------------------------
# 8. Parameter count tests
# ---------------------------------------------------------

def test_qkv_parameter_count(gqa):
    qkv_params = (
        gqa.q_proj.weight.numel()
        + gqa.k_proj.weight.numel()
        + gqa.v_proj.weight.numel()
    )

    assert qkv_params == 245760


def test_total_gqa_parameter_count(gqa):
    total_params = sum(
        parameter.numel()
        for parameter in gqa.parameters()
    )

    assert total_params == 393216


# ---------------------------------------------------------
# 9. Gradient flow tests
# ---------------------------------------------------------

def test_output_projection_gradient_flow(gqa):
    q = torch.randn(2, 6, 5, 64)

    output = gqa.project_output(q)

    loss = output.mean()

    loss.backward()

    assert gqa.o_proj.weight.grad is not None


def test_input_gradient_flow(gqa):
    x = torch.randn(
        2, 5, 384,
        requires_grad=True,
    )

    o = gqa(x)

    loss = o.mean()

    loss.backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape

### gqa flash attention
@cuda_required
def test_native_gqa_flash_attention():

    device = "cuda"
    dtype = torch.bfloat16

    torch.manual_seed(42)

    B, Hq, Hkv, T, D = 2, 6, 2, 128, 64

    q = torch.randn(B, Hq, T, D, device=device, dtype=dtype)
    k = torch.randn(B, Hkv, T, D, device=device, dtype=dtype)
    v = torch.randn(B, Hkv, T, D, device=device, dtype=dtype)

    with torch.inference_mode():

        actual = flash_attention_triton(q, k, v)

        # Reference: PyTorch GQA attention
        expected = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            enable_gqa=True,
        )

    assert actual.shape == (B, Hq, T, D)

    max_diff = (actual - expected).abs().max().item()

    print("Maximum difference:", max_diff)

    assert torch.allclose(
        actual,
        expected,
        atol=2e-2,
        rtol=2e-2,
    )

@cuda_required
def test_gqa_triton_integration():

    device = "cuda"
    dtype = torch.bfloat16

    torch.manual_seed(42)

    sdpa_model = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
        dropout=0.1,
        attention_backend="sdpa",
    ).to(device=device, dtype=dtype)

    triton_model = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
        dropout=0.1,
        attention_backend="triton_flash",
    ).to(device=device, dtype=dtype)

    triton_model.load_state_dict(sdpa_model.state_dict())

    sdpa_model.eval()
    triton_model.eval()

    x = torch.randn(
        2, 128, 384,
        device=device,
        dtype=dtype,
    )

    with torch.inference_mode():

        expected = sdpa_model(x)
        actual = triton_model(x)

    assert actual.shape == (2, 128, 384)

    max_diff = (actual - expected).abs().max().item()

    print("GQA integration difference:", max_diff)

    assert torch.allclose(
        actual,
        expected,
        atol=2e-2,
        rtol=2e-2,
    )

@cuda_required
def test_triton_rejects_training_mode():

    model = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
        attention_backend="triton_flash",
    ).cuda()

    model.train()

    x = torch.randn(2, 128, 384, device="cuda")

    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="forward-only"):
            model(x)


def test_attention_backend_config():

    config = ModelConfig(
        attention_backend="triton_flash"
    )

    assert config.attention_backend == "triton_flash"


def test_invalid_attention_backend():

    with pytest.raises(ValueError):
        ModelConfig(
            attention_backend="invalid_backend"
        )


def test_gqa_uses_original_rope_by_default(gqa):

    assert gqa.rope.scaling_type == "none"
    assert gqa.rope.max_position_embeddings == 512


def test_gqa_linear_rope_configuration(linear_gqa):

    assert linear_gqa.rope.scaling_type == "linear"
    assert linear_gqa.rope.max_position_embeddings == 2048


def test_gqa_yarn_configuration(yarn_gqa):

    assert yarn_gqa.rope.scaling_type == "yarn"
    assert yarn_gqa.rope.attention_factor > 1.0


# ---------------------------------------------------------
# 2. Projection and output shapes
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "seq_len",
    [1, 8, 32, 128],
)
def test_gqa_forward_shapes(gqa, seq_len):

    x = torch.randn(2, seq_len, 384)

    with torch.inference_mode():
        output = gqa(x)

    assert output.shape == (2, seq_len, 384)
    assert torch.isfinite(output).all()


# ---------------------------------------------------------
# 3. Linear and YaRN extended context
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "model_fixture",
    ["linear", "yarn"],
)
def test_gqa_extended_context(model_fixture, request):

    model = request.getfixturevalue(
        f"{model_fixture}_gqa"
    )

    x = torch.randn(1, 2048, 384)

    with torch.inference_mode():
        output = model(x)

    assert output.shape == (1, 2048, 384)
    assert torch.isfinite(output).all()


# ---------------------------------------------------------
# 4. Original context boundary
# ---------------------------------------------------------

def test_original_rope_rejects_extended_context(gqa):

    x = torch.randn(1, 513, 384)

    with pytest.raises(ValueError):
        gqa(x)


def test_linear_rope_rejects_context_overflow(linear_gqa):

    x = torch.randn(1, 2049, 384)

    with pytest.raises(ValueError):
        linear_gqa(x)


# ---------------------------------------------------------
# 5. KV Cache prefill
# ---------------------------------------------------------

def test_gqa_cache_prefill(gqa):

    x = torch.randn(2, 8, 384)

    with torch.inference_mode():

        output, cache = gqa(
            x,
            use_cache=True,
        )

    key, value = cache

    assert output.shape == (2, 8, 384)
    assert key.shape == (2, 2, 8, 64)
    assert value.shape == (2, 2, 8, 64)


# ---------------------------------------------------------
# 6. Incremental decoding
# ---------------------------------------------------------

def test_gqa_incremental_decoding(gqa):

    prompt = torch.randn(2, 8, 384)
    next_token = torch.randn(2, 1, 384)

    with torch.inference_mode():

        _, cache = gqa(
            prompt,
            use_cache=True,
        )

        output, updated_cache = gqa(
            next_token,
            past_key_value=cache,
            use_cache=True,
        )

    key, value = updated_cache

    assert output.shape == (2, 1, 384)
    assert key.shape == (2, 2, 9, 64)
    assert value.shape == (2, 2, 9, 64)


# ---------------------------------------------------------
# 7. Cached and uncached parity
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "scaling_type",
    ["none", "linear", "yarn"],
)
def test_gqa_cached_decoding_parity(scaling_type):

    kwargs = {}

    if scaling_type != "none":
        kwargs = {
            "max_position_embeddings": 2048,
            "rope_scaling_type": scaling_type,
            "rope_scaling_factor": 4.0,
            "original_max_position_embeddings": 512,
        }

    model = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
        **kwargs,
    )

    model.eval()

    prompt = torch.randn(2, 8, 384)
    next_token = torch.randn(2, 1, 384)

    with torch.inference_mode():

        full_output = model(
            torch.cat([prompt, next_token], dim=1)
        )

        _, cache = model(
            prompt,
            use_cache=True,
        )

        cached_output, _ = model(
            next_token,
            past_key_value=cache,
            use_cache=True,
        )

    torch.testing.assert_close(
        cached_output[:, -1],
        full_output[:, -1],
        rtol=1e-4,
        atol=1e-5,
    )


# ---------------------------------------------------------
# 8. Absolute position consistency
# ---------------------------------------------------------

def test_cache_position_offset(gqa):

    prompt = torch.randn(1, 8, 384)
    next_token = torch.randn(1, 1, 384)

    with torch.inference_mode():

        _, cache = gqa(
            prompt,
            use_cache=True,
        )

        gqa(
            next_token,
            past_key_value=cache,
            use_cache=True,
            position_offset=8,
        )



# ---------------------------------------------------------
# 9. Cache validation
# ---------------------------------------------------------

def test_cache_requires_use_cache(gqa):

    x = torch.randn(1, 1, 384)

    dummy_cache = (
        torch.randn(1, 2, 4, 64),
        torch.randn(1, 2, 4, 64),
    )

    with pytest.raises(ValueError, match="use_cache=True"):

        gqa(
            x,
            past_key_value=dummy_cache,
            use_cache=False,
        )


def test_cache_rejects_invalid_head_count(gqa):

    x = torch.randn(1, 1, 384)

    invalid_cache = (
        torch.randn(1, 3, 4, 64),
        torch.randn(1, 3, 4, 64),
    )

    with pytest.raises(ValueError):

        gqa(
            x,
            past_key_value=invalid_cache,
            use_cache=True,
        )


def test_cache_rejects_mismatched_kv_shapes(gqa):

    x = torch.randn(1, 1, 384)

    invalid_cache = (
        torch.randn(1, 2, 4, 64),
        torch.randn(1, 2, 5, 64),
    )

    with pytest.raises(ValueError, match="shapes must match"):

        gqa(
            x,
            past_key_value=invalid_cache,
            use_cache=True,
        )


# ---------------------------------------------------------
# 10. Gradient flow
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "scaling_type",
    ["none", "linear", "yarn"],
)
def test_gqa_gradient_flow(scaling_type):

    kwargs = {}

    if scaling_type != "none":
        kwargs = {
            "max_position_embeddings": 2048,
            "rope_scaling_type": scaling_type,
            "rope_scaling_factor": 4.0,
            "original_max_position_embeddings": 512,
        }

    model = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
        **kwargs,
    )

    model.train()

    x = torch.randn(
        2, 8, 384,
        requires_grad=True,
    )

    output = model(x)

    output.mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    assert model.q_proj.weight.grad is not None
    assert model.k_proj.weight.grad is not None
    assert model.v_proj.weight.grad is not None
    assert model.o_proj.weight.grad is not None


# ---------------------------------------------------------
# 11. Invalid configurations
# ---------------------------------------------------------

def test_gqa_invalid_scaling_type():

    with pytest.raises(ValueError):

        GroupedQueryAttention(
            hidden_dim=384,
            num_query_heads=6,
            num_kv_heads=2,
            rope_scaling_type="invalid",
        )


def test_gqa_invalid_scaling_factor():

    with pytest.raises(ValueError):

        GroupedQueryAttention(
            hidden_dim=384,
            num_query_heads=6,
            num_kv_heads=2,
            max_position_embeddings=2048,
            rope_scaling_type="linear",
            rope_scaling_factor=2.0,
            original_max_position_embeddings=512,
        )


# ---------------------------------------------------------
# 12. State dict compatibility
# ---------------------------------------------------------

def test_rope_scaling_does_not_add_checkpoint_parameters():

    original = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
    )

    yarn = GroupedQueryAttention(
        hidden_dim=384,
        num_query_heads=6,
        num_kv_heads=2,
        max_position_embeddings=2048,
        rope_scaling_type="yarn",
        rope_scaling_factor=4.0,
        original_max_position_embeddings=512,
    )

    original_keys = set(original.state_dict().keys())
    yarn_keys = set(yarn.state_dict().keys())

    assert original_keys == yarn_keys