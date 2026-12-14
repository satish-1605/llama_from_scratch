
import pytest
import torch

from configs.model_config import ModelConfig
from src.models.llama import Llamma


@pytest.fixture
def model():
    """Create a small LLaMA model for KV cache testing."""

    config = ModelConfig()

    # Use SDPA for CPU-compatible testing.
    config.attention_backend = "sdpa"

    model = Llamma(config)
    model.eval()

    return model


def test_cached_vs_uncached_logits(model):
    """
    Verify that cached and uncached forward passes
    produce numerically equivalent logits.
    """

    device = next(model.parameters()).device

    prompt = torch.randint(
        0,
        model.vocab_size,
        (2, 8),
        device=device,
    )

    next_token = torch.randint(
        0,
        model.vocab_size,
        (2, 1),
        device=device,
    )

    with torch.inference_mode():

        # 1. Normal full-sequence forward
        full_logits = model(prompt)

        # 2. Cached prefill
        cached_logits, past_key_values = model(
            prompt,
            use_cache=True,
        )

        torch.testing.assert_close(
            full_logits,
            cached_logits,
            rtol=1e-4,
            atol=1e-5,
        )

        # 3. Normal decoding
        full_next_logits = model(
            torch.cat([prompt, next_token], dim=1)
        )

        # 4. Incremental cached decoding
        cached_next_logits, updated_cache = model(
            next_token,
            past_key_values=past_key_values,
            use_cache=True,
        )

        torch.testing.assert_close(
            full_next_logits[:, -1, :],
            cached_next_logits[:, -1, :],
            rtol=1e-4,
            atol=1e-5,
        )

        # 5. Verify cache dimensions
        assert len(updated_cache) == model.num_layers

        for key, value in updated_cache:

            assert key.shape == value.shape

            assert key.shape == (
                2,
                model.config.num_kv_heads,
                9,
                model.config.hidden_size
                // model.config.num_attn_heads,
            )


def get_cache_length(past_key_values):
    """Return cached sequence length from the first layer."""
    assert past_key_values is not None
    assert len(past_key_values) > 0

    key, value = past_key_values[0]

    return key.shape[-2]


def test_cache_length_after_prefill(model):
    """Cache length must equal the prompt length."""

    device = next(model.parameters()).device
    prompt = torch.randint(
        0, model.vocab_size, (2, 8), device=device
    )

    model.eval()

    with torch.inference_mode():
        logits, cache = model(prompt, use_cache=True)

    assert logits.shape == (2, 8, model.vocab_size)
    assert get_cache_length(cache) == 8
    assert len(cache) == model.num_layers


def test_cache_length_increments_after_each_decode(model):
    """Cache must grow by one for every decoded token."""

    device = next(model.parameters()).device
    prompt = torch.randint(
        0, model.vocab_size, (2, 5), device=device
    )

    model.eval()

    with torch.inference_mode():
        _, cache = model(prompt, use_cache=True)

        assert get_cache_length(cache) == 5

        for expected_length in range(6, 10):
            token = torch.randint(
                0, model.vocab_size, (2, 1), device=device
            )

            _, cache = model(
                token,
                past_key_values=cache,
                use_cache=True,
            )

            assert get_cache_length(cache) == expected_length


def test_multistep_cached_vs_uncached_logits(model):
    """Cached and full-prefix logits must match at every step."""

    device = next(model.parameters()).device

    prompt = torch.randint(
        0, model.vocab_size, (2, 6), device=device
    )

    generated_tokens = torch.randint(
        0, model.vocab_size, (2, 4), device=device
    )

    model.eval()

    with torch.inference_mode():
        _, cache = model(prompt, use_cache=True)

        full_sequence = prompt

        for step in range(generated_tokens.shape[1]):
            token = generated_tokens[:, step:step + 1]

            full_sequence = torch.cat(
                [full_sequence, token], dim=1
            )

            full_logits = model(full_sequence)

            cached_logits, cache = model(
                token,
                past_key_values=cache,
                use_cache=True,
            )

            torch.testing.assert_close(
                cached_logits[:, -1, :],
                full_logits[:, -1, :],
                rtol=1e-4,
                atol=1e-5,
            )

            assert get_cache_length(cache) == full_sequence.shape[1]


def test_batch_size_greater_than_one(model):
    """Cache must preserve independent batch sequences."""

    device = next(model.parameters()).device

    prompt = torch.randint(
        0, model.vocab_size, (4, 7), device=device
    )

    model.eval()

    with torch.inference_mode():
        _, cache = model(prompt, use_cache=True)

    for key, value in cache:
        assert key.shape[0] == 4
        assert value.shape[0] == 4

        assert key.shape[1] == model.config.num_kv_heads
        assert value.shape[1] == model.config.num_kv_heads


def test_multitoken_chunk_decoding(model):
    """Cache must support decoding multiple tokens in one call."""

    device = next(model.parameters()).device

    prompt = torch.randint(
        0, model.vocab_size, (2, 5), device=device
    )

    chunk = torch.randint(
        0, model.vocab_size, (2, 3), device=device
    )

    model.eval()

    with torch.inference_mode():
        _, cache = model(prompt, use_cache=True)

        cached_logits, updated_cache = model(
            chunk,
            past_key_values=cache,
            use_cache=True,
        )

        full_sequence = torch.cat([prompt, chunk], dim=1)
        full_logits = model(full_sequence)

    assert cached_logits.shape == (2, 3, model.vocab_size)

    assert get_cache_length(updated_cache) == 8

    torch.testing.assert_close(
        cached_logits,
        full_logits[:, -3:, :],
        rtol=1e-4,
        atol=1e-5,
    )


def test_cache_disabled_preserves_existing_behavior(model):
    """Normal forward must continue returning only logits."""

    device = next(model.parameters()).device

    input_ids = torch.randint(
        0, model.vocab_size, (2, 8), device=device
    )

    model.eval()

    with torch.inference_mode():
        logits = model(input_ids)

    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (2, 8, model.vocab_size)


def test_cache_input_validation_batch_mismatch(model):
    """Reject cache created for a different batch size."""

    device = next(model.parameters()).device

    prompt = torch.randint(
        0, model.vocab_size, (2, 5), device=device
    )

    new_tokens = torch.randint(
        0, model.vocab_size, (1, 1), device=device
    )

    model.eval()

    with torch.inference_mode():
        _, cache = model(prompt, use_cache=True)

        with pytest.raises(ValueError):
            model(
                new_tokens,
                past_key_values=cache,
                use_cache=True,
            )


def test_cache_input_validation_wrong_layer_count(model):
    """Reject cache with an incorrect number of layers."""

    device = next(model.parameters()).device

    prompt = torch.randint(
        0, model.vocab_size, (2, 5), device=device
    )

    token = torch.randint(
        0, model.vocab_size, (2, 1), device=device
    )

    model.eval()

    with torch.inference_mode():
        _, cache = model(prompt, use_cache=True)

        invalid_cache = cache[:-1]

        with pytest.raises(ValueError):
            model(
                token,
                past_key_values=invalid_cache,
                use_cache=True,
            )


def test_model_context_limit_with_cache(model):
    """Reject decoding beyond the configured context length."""

    device = next(model.parameters()).device
    max_seq_len = model.max_seq_len

    prompt = torch.randint(
        0, model.vocab_size,
        (1, max_seq_len),
        device=device,
    )

    token = torch.randint(
        0, model.vocab_size, (1, 1), device=device
    )

    model.eval()

    with torch.inference_mode():
        _, cache = model(prompt, use_cache=True)

        with pytest.raises(ValueError):
            model(
                token,
                past_key_values=cache,
                use_cache=True,
            )


def test_cache_returns_independent_updated_cache(model):
    """Updating a cache must not mutate the previous cache tensors."""

    device = next(model.parameters()).device

    prompt = torch.randint(
        0, model.vocab_size, (2, 5), device=device
    )

    token = torch.randint(
        0, model.vocab_size, (2, 1), device=device
    )

    model.eval()

    with torch.inference_mode():
        _, cache = model(prompt, use_cache=True)

        old_key = cache[0][0].clone()
        old_value = cache[0][1].clone()

        _, updated_cache = model(
            token,
            past_key_values=cache,
            use_cache=True,
        )

    assert get_cache_length(cache) == 5
    assert get_cache_length(updated_cache) == 6

    torch.testing.assert_close(cache[0][0], old_key)
    torch.testing.assert_close(cache[0][1], old_value)
