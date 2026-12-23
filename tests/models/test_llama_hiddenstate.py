
import torch

from configs.model_config import ModelConfig
from src.models.llama import Llamma


def build_model() -> Llamma:
    """Create a small LLaMA model for hidden-state tests."""
    config = ModelConfig()
    return Llamma(config=config)


def test_forward_hidden_states_shape():
    """Verify the hidden-state output dimensions."""
    model = build_model()
    input_ids = torch.randint(0, model.vocab_size, (2, 16))

    hidden_states = model.forward_hidden_states(input_ids)

    assert hidden_states.shape == (2, 16, model.hidden_size)


def test_forward_output_shape_is_unchanged():
    """Verify the existing forward method still returns logits."""
    model = build_model()
    input_ids = torch.randint(0, model.vocab_size, (2, 16))

    logits = model(input_ids)

    assert logits.shape == (2, 16, model.vocab_size)


def test_forward_matches_hidden_states_and_lm_head():
    """Verify that forward logits match logits computed from hidden states."""
    model = build_model()
    model.eval()

    input_ids = torch.randint(
        0,
        model.vocab_size,
        (2, 16),
    )

    with torch.no_grad():
        hidden_states = model.forward_hidden_states(input_ids)
        logits = model(input_ids)

        if model.tie_word_emebdding:
            expected_logits = model.lm_head(
                hidden_states,
                model.token_embedding.weight,
            )
        else:
            expected_logits = model.lm_head(hidden_states)

    assert torch.allclose(logits, expected_logits)


def test_forward_hidden_states_supports_kv_cache():
    """Verify hidden-state generation preserves the KV-cache interface."""
    model = build_model()
    model.eval()

    input_ids = torch.randint(0, model.vocab_size, (1, 8))

    with torch.no_grad():
        hidden_states, past_key_values = model(
            input_ids,
            use_cache=True,
        ) if False else model.forward_hidden_states(
            input_ids,
            use_cache=True,
        )

    assert hidden_states.shape == (1, 8, model.hidden_size)
    assert len(past_key_values) == model.num_layers

    for key, value in past_key_values:
        assert key.shape == value.shape
