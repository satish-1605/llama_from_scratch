
"""Tests for completion-only sequence log-probability computation."""

import pytest
import torch
import torch.nn.functional as F

from src.dpo.log_probs import compute_sequence_log_probs


def test_computes_completion_log_probs_with_causal_shift():
    """Only response targets should be scored after causal shifting."""
    torch.manual_seed(42)

    logits = torch.randn(1, 4, 8)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    response_mask = torch.tensor([[0, 0, 1, 1]])

    sequence_log_probs, token_log_probs = compute_sequence_log_probs(
        logits=logits,
        input_ids=input_ids,
        response_mask=response_mask,
    )

    expected = F.log_softmax(logits[:, 1:3, :].float(), dim=-1).gather(
        -1,
        input_ids[:, 2:4].unsqueeze(-1),
    ).squeeze(-1)

    assert sequence_log_probs.shape == (1,)
    assert token_log_probs.shape == (1, 3)
    assert torch.allclose(token_log_probs[:, :1], torch.zeros(1, 1))
    assert torch.allclose(token_log_probs[:, 1:], expected)
    assert torch.allclose(sequence_log_probs, expected.sum(dim=-1))


def test_excludes_padding_but_includes_eos():
    """An EOS token must be scored even when its ID is also used for padding."""
    torch.manual_seed(42)

    # Token ID 0 represents EOS here; the final 0 is padding.
    logits = torch.randn(1, 4, 6)
    input_ids = torch.tensor([[2, 3, 0, 0]])

    response_mask = torch.tensor([[0, 1, 1, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0]])

    sequence_log_probs, token_log_probs = compute_sequence_log_probs(
        logits=logits,
        input_ids=input_ids,
        response_mask=response_mask,
        attention_mask=attention_mask,
    )

    expected = F.log_softmax(logits[:, 0:2, :].float(), dim=-1).gather(
        -1,
        input_ids[:, 1:3].unsqueeze(-1),
    ).squeeze(-1)

    assert torch.allclose(token_log_probs[:, :2], expected)
    assert token_log_probs[0, 2].item() == 0.0
    assert torch.allclose(sequence_log_probs, expected.sum(dim=-1))


def test_supports_variable_response_lengths_in_batch():
    """Each batch item should sum only its own valid response tokens."""
    torch.manual_seed(42)

    logits = torch.randn(2, 5, 10)
    input_ids = torch.tensor([
        [1, 2, 3, 4, 0],
        [5, 6, 7, 0, 0],
    ])

    response_mask = torch.tensor([
        [0, 0, 1, 1, 0],
        [0, 1, 1, 0, 0],
    ])

    attention_mask = torch.tensor([
        [1, 1, 1, 1, 0],
        [1, 1, 1, 0, 0],
    ])

    sequence_log_probs, token_log_probs = compute_sequence_log_probs(
        logits=logits,
        input_ids=input_ids,
        response_mask=response_mask,
        attention_mask=attention_mask,
    )

    assert sequence_log_probs.shape == (2,)
    assert token_log_probs.shape == (2, 4)
    assert torch.allclose(
        sequence_log_probs,
        token_log_probs.sum(dim=-1),
    )
    assert token_log_probs[0, 3].item() == 0.0
    assert token_log_probs[1, 2:].eq(0).all()


def test_gradients_flow_through_policy_logits():
    """The function must preserve gradients for policy-model training."""
    logits = torch.randn(1, 4, 8, requires_grad=True)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    response_mask = torch.tensor([[0, 0, 1, 1]])

    sequence_log_probs, _ = compute_sequence_log_probs(
        logits=logits,
        input_ids=input_ids,
        response_mask=response_mask,
    )

    (-sequence_log_probs.mean()).backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum().item() > 0


def test_raises_when_response_mask_has_no_valid_targets():
    """A sequence without any response target should be rejected."""
    logits = torch.randn(1, 3, 8)
    input_ids = torch.tensor([[1, 2, 3]])
    response_mask = torch.zeros(1, 3, dtype=torch.long)

    with pytest.raises(ValueError, match="at least one valid response token"):
        compute_sequence_log_probs(
            logits=logits,
            input_ids=input_ids,
            response_mask=response_mask,
        )


def test_raises_when_response_token_is_marked_as_padding():
    """Response positions cannot overlap with padding positions."""
    logits = torch.randn(1, 3, 8)
    input_ids = torch.tensor([[1, 2, 3]])
    response_mask = torch.tensor([[0, 1, 0]])
    attention_mask = torch.tensor([[1, 0, 0]])

    with pytest.raises(ValueError, match="cannot be marked as padding"):
        compute_sequence_log_probs(
            logits=logits,
            input_ids=input_ids,
            response_mask=response_mask,
            attention_mask=attention_mask,
        )
