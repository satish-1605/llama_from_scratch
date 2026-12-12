
import pytest
import torch

from src.generation.decoding import (
    apply_temperature,
    apply_top_k,
    apply_top_p,
    sample_next_token,
)


def test_temperature_scaling():
    logits = torch.tensor([[2.0, 4.0, 6.0]])

    output = apply_temperature(
        logits,
        temperature=2.0,
    )

    expected = torch.tensor([[1.0, 2.0, 3.0]])

    assert torch.allclose(output, expected)


def test_temperature_must_be_positive():
    logits = torch.randn(2, 10)

    with pytest.raises(ValueError):
        apply_temperature(logits, temperature=0.0)


def test_top_k_retains_only_k_logits():
    logits = torch.tensor([[1.0, 5.0, 3.0, 2.0]])

    output = apply_top_k(
        logits,
        top_k=2,
    )

    assert torch.isfinite(output).sum().item() == 2

    assert torch.isneginf(output[0, 0])
    assert torch.isneginf(output[0, 3])


def test_top_k_larger_than_vocab():
    logits = torch.tensor([[1.0, 2.0, 3.0]])

    output = apply_top_k(
        logits,
        top_k=10,
    )

    assert torch.isfinite(output).all()


def test_top_k_must_be_positive():
    logits = torch.randn(2, 10)

    with pytest.raises(ValueError):
        apply_top_k(logits, top_k=0)


def test_top_p_one_keeps_all_logits():
    logits = torch.tensor([[1.0, 2.0, 3.0]])

    output = apply_top_p(
        logits,
        top_p=1.0,
    )

    assert torch.equal(output, logits)


def test_top_p_retains_at_least_one_token():
    logits = torch.tensor([[10.0, 2.0, 1.0, 0.0]])

    output = apply_top_p(
        logits,
        top_p=0.5,
    )

    assert torch.isfinite(output).sum().item() >= 1


def test_top_p_invalid_value():
    logits = torch.randn(2, 10)

    with pytest.raises(ValueError):
        apply_top_p(logits, top_p=0.0)


def test_greedy_decoding():
    logits = torch.tensor(
        [
            [1.0, 5.0, 2.0],
            [8.0, 3.0, 1.0],
        ]
    )

    output = sample_next_token(
        logits,
        do_sample=False,
    )

    expected = torch.tensor([[1], [0]])

    assert torch.equal(output, expected)


def test_sampling_is_reproducible():
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    generator_1 = torch.Generator().manual_seed(42)
    generator_2 = torch.Generator().manual_seed(42)

    output_1 = sample_next_token(
        logits,
        do_sample=True,
        temperature=0.8,
        generator=generator_1,
    )

    output_2 = sample_next_token(
        logits,
        do_sample=True,
        temperature=0.8,
        generator=generator_2,
    )

    assert torch.equal(output_1, output_2)


def test_sampling_output_shape():
    logits = torch.randn(4, 100)

    output = sample_next_token(
        logits,
        do_sample=True,
        top_k=10,
    )

    assert output.shape == (4, 1)


def test_logits_must_be_two_dimensional():
    logits = torch.randn(2, 3, 4)

    with pytest.raises(ValueError):
        sample_next_token(logits)
