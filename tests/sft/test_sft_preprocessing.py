import pytest
from src.data.sft_preprocessing import preprocess_sft_example

"""Shared fixtures for SFT tests."""

import pytest

from src.tokenizer.hf_tokenizer import HFTokenizer


@pytest.fixture(scope="session")
def tokenizer():
    """Load the real TinyLlama tokenizer once per test session."""

    return HFTokenizer(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )


def test_multiple_assistant_turns_are_supervised(tokenizer):
    """Test that every assistant response and EOS is supervised."""

    messages = [
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a language."},
        {"role": "user", "content": "What is its use?"},
        {"role": "assistant", "content": "It is used for programming."},
    ]

    result = preprocess_sft_example(
        messages=messages,
        tokenizer=tokenizer,
    )

    labels = result["labels"]
    input_ids = result["input_ids"]

    assert len(labels) == len(input_ids)

    # Both assistant EOS tokens must be supervised.
    eos_positions = [
        i for i, token_id in enumerate(input_ids)
        if token_id == tokenizer.tokenizer.eos_token_id
    ]

    supervised_eos_positions = [
        i for i, label in enumerate(labels)
        if label == tokenizer.tokenizer.eos_token_id
    ]

    assert len(eos_positions) == 4
    assert len(supervised_eos_positions) == 2

    # Every supervised label must match its input token.
    for token_id, label in zip(input_ids, labels):
        if label != -100:
            assert token_id == label


def test_system_user_assistant_masking(tokenizer):
    """Test system and user messages are ignored."""

    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Explain Python."},
        {"role": "assistant", "content": "Python is a language."},
    ]

    result = preprocess_sft_example(
        messages=messages,
        tokenizer=tokenizer,
    )

    assert result["input_ids"]
    assert len(result["input_ids"]) == len(result["labels"])

    assert sum(
        label != -100 for label in result["labels"]
    ) > 0


def test_conversation_without_assistant_raises_error(tokenizer):
    """Test conversations without assistant responses are rejected."""

    messages = [
        {"role": "user", "content": "Hello."},
    ]

    with pytest.raises(ValueError, match="no assistant response"):
        preprocess_sft_example(
            messages=messages,
            tokenizer=tokenizer,
        )
