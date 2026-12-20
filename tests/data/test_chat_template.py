
"""Unit tests for native chat template serialization."""

import pytest

from src.data.chat_template import (
    format_chat,
    format_chat_batch,
    format_chat_for_generation,
    tokenize_chat,
    validate_messages,
)


class MockHFTokenizer:
    """Minimal tokenizer mock for chat template unit tests."""

    def __init__(self):
        self.last_add_generation_prompt = False

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
    ):
        """Simulate TinyLlama's native chat template."""

        if tokenize:
            raise ValueError("This mock supports text serialization only.")

        formatted = ""

        for message in messages:
            role = message["role"]
            content = message["content"]

            formatted += f"<|{role}|>\n{content}</s>\n"

        if add_generation_prompt:
            formatted += "<|assistant|>\n"

        self.last_add_generation_prompt = add_generation_prompt

        return formatted

    def encode(self, text, add_special_tokens=False):
        """Return deterministic mock token IDs."""

        return list(text.encode("utf-8"))


@pytest.fixture
def tokenizer():
    """Provide a mock tokenizer."""

    return MockHFTokenizer()


@pytest.fixture
def sample_messages():
    """Provide a basic user-assistant conversation."""

    return [
        {
            "role": "user",
            "content": "What is Python?",
        },
        {
            "role": "assistant",
            "content": "Python is a programming language.",
        },
    ]


def test_validate_messages(sample_messages):
    """Test valid conversation structure."""

    validate_messages(sample_messages)


def test_format_chat(tokenizer, sample_messages):
    """Test native chat serialization."""

    result = format_chat(sample_messages, tokenizer)

    expected = (
        "<|user|>\n"
        "What is Python?</s>\n"
        "<|assistant|>\n"
        "Python is a programming language.</s>\n"
    )

    assert result == expected


def test_format_chat_with_system_message(tokenizer):
    """Test system message serialization."""

    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Hello."},
        {"role": "assistant", "content": "Hi."},
    ]

    result = format_chat(messages, tokenizer)

    assert result.startswith("<|system|>\nBe helpful.</s>")
    assert "<|user|>" in result
    assert "<|assistant|>" in result


def test_format_chat_batch(tokenizer, sample_messages):
    """Test serialization of multiple conversations."""

    conversations = [
        sample_messages,
        [{"role": "user", "content": "Hello."}],
    ]

    results = format_chat_batch(conversations, tokenizer)

    assert len(results) == 2
    assert "<|user|>" in results[0]
    assert "<|user|>" in results[1]


def test_tokenize_chat_returns_integer_ids(tokenizer, sample_messages):
    """Test that tokenization returns flat integer IDs."""

    token_ids = tokenize_chat(sample_messages, tokenizer)

    assert isinstance(token_ids, list)
    assert len(token_ids) > 0
    assert all(isinstance(token_id, int) for token_id in token_ids)


def test_tokenize_chat_matches_direct_encoding(
    tokenizer,
    sample_messages,
):
    """Test consistency between serialization and tokenization."""

    formatted_text = format_chat(sample_messages, tokenizer)

    expected_ids = tokenizer.encode(
        formatted_text,
        add_special_tokens=False,
    )

    actual_ids = tokenize_chat(sample_messages, tokenizer)

    assert actual_ids == expected_ids


def test_format_chat_for_generation(tokenizer):
    """Test assistant generation prompt."""

    messages = [
        {"role": "user", "content": "What is Python?"},
    ]

    result = format_chat_for_generation(messages, tokenizer)

    assert result.endswith("<|assistant|>\n")
    assert result.count("<|assistant|>") == 1


def test_generation_prompt_requires_user_as_last_message(tokenizer):
    """Test generation prompt rejects assistant-ending conversations."""

    messages = [
        {"role": "user", "content": "Hello."},
        {"role": "assistant", "content": "Hi."},
    ]

    with pytest.raises(ValueError, match="last message"):
        format_chat_for_generation(messages, tokenizer)


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "unknown", "content": "Hello."}],
        [{"role": "user", "content": ""}],
        [{"role": "user", "content": "   "}],
        [{"role": "user", "content": None}],
        ["invalid message"],
        [{"content": "Hello."}],
    ],
)
def test_invalid_messages_raise_error(tokenizer, messages):
    """Test malformed messages are rejected."""

    with pytest.raises((ValueError, TypeError)):
        format_chat(messages, tokenizer)


def test_empty_batch_raises_error(tokenizer):
    """Test empty batch validation."""

    with pytest.raises(ValueError, match="cannot be empty"):
        format_chat_batch([], tokenizer)


def test_invalid_conversation_in_batch_raises_error(tokenizer):
    """Test invalid conversation reports its batch index."""

    conversations = [
        [{"role": "user", "content": "Hello."}],
        [{"role": "unknown", "content": "Invalid."}],
    ]

    with pytest.raises(ValueError, match="batch index 1"):
        format_chat_batch(conversations, tokenizer)


def test_generation_prompt_flag(tokenizer):
    """Test generation flag is passed to the native template."""

    messages = [
        {"role": "user", "content": "Hello."},
    ]

    format_chat(messages, tokenizer, add_generation_prompt=True)

    assert tokenizer.last_add_generation_prompt is True
