
"""Unit tests for preference preprocessing."""

import pytest

from src.preference.schema import PreferenceRecord
from src.preference.preprocessing import (
    preprocess_preference_record,
    preprocess_preference_records,
)


class MockHFTokenizer:
    """Minimal mock for preference preprocessing tests."""

    eos_token_id = 2

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
    ):
        """Simulate the TinyLlama chat template."""

        formatted = ""

        for message in messages:
            formatted += (
                f"<|{message['role']}|>\n"
                f"{message['content']}</s>\n"
            )

        if add_generation_prompt:
            formatted += "<|assistant|>\n"

        return formatted

    def encode(self, text, add_special_tokens=False):
        """Return deterministic token IDs."""

        if text.endswith("</s>"):
            text = text[:-4]
            return [ord(char) + 10 for char in text] + [2]

        return [ord(char) + 10 for char in text]


@pytest.fixture
def tokenizer():
    """Provide a mock tokenizer."""

    return MockHFTokenizer()


@pytest.fixture
def sample_record():
    """Provide a valid preference record."""

    return PreferenceRecord(
        id="pref_001",
        prompt="Explain Python.",
        chosen="Python is a programming language.",
        rejected="Python is a database.",
        metadata={"source": "synthetic"},
    )


def test_preprocess_preference_record(
    tokenizer,
    sample_record,
):
    """Test successful preference record preprocessing."""

    result = preprocess_preference_record(
        sample_record,
        tokenizer,
    )

    assert result["id"] == "pref_001"
    assert result["prompt_input_ids"]
    assert result["chosen_input_ids"]
    assert result["rejected_input_ids"]

    assert result["metadata"]["source"] == "synthetic"


def test_prompt_uses_assistant_generation_prefix(
    tokenizer,
    sample_record,
):
    """Test that prompt serialization includes assistant prefix."""

    result = preprocess_preference_record(
        sample_record,
        tokenizer,
    )

    expected = tokenizer.encode(
        "<|user|>\n"
        "Explain Python.</s>\n"
        "<|assistant|>\n",
        add_special_tokens=False,
    )

    assert result["prompt_input_ids"] == expected


def test_both_responses_end_with_eos(
    tokenizer,
    sample_record,
):
    """Test EOS termination of chosen and rejected responses."""

    result = preprocess_preference_record(
        sample_record,
        tokenizer,
    )

    assert result["chosen_input_ids"][-1] == tokenizer.eos_token_id
    assert result["rejected_input_ids"][-1] == tokenizer.eos_token_id


def test_preference_output_has_separate_sequences(
    tokenizer,
    sample_record,
):
    """Test prompt and response sequences remain separate."""

    result = preprocess_preference_record(
        sample_record,
        tokenizer,
    )

    assert set(result.keys()) == {
        "id",
        "prompt_input_ids",
        "chosen_input_ids",
        "rejected_input_ids",
        "metadata",
    }

    assert isinstance(result["prompt_input_ids"], list)
    assert isinstance(result["chosen_input_ids"], list)
    assert isinstance(result["rejected_input_ids"], list)


def test_max_sequence_length(tokenizer, sample_record):
    """Test both combined sequences respect max_seq_len."""

    result = preprocess_preference_record(
        sample_record,
        tokenizer,
        max_seq_len=100,
    )

    assert (
        len(result["prompt_input_ids"])
        + len(result["chosen_input_ids"])
        <= 100
    )

    assert (
        len(result["prompt_input_ids"])
        + len(result["rejected_input_ids"])
        <= 100
    )


def test_long_responses_are_truncated(
    tokenizer,
):
    """Test responses are truncated while preserving EOS."""

    record = PreferenceRecord(
        id="pref_002",
        prompt="Explain Python.",
        chosen="A" * 100,
        rejected="B" * 100,
    )

    result = preprocess_preference_record(
        record,
        tokenizer,
        max_seq_len=60,
    )

    assert len(result["prompt_input_ids"]) + len(
        result["chosen_input_ids"]
    ) <= 60

    assert len(result["prompt_input_ids"]) + len(
        result["rejected_input_ids"]
    ) <= 60

    assert result["chosen_input_ids"][-1] == tokenizer.eos_token_id
    assert result["rejected_input_ids"][-1] == tokenizer.eos_token_id


def test_prompt_is_not_truncated(
    tokenizer,
    sample_record,
):
    """Test an oversized prompt is rejected."""

    with pytest.raises(ValueError, match="insufficient space"):
        preprocess_preference_record(
            sample_record,
            tokenizer,
            max_seq_len=5,
        )


def test_invalid_max_seq_len(
    tokenizer,
    sample_record,
):
    """Test invalid sequence lengths are rejected."""

    with pytest.raises(ValueError, match="at least 2"):
        preprocess_preference_record(
            sample_record,
            tokenizer,
            max_seq_len=1,
        )


def test_invalid_max_seq_len_type(
    tokenizer,
    sample_record,
):
    """Test boolean sequence length is rejected."""

    with pytest.raises(TypeError, match="integer"):
        preprocess_preference_record(
            sample_record,
            tokenizer,
            max_seq_len=True,
        )


def test_invalid_record_type(tokenizer):
    """Test invalid record type."""

    with pytest.raises(TypeError, match="PreferenceRecord"):
        preprocess_preference_record(
            {"id": "pref_001"},
            tokenizer,
        )


def test_batch_preprocessing(
    tokenizer,
    sample_record,
):
    """Test batch preprocessing."""

    second_record = PreferenceRecord(
        id="pref_002",
        prompt="Explain SQL.",
        chosen="SQL queries databases.",
        rejected="SQL is an image format.",
    )

    results = preprocess_preference_records(
        [sample_record, second_record],
        tokenizer,
    )

    assert len(results) == 2
    assert results[0]["id"] == "pref_001"
    assert results[1]["id"] == "pref_002"


def test_empty_batch_raises_error(tokenizer):
    """Test empty batch rejection."""

    with pytest.raises(ValueError, match="cannot be empty"):
        preprocess_preference_records(
            [],
            tokenizer,
        )


def test_batch_error_contains_record_index(tokenizer):
    """Test preprocessing errors identify their record index."""

    valid = PreferenceRecord(
    id="pref_001",
    prompt="A",
    chosen="B",
    rejected="C",
)

    invalid = PreferenceRecord(
        id="pref_002",
        prompt="This is a deliberately very long prompt.",
        chosen="B",
        rejected="C",
    )

    with pytest.raises(ValueError, match="index 1"):
        preprocess_preference_records(
            [valid, invalid],
            tokenizer,
            max_seq_len=50,
        )


def test_response_ending_with_eos_does_not_duplicate_eos(
    tokenizer,
):
    """Test an existing EOS is not duplicated."""

    record = PreferenceRecord(
        id="pref_003",
        prompt="Explain Python.",
        chosen="Python is useful.</s>",
        rejected="Python is a language.",
    )

    result = preprocess_preference_record(
        record,
        tokenizer,
    )

    assert result["chosen_input_ids"][-1] == tokenizer.eos_token_id
    assert result["chosen_input_ids"][-2] != tokenizer.eos_token_id
