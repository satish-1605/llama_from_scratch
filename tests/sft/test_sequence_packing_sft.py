
"""Unit tests for SFT sequence packing."""

import pytest

from src.data.sequence_packing_sft import pack_sft_examples


def test_two_conversations_fit_in_one_sequence():
    examples = [
        {"input_ids": [10, 11, 12], "labels": [-100, 11, 12]},
        {"input_ids": [20, 21], "labels": [-100, 21]},
    ]

    result = pack_sft_examples(
        examples=examples,
        max_seq_len=6,
        pad_token_id=0,
    )

    assert len(result) == 1

    packed = result[0]

    assert packed["input_ids"] == [10, 11, 12, 20, 21, 0]
    assert packed["labels"] == [-100, 11, 12, -100, 21, -100]

    assert packed["segment_ids"] == [0, 0, 0, 1, 1, -1]
    assert packed["position_ids"] == [0, 1, 2, 0, 1, 0]


def test_conversations_are_not_split():
    examples = [
        {"input_ids": [1, 2, 3, 4], "labels": [1, 2, 3, 4]},
        {"input_ids": [5, 6, 7], "labels": [5, 6, 7]},
    ]

    result = pack_sft_examples(
        examples,
        max_seq_len=5,
        pad_token_id=0,
    )

    assert len(result) == 2

    assert result[0]["input_ids"][:4] == [1, 2, 3, 4]
    assert result[1]["input_ids"][:3] == [5, 6, 7]


def test_exact_sequence_length():
    examples = [
        {"input_ids": [1, 2, 3, 4], "labels": [1, 2, 3, 4]},
    ]

    result = pack_sft_examples(examples, 4, 0)

    assert len(result) == 1
    assert len(result[0]["input_ids"]) == 4


def test_oversized_conversation_raises_error():
    examples = [
        {"input_ids": [1, 2, 3, 4, 5], "labels": [1, 2, 3, 4, 5]},
    ]

    with pytest.raises(ValueError, match="exceeding max_seq_len"):
        pack_sft_examples(examples, 4, 0)


def test_empty_examples_raise_error():
    with pytest.raises(ValueError, match="cannot be empty"):
        pack_sft_examples([], 8, 0)


def test_mismatched_lengths_raise_error():
    examples = [
        {"input_ids": [1, 2, 3], "labels": [1, 2]},
    ]

    with pytest.raises(ValueError, match="equal lengths"):
        pack_sft_examples(examples, 8, 0)
