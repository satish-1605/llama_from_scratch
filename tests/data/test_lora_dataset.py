
"""Unit tests for LoRA dataset preparation."""

import pytest
import torch

from src.data.lora_dataset import (
    LoRADataset,
    tokenize_texts,
)


def test_dataset_length():
    """Verify number of complete sequences."""

    tokens = list(range(21))

    dataset = LoRADataset(
        tokens,
        sequence_length=4,
    )

    assert len(dataset) == 5


def test_input_and_label_shapes():
    """Verify input and label dimensions."""

    dataset = LoRADataset(
        list(range(10)),
        sequence_length=4,
    )

    sample = dataset[0]

    assert sample["input_ids"].shape == (4,)
    assert sample["labels"].shape == (4,)


def test_next_token_alignment():
    """Verify labels are shifted by one token."""

    dataset = LoRADataset(
        [10, 20, 30, 40, 50],
        sequence_length=4,
    )

    sample = dataset[0]

    assert sample["input_ids"].tolist() == [
        10, 20, 30, 40
    ]

    assert sample["labels"].tolist() == [
        20, 30, 40, 50
    ]


def test_multiple_sequences():
    """Verify consecutive packed sequences."""

    dataset = LoRADataset(
        list(range(9)),
        sequence_length=4,
    )

    first = dataset[0]
    second = dataset[1]

    assert first["input_ids"].tolist() == [0, 1, 2, 3]
    assert first["labels"].tolist() == [1, 2, 3, 4]

    assert second["input_ids"].tolist() == [4, 5, 6, 7]
    assert second["labels"].tolist() == [5, 6, 7, 8]


def test_incomplete_sequence_discarded():
    """Verify trailing incomplete tokens are discarded."""

    dataset = LoRADataset(
        list(range(8)),
        sequence_length=4,
    )

    assert len(dataset) == 1


def test_insufficient_tokens():
    """Verify insufficient tokens raise an error."""

    with pytest.raises(ValueError, match="Insufficient tokens"):
        LoRADataset([1, 2, 3], sequence_length=4)


def test_invalid_sequence_length():
    """Verify invalid sequence lengths are rejected."""

    with pytest.raises(ValueError):
        LoRADataset([1, 2, 3, 4, 5], sequence_length=0)


def test_invalid_token_ids():
    """Verify invalid token IDs are rejected."""

    with pytest.raises(ValueError, match="cannot be negative"):
        LoRADataset([1, 2, -3, 4, 5], sequence_length=4)


def test_invalid_index():
    """Verify out-of-range indexing raises an error."""

    dataset = LoRADataset(
        list(range(10)),
        sequence_length=4,
    )

    with pytest.raises(IndexError):
        dataset[10]


class DummyTokenizer:
    """Simple tokenizer for unit testing."""

    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        return [len(word) for word in text.split()]


def test_tokenize_texts():
    """Verify text tokenization and EOS insertion."""

    tokenizer = DummyTokenizer()

    tokens = tokenize_texts(
        ["hello world", "good morning"],
        tokenizer,
        eos_token_id=99,
    )

    assert tokens == [5, 5, 99, 4, 7, 99]


def test_empty_documents():
    """Verify empty documents are skipped."""

    tokenizer = DummyTokenizer()

    tokens = tokenize_texts(
        ["", "hello world", "   "],
        tokenizer,
        eos_token_id=99,
    )

    assert tokens == [5, 5, 99]


def test_tokenization_with_no_content():
    """Verify empty tokenized content is rejected."""

    tokenizer = DummyTokenizer()

    with pytest.raises(ValueError, match="no tokens"):
        tokenize_texts(
            ["", "   "],
            tokenizer,
            eos_token_id=99,
        )
