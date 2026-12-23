
"""Tests for reward preference dataset and collator."""

import json

import pytest
import torch

from src.data.reward_dataset import (
    RewardPreferenceDataset,
    RewardPreferenceCollator,
)


@pytest.fixture
def preference_file(tmp_path):
    """Create a small processed preference dataset."""
    records = [
        {
            "id": "pref_001",
            "prompt_input_ids": [10, 11],
            "chosen_input_ids": [20, 21, 2],
            "rejected_input_ids": [30, 2],
            "metadata": {},
        },
        {
            "id": "pref_002",
            "prompt_input_ids": [12, 13, 14],
            "chosen_input_ids": [22, 2],
            "rejected_input_ids": [32, 33, 34, 2],
            "metadata": {},
        },
    ]

    file_path = tmp_path / "train.jsonl"

    with file_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    return file_path


def test_reward_dataset_length(preference_file):
    """Verify dataset length."""
    dataset = RewardPreferenceDataset(preference_file)

    assert len(dataset) == 2


def test_reward_dataset_concatenates_prompt_and_response(preference_file):
    """Verify prompt is prepended to both responses."""
    dataset = RewardPreferenceDataset(preference_file)

    example = dataset[0]

    assert example["chosen_input_ids"] == [10, 11, 20, 21, 2]
    assert example["rejected_input_ids"] == [10, 11, 30, 2]


def test_reward_dataset_invalid_index(preference_file):
    """Verify invalid indices raise IndexError."""
    dataset = RewardPreferenceDataset(preference_file)

    with pytest.raises(IndexError):
        dataset[10]


def test_collator_right_padding():
    """Verify chosen and rejected sequences are independently padded."""
    collator = RewardPreferenceCollator(pad_token_id=0)

    batch = [
        {
            "id": "a",
            "chosen_input_ids": [10, 11, 12],
            "rejected_input_ids": [10, 20],
        },
        {
            "id": "b",
            "chosen_input_ids": [30, 31],
            "rejected_input_ids": [30, 40, 41],
        },
    ]

    output = collator(batch)

    assert output["chosen_input_ids"].tolist() == [
        [10, 11, 12],
        [30, 31, 0],
    ]

    assert output["chosen_attention_mask"].tolist() == [
        [1, 1, 1],
        [1, 1, 0],
    ]

    assert output["rejected_input_ids"].tolist() == [
        [10, 20, 0],
        [30, 40, 41],
    ]

    assert output["rejected_attention_mask"].tolist() == [
        [1, 1, 0],
        [1, 1, 1],
    ]


def test_collator_returns_correct_batch_shapes():
    """Verify output tensor dimensions."""
    collator = RewardPreferenceCollator(pad_token_id=0)

    batch = [
        {
            "id": "a",
            "chosen_input_ids": [10, 11],
            "rejected_input_ids": [10, 20],
        },
        {
            "id": "b",
            "chosen_input_ids": [30, 31, 32],
            "rejected_input_ids": [30, 40, 41],
        },
    ]

    output = collator(batch)

    assert output["chosen_input_ids"].shape == (2, 3)
    assert output["rejected_input_ids"].shape == (2, 3)


def test_collator_rejects_empty_batch():
    """Verify empty batches are rejected."""
    collator = RewardPreferenceCollator(pad_token_id=0)

    with pytest.raises(ValueError):
        collator([])


def test_collator_rejects_sequence_exceeding_max_length():
    """Verify sequences cannot exceed max_seq_len."""
    collator = RewardPreferenceCollator(
        pad_token_id=0,
        max_seq_len=3,
    )

    batch = [
        {
            "id": "a",
            "chosen_input_ids": [1, 2, 3, 4],
            "rejected_input_ids": [1, 2],
        }
    ]

    with pytest.raises(ValueError):
        collator(batch)
