
"""Tests for DPO dataset and collator."""

import json

import pytest
import torch

from src.dpo.dataset import DPODataset, DPOCollator


def make_record(
    record_id,
    prompt,
    chosen,
    rejected,
):
    """Create a tokenized preference example."""
    return {
        "id": record_id,
        "prompt_input_ids": prompt,
        "chosen_input_ids": chosen,
        "rejected_input_ids": rejected,
        "metadata": {},
    }


@pytest.fixture
def preference_records():
    return [
        make_record("a", [10, 11], [20, 21, 2], [30, 2]),
        make_record("b", [12, 13, 14], [22, 23, 2], [31, 32, 33, 2]),
    ]


@pytest.fixture
def dataset_file(tmp_path, preference_records):
    path = tmp_path / "preferences.jsonl"

    with path.open("w", encoding="utf-8") as file:
        for record in preference_records:
            file.write(json.dumps(record) + "\n")

    return path


def test_dataset_loads_records(dataset_file):
    dataset = DPODataset(dataset_file)

    assert len(dataset) == 2
    assert dataset[0]["id"] == "a"
    assert dataset[0]["prompt_input_ids"] == [10, 11]


def test_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        DPODataset(tmp_path / "missing.jsonl")


def test_dataset_rejects_malformed_json(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid DPO record"):
        DPODataset(path)


def test_dataset_rejects_invalid_token_ids(tmp_path):
    path = tmp_path / "invalid.jsonl"

    record = make_record("a", [10], [20, -1], [30])

    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="negative"):
        DPODataset(path)


def test_dataset_rejects_empty_dataset(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot be empty"):
        DPODataset(path)


def test_dataset_rejects_out_of_range_index(dataset_file):
    dataset = DPODataset(dataset_file)

    with pytest.raises(IndexError):
        dataset[10]


def test_collator_builds_chosen_and_rejected_sequences(
    preference_records,
):
    collator = DPOCollator(
        pad_token_id=0,
        max_seq_len=16,
    )

    batch = collator(preference_records)

    assert batch["chosen_input_ids"].tolist() == [
        [10, 11, 20, 21, 2, 0],
        [12, 13, 14, 22, 23, 2],
    ]

    assert batch["rejected_input_ids"].tolist() == [
        [10, 11, 30, 2, 0, 0, 0],
        [12, 13, 14, 31, 32, 33, 2],
    ]


def test_collator_creates_correct_response_masks(
    preference_records,
):
    collator = DPOCollator(0, 16)
    batch = collator(preference_records)

    assert batch["chosen_response_mask"].tolist() == [
        [0, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 1],
    ]

    assert batch["rejected_response_mask"].tolist() == [
        [0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 1],
    ]


def test_collator_creates_attention_masks(preference_records):
    collator = DPOCollator(0, 16)
    batch = collator(preference_records)

    assert batch["chosen_attention_mask"].tolist() == [
        [1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1],
    ]

    assert batch["rejected_attention_mask"].tolist() == [
        [1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1],
    ]


def test_collator_includes_eos_even_when_pad_id_matches_eos(
    preference_records,
):
    collator = DPOCollator(
        pad_token_id=2,
        max_seq_len=16,
    )

    batch = collator(preference_records)

    assert batch["rejected_input_ids"][0, 3].item() == 2
    assert batch["rejected_response_mask"][0, 3].item() == 1
    assert batch["rejected_attention_mask"][0, 3].item() == 1

    assert batch["rejected_input_ids"][0, 4].item() == 2
    assert batch["rejected_response_mask"][0, 4].item() == 0
    assert batch["rejected_attention_mask"][0, 4].item() == 0


def test_collator_rejects_sequences_exceeding_max_length(
    preference_records,
):
    collator = DPOCollator(
        pad_token_id=0,
        max_seq_len=4,
    )

    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        collator(preference_records)


def test_collator_rejects_empty_batch():
    collator = DPOCollator(0, 16)

    with pytest.raises(ValueError, match="non-empty"):
        collator([])


def test_collator_returns_long_tensors(preference_records):
    collator = DPOCollator(0, 16)
    batch = collator(preference_records)

    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            assert value.dtype == torch.long
