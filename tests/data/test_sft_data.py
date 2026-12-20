
"""Unit tests for SFT dataset preparation."""

import pytest

from datasets import Dataset, DatasetDict, load_from_disk

from configs.sft_config import SFTDataConfig
from src.data.sft_data import (
    load_processed_sft_dataset,
    normalize_sft_dataset,
    normalize_sft_record,
    save_processed_sft_dataset,
    select_dataset_subset,
    split_sft_dataset,
    validate_sft_record,
)


def test_normalize_messages_format():
    """Test normalization of an existing messages conversation."""

    record = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
    }

    result = normalize_sft_record(record)

    assert result == record


def test_normalize_instruction_output_format():
    """Test instruction/input/output normalization."""

    record = {
        "instruction": "Explain Python.",
        "input": "Keep it simple.",
        "output": "Python is a programming language.",
    }

    result = normalize_sft_record(record)

    assert result["messages"][0]["role"] == "user"
    assert "Explain Python." in result["messages"][0]["content"]
    assert "Keep it simple." in result["messages"][0]["content"]

    assert result["messages"][1] == {
        "role": "assistant",
        "content": "Python is a programming language.",
    }


def test_normalize_dolly_format():
    """Test normalization of the Databricks Dolly record format."""

    record = {
        "instruction": "Summarize the text.",
        "context": "Python is a programming language.",
        "response": "Python is a programming language.",
        "category": "summarization",
    }

    result = normalize_sft_record(record)

    assert len(result["messages"]) == 2

    user_message = result["messages"][0]["content"]

    assert "Summarize the text." in user_message
    assert "Context:" in user_message
    assert "Python is a programming language." in user_message

    assert result["messages"][1]["content"] == (
        "Python is a programming language."
    )


def test_normalize_instruction_without_context():
    """Test Dolly-style normalization when context is empty."""

    record = {
        "instruction": "What is Python?",
        "context": "",
        "response": "A programming language.",
        "category": "open_qa",
    }

    result = normalize_sft_record(record)

    assert result["messages"][0]["content"] == "What is Python?"


def test_normalize_prompt_completion_format():
    """Test prompt/completion normalization."""

    record = {
        "prompt": "What is AI?",
        "completion": "AI stands for Artificial Intelligence.",
    }

    result = normalize_sft_record(record)

    assert result["messages"] == [
        {"role": "user", "content": "What is AI?"},
        {
            "role": "assistant",
            "content": "AI stands for Artificial Intelligence.",
        },
    ]


def test_unsupported_format_raises_error():
    """Test that unsupported dataset formats are rejected."""

    record = {
        "question": "What is Python?",
        "answer": "A programming language.",
    }

    with pytest.raises(ValueError, match="Unsupported SFT format"):
        normalize_sft_record(record)


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"messages": "invalid"},
        {"messages": []},
        {
            "messages": [
                {"role": "user", "content": "Hello"}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "unknown", "content": "Hi"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": ""},
                {"role": "assistant", "content": "Hi"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": None},
            ]
        },
    ],
)
def test_invalid_sft_records_raise_error(record):
    """Test validation failures for malformed conversations."""

    with pytest.raises(ValueError):
        validate_sft_record(record)


def test_normalize_sft_dataset():
    """Test normalization of a Hugging Face dataset."""

    dataset = Dataset.from_list(
        [
            {
                "instruction": "Question one",
                "context": "",
                "response": "Answer one",
                "category": "open_qa",
            },
            {
                "instruction": "Question two",
                "context": "Some context",
                "response": "Answer two",
                "category": "closed_qa",
            },
        ]
    )

    normalized = normalize_sft_dataset(dataset)

    assert len(normalized) == 2
    assert normalized.column_names == ["messages"]

    assert normalized[0]["messages"][0]["role"] == "user"
    assert normalized[0]["messages"][1]["role"] == "assistant"


def test_select_dataset_subset():
    """Test reproducible subset selection."""

    dataset = Dataset.from_dict(
        {"text": [f"example_{index}" for index in range(20)]}
    )

    subset_one = select_dataset_subset(dataset, 5, seed=42)
    subset_two = select_dataset_subset(dataset, 5, seed=42)

    assert len(subset_one) == 5
    assert subset_one["text"] == subset_two["text"]


def test_split_uses_existing_validation():
    """Test that an existing validation split is preserved."""

    dataset = DatasetDict(
        {
            "train": Dataset.from_dict(
                {"text": ["train_1", "train_2", "train_3"]}
            ),
            "validation": Dataset.from_dict(
                {"text": ["val_1", "val_2"]}
            ),
        }
    )

    config = SFTDataConfig(
        validation_ratio=0.2,
        random_seed=42,
    )

    train_data, val_data = split_sft_dataset(dataset, config)

    assert len(train_data) == 3
    assert len(val_data) == 2


def test_split_creates_validation_when_missing():
    """Test automatic validation split creation."""

    dataset = DatasetDict(
        {
            "train": Dataset.from_dict(
                {"text": [f"example_{index}" for index in range(100)]}
            )
        }
    )

    config = SFTDataConfig(
        validation_ratio=0.2,
        random_seed=42,
    )

    train_data, val_data = split_sft_dataset(dataset, config)

    assert len(train_data) == 80
    assert len(val_data) == 20


def test_save_and_load_processed_dataset(tmp_path):
    """Test saving and reloading processed SFT datasets."""

    train_data = Dataset.from_list(
        [
            {
                "messages": [
                    {"role": "user", "content": "Question"},
                    {"role": "assistant", "content": "Answer"},
                ]
            }
        ]
    )

    val_data = Dataset.from_list(
        [
            {
                "messages": [
                    {"role": "user", "content": "Validation question"},
                    {"role": "assistant", "content": "Validation answer"},
                ]
            }
        ]
    )

    config = SFTDataConfig(output_dir=tmp_path / "sft")

    train_path, val_path = save_processed_sft_dataset(
        train_data,
        val_data,
        config,
    )

    assert train_path.exists()
    assert val_path.exists()

    loaded_train, loaded_val = load_processed_sft_dataset(config)

    assert len(loaded_train) == 1
    assert len(loaded_val) == 1

    assert loaded_train[0]["messages"] == train_data[0]["messages"]
    assert loaded_val[0]["messages"] == val_data[0]["messages"]


def test_missing_dataset_name_raises_error():
    """Test that dataset loading requires a dataset identifier."""

    from src.data.sft_data import load_sft_datasets

    config = SFTDataConfig(dataset_name=None)

    with pytest.raises(ValueError, match="dataset_name"):
        load_sft_datasets(config)
