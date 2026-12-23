
"""Unit tests for preference dataset utilities."""

import json

import pytest

from src.preference.dataset import (
    load_preference_jsonl,
    save_preference_jsonl,
    load_processed_preference_jsonl,
    prepare_preference_dataset,
)


class MockHFTokenizer:
    """Minimal tokenizer for dataset integration tests."""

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
def raw_records():
    """Provide raw preference records with unique prompts."""

    return [
        {
            "id": "pref_001",
            "prompt": "Explain Python.",
            "chosen": "Python is a programming language.",
            "rejected": "Python is a database.",
            "metadata": {"source": "synthetic"},
        },
        {
            "id": "pref_002",
            "prompt": "Explain SQL.",
            "chosen": "SQL queries databases.",
            "rejected": "SQL is an image format.",
            "metadata": {"source": "synthetic"},
        },
        {
            "id": "pref_003",
            "prompt": "Explain machine learning.",
            "chosen": "ML learns patterns from data.",
            "rejected": "ML is a database.",
            "metadata": {"source": "synthetic"},
        },
        {
            "id": "pref_004",
            "prompt": "Explain neural networks.",
            "chosen": "Neural networks are computational models.",
            "rejected": "Neural networks are file systems.",
            "metadata": {"source": "synthetic"},
        },
    ]


def test_load_preference_jsonl(tmp_path, raw_records):
    """Test loading raw preference JSONL."""

    file_path = tmp_path / "raw.jsonl"

    with file_path.open("w", encoding="utf-8") as file:
        for record in raw_records:
            file.write(json.dumps(record) + "\n")

    records = load_preference_jsonl(file_path)

    assert len(records) == 4
    assert records[0].id == "pref_001"


def test_load_preference_jsonl_ignores_blank_lines(
    tmp_path,
    raw_records,
):
    """Test blank lines do not create records."""

    file_path = tmp_path / "raw.jsonl"

    with file_path.open("w", encoding="utf-8") as file:
        file.write("\n")
        file.write(json.dumps(raw_records[0]) + "\n")
        file.write("   \n")

    records = load_preference_jsonl(file_path)

    assert len(records) == 1


def test_missing_raw_file_raises_error(tmp_path):
    """Test missing input file."""

    with pytest.raises(FileNotFoundError):
        load_preference_jsonl(
            tmp_path / "missing.jsonl"
        )



def test_invalid_jsonl_raises_error(tmp_path):
    """Test malformed JSON reports its line number."""

    file_path = tmp_path / "raw.jsonl"

    file_path.write_text(
        '{"id": "pref_001", "prompt": "Hello", '
        '"chosen": "Hi", "rejected": "Bye"}\n'
        'invalid-json\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 2"):
        load_preference_jsonl(file_path)



def test_save_and_reload_processed_jsonl(tmp_path):
    """Test processed dataset persistence."""

    records = [
        {
            "id": "pref_001",
            "prompt_input_ids": [10, 11, 12],
            "chosen_input_ids": [20, 21, 2],
            "rejected_input_ids": [30, 31, 2],
            "metadata": {"source": "synthetic"},
        }
    ]

    file_path = save_preference_jsonl(
        records,
        tmp_path / "processed" / "train.jsonl",
    )

    loaded = load_processed_preference_jsonl(file_path)

    assert loaded == records


def test_save_rejects_empty_dataset(tmp_path):
    """Test empty datasets cannot be saved."""

    with pytest.raises(ValueError, match="empty"):
        save_preference_jsonl(
            [],
            tmp_path / "empty.jsonl",
        )


def test_load_processed_missing_file(tmp_path):
    """Test missing processed file."""

    with pytest.raises(FileNotFoundError):
        load_processed_preference_jsonl(
            tmp_path / "missing.jsonl"
        )


def test_load_processed_invalid_record(tmp_path):
    """Test processed record structure validation."""

    file_path = tmp_path / "processed.jsonl"

    file_path.write_text(
        '{"id": "pref_001"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing processed fields"):
        load_processed_preference_jsonl(file_path)


def test_load_processed_rejects_boolean_token_ids(tmp_path):
    """Test token IDs cannot be boolean values."""

    record = {
        "id": "pref_001",
        "prompt_input_ids": [10, True],
        "chosen_input_ids": [20, 2],
        "rejected_input_ids": [30, 2],
        "metadata": {},
    }

    file_path = tmp_path / "processed.jsonl"
    file_path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="integer IDs"):
        load_processed_preference_jsonl(file_path)


def test_end_to_end_preference_dataset_preparation(
    tmp_path,
    raw_records,
    tokenizer,
):
    """Test raw JSONL to processed train/validation JSONL."""

    input_path = tmp_path / "raw.jsonl"

    with input_path.open("w", encoding="utf-8") as file:
        for record in raw_records:
            file.write(json.dumps(record) + "\n")

    train_path, val_path = prepare_preference_dataset(
        input_path=input_path,
        output_dir=tmp_path / "processed",
        tokenizer=tokenizer,
        validation_ratio=0.25,
        seed=42,
        max_seq_len=512,
    )

    train = load_processed_preference_jsonl(train_path)
    val = load_processed_preference_jsonl(val_path)

    assert train_path.exists()
    assert val_path.exists()

    assert len(train) + len(val) == len(raw_records)

    assert len(train) > 0
    assert len(val) > 0

    all_ids = {
        record["id"]
        for record in train + val
    }

    assert len(all_ids) == len(raw_records)

    for record in train + val:
        assert record["prompt_input_ids"]
        assert record["chosen_input_ids"][-1] == tokenizer.eos_token_id
        assert record["rejected_input_ids"][-1] == tokenizer.eos_token_id


def test_end_to_end_duplicate_removal(
    tmp_path,
    raw_records,
    tokenizer,
):
    """Test duplicate preference pairs are removed."""

    duplicate = raw_records[0].copy()
    duplicate["id"] = "pref_005"

    records = raw_records + [duplicate]

    input_path = tmp_path / "raw.jsonl"

    with input_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    train_path, val_path = prepare_preference_dataset(
        input_path=input_path,
        output_dir=tmp_path / "processed",
        tokenizer=tokenizer,
        validation_ratio=0.25,
        seed=42,
        remove_duplicates=True,
    )

    train = load_processed_preference_jsonl(train_path)
    val = load_processed_preference_jsonl(val_path)

    assert len(train) + len(val) == 4