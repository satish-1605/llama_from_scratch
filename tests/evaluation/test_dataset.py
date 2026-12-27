
"""Unit tests for evaluation JSONL dataset loading."""

import json

import pytest

from src.evaluation.dataset import (
    load_benchmark_dataset,
    load_language_modeling_dataset,
    load_preference_dataset,
    load_jsonl,
)
from src.evaluation.schema import (
    EvaluationCategory,
    EvaluationSample,
    LanguageModelingSample,
    PreferenceEvaluationSample,
)


def write_jsonl(tmp_path, records, filename="test.jsonl"):
    """Write records into a temporary JSONL file."""

    path = tmp_path / filename

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            if isinstance(record, str):
                file.write(record + "\n")
            else:
                file.write(json.dumps(record) + "\n")

    return path


def benchmark_record():
    """Return a valid benchmark record."""

    return {
        "sample_id": "eval_001",
        "category": "general_knowledge",
        "prompt": "What is AI?",
        "metric": "qualitative",
        "reference": None,
        "expected_constraints": {},
        "metadata": {},
    }


def test_load_benchmark_dataset(tmp_path):
    """Test loading valid benchmark records."""

    path = write_jsonl(tmp_path, [benchmark_record()])

    samples = load_benchmark_dataset(path)

    assert len(samples) == 1
    assert isinstance(samples[0], EvaluationSample)
    assert samples[0].category == EvaluationCategory.GENERAL_KNOWLEDGE


def test_load_language_modeling_dataset(tmp_path):
    """Test loading valid language modeling records."""

    record = {
        "sample_id": "lm_001",
        "text": "Transformers use self attention.",
        "metadata": {},
    }

    path = write_jsonl(tmp_path, [record])

    samples = load_language_modeling_dataset(path)

    assert len(samples) == 1
    assert isinstance(samples[0], LanguageModelingSample)


def test_load_preference_dataset(tmp_path):
    """Test loading valid preference records."""

    record = {
        "sample_id": "pref_001",
        "prompt": "Explain AI.",
        "chosen": "AI enables intelligent systems.",
        "rejected": "AI is random guessing.",
        "metadata": {},
    }

    path = write_jsonl(tmp_path, [record])

    samples = load_preference_dataset(path)

    assert len(samples) == 1
    assert isinstance(samples[0], PreferenceEvaluationSample)


def test_invalid_json(tmp_path):
    """Test rejection of malformed JSON."""

    path = write_jsonl(tmp_path, ["{invalid json"])

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_benchmark_dataset(path)


def test_non_dictionary_record(tmp_path):
    """Test rejection of JSON arrays instead of objects."""

    path = write_jsonl(tmp_path, [["invalid"]])

    with pytest.raises(ValueError, match="Expected a JSON object"):
        load_benchmark_dataset(path)


def test_missing_required_field(tmp_path):
    """Test rejection of records with missing required fields."""

    record = benchmark_record()
    del record["prompt"]

    path = write_jsonl(tmp_path, [record])

    with pytest.raises(ValueError, match="Invalid sample"):
        load_benchmark_dataset(path)


def test_invalid_enum_value(tmp_path):
    """Test rejection of unsupported category values."""

    record = benchmark_record()
    record["category"] = "unknown_category"

    path = write_jsonl(tmp_path, [record])

    with pytest.raises(ValueError, match="Invalid sample"):
        load_benchmark_dataset(path)


def test_duplicate_sample_ids(tmp_path):
    """Test detection of duplicate sample IDs."""

    record_1 = benchmark_record()
    record_2 = benchmark_record()

    path = write_jsonl(tmp_path, [record_1, record_2])

    with pytest.raises(ValueError, match="Duplicate sample_id"):
        load_benchmark_dataset(path)


def test_missing_file(tmp_path):
    """Test rejection of a nonexistent dataset file."""

    path = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError):
        load_benchmark_dataset(path)


def test_empty_dataset(tmp_path):
    """Test rejection of an empty dataset."""

    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="no samples"):
        load_benchmark_dataset(path)


def test_blank_lines_are_ignored(tmp_path):
    """Test that blank lines do not affect dataset loading."""

    path = tmp_path / "blank_lines.jsonl"

    path.write_text(
        json.dumps(benchmark_record()) + "\n\n",
        encoding="utf-8",
    )

    samples = load_benchmark_dataset(path)

    assert len(samples) == 1


def test_unsupported_sample_type(tmp_path):
    """Test rejection of unsupported dataclass types."""

    path = write_jsonl(tmp_path, [benchmark_record()])

    with pytest.raises(TypeError, match="Unsupported sample type"):
        load_jsonl(path, dict)
