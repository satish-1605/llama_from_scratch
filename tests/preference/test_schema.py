
"""Unit tests for preference record schema."""

import pytest

from src.preference.schema import PreferenceRecord


@pytest.fixture
def sample_record():
    """Provide a valid preference record."""

    return {
        "id": "pref_000001",
        "prompt": "Explain gradient descent.",
        "chosen": "Gradient descent minimizes a loss function.",
        "rejected": "Gradient descent is a programming language.",
        "metadata": {
            "source": "synthetic",
            "preference_method": "manual_review",
            "domain": "machine_learning",
        },
    }


def test_create_preference_record(sample_record):
    """Test creation of a valid preference record."""

    record = PreferenceRecord.from_dict(sample_record)

    assert record.id == "pref_000001"
    assert record.prompt == "Explain gradient descent."
    assert record.chosen.startswith("Gradient descent")
    assert record.metadata["source"] == "synthetic"


def test_metadata_is_optional():
    """Test that metadata defaults to an empty dictionary."""

    record = PreferenceRecord(
        id="pref_000002",
        prompt="What is Python?",
        chosen="Python is a programming language.",
        rejected="Python is a database.",
    )

    assert record.metadata == {}


def test_to_dict(sample_record):
    """Test conversion of a preference record to dictionary."""

    record = PreferenceRecord.from_dict(sample_record)

    result = record.to_dict()

    assert result == sample_record


def test_from_dict_rejects_non_dictionary():
    """Test invalid input type."""

    with pytest.raises(TypeError, match="must be a dictionary"):
        PreferenceRecord.from_dict("invalid")


@pytest.mark.parametrize(
    "missing_field",
    ["id", "prompt", "chosen", "rejected"],
)
def test_missing_required_fields_raise_error(
    sample_record,
    missing_field,
):
    """Test that required fields cannot be omitted."""

    sample_record.pop(missing_field)

    with pytest.raises(ValueError, match="Missing required"):
        PreferenceRecord.from_dict(sample_record)


@pytest.mark.parametrize(
    "field_name",
    ["id", "prompt", "chosen", "rejected"],
)
def test_empty_required_fields_raise_error(
    sample_record,
    field_name,
):
    """Test that required fields cannot be empty."""

    sample_record[field_name] = "   "

    with pytest.raises(ValueError, match="cannot be empty"):
        PreferenceRecord.from_dict(sample_record)


def test_non_string_required_field_raises_error(sample_record):
    """Test required fields must contain strings."""

    sample_record["chosen"] = 123

    with pytest.raises(TypeError, match="must be a string"):
        PreferenceRecord.from_dict(sample_record)


def test_metadata_must_be_dictionary(sample_record):
    """Test metadata type validation."""

    sample_record["metadata"] = "synthetic"

    with pytest.raises(TypeError, match="metadata"):
        PreferenceRecord.from_dict(sample_record)


def test_metadata_keys_must_be_strings(sample_record):
    """Test metadata keys must be strings."""

    sample_record["metadata"] = {
        123: "invalid"
    }

    with pytest.raises(TypeError, match="metadata keys"):
        PreferenceRecord.from_dict(sample_record)


def test_identical_responses_are_allowed_at_schema_level():
    """Test that semantic/content checks belong to validation module."""

    record = PreferenceRecord(
        id="pref_000003",
        prompt="Explain Python.",
        chosen="Python is a programming language.",
        rejected="Python is a programming language.",
    )

    assert record.chosen == record.rejected
