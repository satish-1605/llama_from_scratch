
"""Unit tests for preference dataset validation."""

import pytest

from src.preference.schema import PreferenceRecord
from src.preference.validation import (
    validate_preference_record,
    validate_preference_records,
)


@pytest.fixture
def sample_records():
    """Provide valid preference records."""

    return [
        PreferenceRecord(
            id="pref_001",
            prompt="Explain Python.",
            chosen="Python is a programming language.",
            rejected="Python is a database.",
        ),
        PreferenceRecord(
            id="pref_002",
            prompt="Explain gradient descent.",
            chosen="It minimizes a loss function.",
            rejected="It is a sorting algorithm.",
        ),
    ]


def test_valid_preference_record(sample_records):
    """Test validation of a valid record."""

    validate_preference_record(sample_records[0])


def test_identical_responses_raise_error():
    """Test that identical chosen and rejected responses are rejected."""

    record = PreferenceRecord(
        id="pref_001",
        prompt="Explain Python.",
        chosen="Python is a programming language.",
        rejected=" python is a programming language. ",
    )

    with pytest.raises(ValueError, match="identical"):
        validate_preference_record(record)


def test_invalid_record_type_raises_error():
    """Test that only PreferenceRecord instances are accepted."""

    with pytest.raises(TypeError, match="PreferenceRecord"):
        validate_preference_record({"id": "pref_001"})


def test_validate_preference_records(sample_records):
    """Test validation of a valid dataset."""

    result = validate_preference_records(sample_records)

    assert len(result) == 2
    assert result == sample_records


def test_empty_dataset_raises_error():
    """Test that an empty dataset is rejected."""

    with pytest.raises(ValueError, match="cannot be empty"):
        validate_preference_records([])


def test_invalid_collection_type_raises_error():
    """Test that unsupported collection types are rejected."""

    with pytest.raises(TypeError, match="list or tuple"):
        validate_preference_records(
            {"id": "pref_001"}
        )


def test_duplicate_ids_raise_error(sample_records):
    """Test that duplicate record IDs are rejected."""

    duplicate_id = PreferenceRecord(
        id="pref_001",
        prompt="Explain another topic.",
        chosen="A better response.",
        rejected="A weaker response.",
    )

    records = sample_records + [duplicate_id]

    with pytest.raises(ValueError, match="Duplicate.*ID"):
        validate_preference_records(records)


def test_duplicate_pairs_raise_error():
    """Test that exact duplicate preference pairs are detected."""

    first = PreferenceRecord(
        id="pref_001",
        prompt="Explain Python.",
        chosen="Python is a language.",
        rejected="Python is a database.",
    )

    second = PreferenceRecord(
        id="pref_002",
        prompt=" Explain   Python. ",
        chosen="Python is a language.",
        rejected="Python is a database.",
    )

    with pytest.raises(ValueError, match="Duplicate preference pair"):
        validate_preference_records([first, second])


def test_duplicate_pairs_can_be_removed():
    """Test optional duplicate pair removal."""

    first = PreferenceRecord(
        id="pref_001",
        prompt="Explain Python.",
        chosen="Python is a language.",
        rejected="Python is a database.",
    )

    second = PreferenceRecord(
        id="pref_002",
        prompt=" Explain   Python. ",
        chosen="Python is a language.",
        rejected="Python is a database.",
    )

    result = validate_preference_records(
        [first, second],
        remove_duplicates=True,
    )

    assert len(result) == 1
    assert result[0].id == "pref_001"


def test_same_prompt_different_pairs_are_allowed():
    """Test that different pairs for the same prompt are valid."""

    records = [
        PreferenceRecord(
            id="pref_001",
            prompt="Explain Python.",
            chosen="Python is a programming language.",
            rejected="Python is a database.",
        ),
        PreferenceRecord(
            id="pref_002",
            prompt="Explain Python.",
            chosen="Python supports multiple paradigms.",
            rejected="Python is only a markup language.",
        ),
    ]

    result = validate_preference_records(records)

    assert len(result) == 2


def test_remove_duplicates_must_be_boolean(sample_records):
    """Test duplicate-removal argument validation."""

    with pytest.raises(TypeError, match="boolean"):
        validate_preference_records(
            sample_records,
            remove_duplicates="yes",
        )
