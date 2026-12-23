
"""Unit tests for group-based preference dataset splitting."""

import pytest

from src.preference.schema import PreferenceRecord
from src.preference.split import split_preference_records


@pytest.fixture
def sample_records():
    """Provide preference records containing repeated prompts."""

    return [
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
        PreferenceRecord(
            id="pref_003",
            prompt="Explain SQL.",
            chosen="SQL is used to query databases.",
            rejected="SQL is a general-purpose operating system.",
        ),
        PreferenceRecord(
            id="pref_004",
            prompt="Explain SQL.",
            chosen="SQL manages relational data.",
            rejected="SQL is a frontend styling language.",
        ),
        PreferenceRecord(
            id="pref_005",
            prompt="Explain machine learning.",
            chosen="ML enables systems to learn from data.",
            rejected="ML is a database engine.",
        ),
        PreferenceRecord(
            id="pref_006",
            prompt="Explain neural networks.",
            chosen="Neural networks are computational models.",
            rejected="Neural networks are file systems.",
        ),
    ]


def test_split_returns_train_and_validation(sample_records):
    """Test that both splits contain records."""

    train, val = split_preference_records(sample_records)

    assert len(train) > 0
    assert len(val) > 0
    assert len(train) + len(val) == len(sample_records)


def test_same_prompt_never_crosses_splits(sample_records):
    """Test that normalized prompt groups remain intact."""

    train, val = split_preference_records(sample_records)

    train_prompts = {
        " ".join(record.prompt.split()).casefold()
        for record in train
    }

    val_prompts = {
        " ".join(record.prompt.split()).casefold()
        for record in val
    }

    assert train_prompts.isdisjoint(val_prompts)


def test_split_is_deterministic(sample_records):
    """Test that the same seed produces identical splits."""

    train_1, val_1 = split_preference_records(
        sample_records,
        validation_ratio=0.20,
        seed=42,
    )

    train_2, val_2 = split_preference_records(
        sample_records,
        validation_ratio=0.20,
        seed=42,
    )

    assert [r.id for r in train_1] == [r.id for r in train_2]
    assert [r.id for r in val_1] == [r.id for r in val_2]


def test_different_seed_can_change_group_assignment(sample_records):
    """Test that seed controls group shuffling."""

    train_1, val_1 = split_preference_records(
        sample_records,
        seed=42,
    )

    train_2, val_2 = split_preference_records(
        sample_records,
        seed=7,
    )

    # Different seeds are allowed to produce the same result by chance.
    # Both results must nevertheless preserve group integrity.
    for train, val in [(train_1, val_1), (train_2, val_2)]:
        train_prompts = {r.prompt for r in train}
        val_prompts = {r.prompt for r in val}

        assert train_prompts.isdisjoint(val_prompts)


def test_whitespace_variations_are_same_prompt_group():
    """Test normalized prompts are assigned to the same split."""

    records = [
        PreferenceRecord(
            id="pref_001",
            prompt="Explain Python.",
            chosen="Python is a language.",
            rejected="Python is a database.",
        ),
        PreferenceRecord(
            id="pref_002",
            prompt="  Explain   Python. ",
            chosen="Python supports many paradigms.",
            rejected="Python is only a markup language.",
        ),
        PreferenceRecord(
            id="pref_003",
            prompt="Explain SQL.",
            chosen="SQL queries relational databases.",
            rejected="SQL is an image format.",
        ),
    ]

    train, val = split_preference_records(
        records,
        validation_ratio=0.30,
        seed=42,
    )

    train_python = any(
        "python" in record.prompt.casefold()
        for record in train
    )

    val_python = any(
        "python" in record.prompt.casefold()
        for record in val
    )

    assert not (train_python and val_python)


def test_single_prompt_group_raises_error():
    """Test that splitting one unique prompt group is rejected."""

    records = [
        PreferenceRecord(
            id="pref_001",
            prompt="Explain Python.",
            chosen="Python is a language.",
            rejected="Python is a database.",
        ),
        PreferenceRecord(
            id="pref_002",
            prompt="Explain Python.",
            chosen="Python is dynamically typed.",
            rejected="Python is a hardware component.",
        ),
    ]

    with pytest.raises(ValueError, match="two unique prompt groups"):
        split_preference_records(records)


def test_empty_dataset_raises_error():
    """Test empty dataset rejection."""

    with pytest.raises(ValueError, match="empty"):
        split_preference_records([])


@pytest.mark.parametrize(
    "ratio",
    [0.0, 1.0, -0.1, 1.1],
)
def test_invalid_validation_ratio_raises_error(
    sample_records,
    ratio,
):
    """Test validation ratio boundaries."""

    with pytest.raises(ValueError, match="between 0 and 1"):
        split_preference_records(
            sample_records,
            validation_ratio=ratio,
        )


def test_boolean_validation_ratio_raises_error(sample_records):
    """Test boolean is not accepted as a numeric ratio."""

    with pytest.raises(TypeError, match="numeric"):
        split_preference_records(
            sample_records,
            validation_ratio=True,
        )


def test_invalid_seed_raises_error(sample_records):
    """Test seed must be an integer."""

    with pytest.raises(TypeError, match="integer"):
        split_preference_records(
            sample_records,
            seed=42.5,
        )


def test_invalid_record_type_raises_error():
    """Test that invalid record types are rejected."""

    with pytest.raises(TypeError, match="PreferenceRecord"):
        split_preference_records(
            [{"id": "pref_001"}]
        )


def test_split_preserves_all_records(sample_records):
    """Test no records are lost or duplicated during splitting."""

    train, val = split_preference_records(sample_records)

    original_ids = {record.id for record in sample_records}
    split_ids = {
        record.id for record in train + val
    }

    assert len(split_ids) == len(sample_records)
    assert split_ids == original_ids
