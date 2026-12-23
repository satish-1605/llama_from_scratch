
"""Validation utilities for preference dataset records."""

from collections.abc import Sequence

from loguru import logger

from src.preference.schema import PreferenceRecord


def _normalize_text(text: str) -> str:
    """Normalize text for duplicate and equality checks.

    Multiple whitespace characters are collapsed and casing is ignored.
    Original record text is never modified.
    """

    return " ".join(text.split()).casefold()


def validate_preference_record(
    record: PreferenceRecord,
) -> None:
    """Validate the content of one preference record.

    Args:
        record: PreferenceRecord to validate.

    Raises:
        TypeError: If the record has an invalid type.
        ValueError: If the record contains identical responses.
    """

    if not isinstance(record, PreferenceRecord):
        raise TypeError(
            "record must be a PreferenceRecord instance."
        )

    chosen = _normalize_text(record.chosen)
    rejected = _normalize_text(record.rejected)

    if chosen == rejected:
        raise ValueError(
            f"Chosen and rejected responses are identical "
            f"for record '{record.id}'."
        )


def validate_preference_records(
    records: Sequence[PreferenceRecord],
    remove_duplicates: bool = False,
) -> list[PreferenceRecord]:
    """Validate a collection of preference records.

    Checks:
        - Input collection is non-empty.
        - Every item is a PreferenceRecord.
        - Record IDs are unique.
        - Chosen and rejected responses are not identical.
        - Exact normalized preference pairs are not duplicated.

    Args:
        records: Preference records to validate.
        remove_duplicates: If True, duplicate preference pairs are
            skipped. Duplicate IDs always raise an error.

    Returns:
        Validated records, optionally excluding duplicate pairs.

    Raises:
        TypeError: If input or records have invalid types.
        ValueError: If records are empty, IDs are duplicated,
            or a record contains identical responses.
    """

    if not isinstance(records, (list, tuple)):
        raise TypeError(
            "records must be a list or tuple."
        )

    if not records:
        raise ValueError(
            "Preference dataset cannot be empty."
        )

    if not isinstance(remove_duplicates, bool):
        raise TypeError(
            "remove_duplicates must be a boolean."
        )

    seen_ids = set()
    seen_pairs = set()
    validated_records = []

    duplicate_count = 0

    for index, record in enumerate(records):

        if not isinstance(record, PreferenceRecord):
            raise TypeError(
                f"Record at index {index} must be a "
                "PreferenceRecord instance."
            )

        if record.id in seen_ids:
            raise ValueError(
                f"Duplicate preference record ID: {record.id!r}."
            )

        seen_ids.add(record.id)

        validate_preference_record(record)

        pair_signature = (
            _normalize_text(record.prompt),
            _normalize_text(record.chosen),
            _normalize_text(record.rejected),
        )

        if pair_signature in seen_pairs:

            if not remove_duplicates:
                raise ValueError(
                    f"Duplicate preference pair found "
                    f"at record '{record.id}'."
                )

            duplicate_count += 1
            continue

        seen_pairs.add(pair_signature)
        validated_records.append(record)

    logger.info(
        "Preference validation completed | "
        "input={} | valid={} | duplicates_removed={}",
        len(records),
        len(validated_records),
        duplicate_count,
    )

    return validated_records
