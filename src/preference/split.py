
"""Group-based train and validation splitting for preference datasets."""

import random
from collections import defaultdict
from collections.abc import Sequence

from loguru import logger

from src.preference.schema import PreferenceRecord


def _normalize_prompt(prompt: str) -> str:
    """Normalize a prompt to identify equivalent prompt groups."""

    return " ".join(prompt.split()).casefold()


def split_preference_records(
    records: Sequence[PreferenceRecord],
    validation_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[list[PreferenceRecord], list[PreferenceRecord]]:
    """Split preference records by unique normalized prompt groups.

    All preference records sharing the same normalized prompt are
    assigned to the same split to prevent prompt-level data leakage.

    The resulting validation size is approximate because groups may
    contain different numbers of records.

    Args:
        records: Validated preference records.
        validation_ratio: Desired fraction of records for validation.
        seed: Random seed used to shuffle prompt groups.

    Returns:
        Tuple containing training and validation records.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If the dataset or split configuration is invalid.
    """

    if not isinstance(records, (list, tuple)):
        raise TypeError(
            "records must be a list or tuple."
        )

    if not records:
        raise ValueError(
            "Cannot split an empty preference dataset."
        )

    if isinstance(validation_ratio, bool) or not isinstance(
        validation_ratio, (int, float)
    ):
        raise TypeError(
            "validation_ratio must be a numeric value."
        )

    if not 0.0 < validation_ratio < 1.0:
        raise ValueError(
            "validation_ratio must be between 0 and 1."
        )

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")

    prompt_groups = defaultdict(list)

    for index, record in enumerate(records):

        if not isinstance(record, PreferenceRecord):
            raise TypeError(
                f"Record at index {index} must be a "
                "PreferenceRecord instance."
            )

        prompt_groups[
            _normalize_prompt(record.prompt)
        ].append(record)

    group_keys = list(prompt_groups.keys())

    if len(group_keys) < 2:
        raise ValueError(
            "At least two unique prompt groups are required "
            "for train-validation splitting."
        )

    rng = random.Random(seed)
    rng.shuffle(group_keys)

    target_validation_count = max(
        1,
        round(len(records) * validation_ratio),
    )

    validation_group_keys = set()
    validation_count = 0

    # Keep at least one complete group for training.
    remaining_group_keys = list(group_keys)

    while (
        validation_count < target_validation_count
        and len(remaining_group_keys) > 1
    ):
        group_key = remaining_group_keys.pop(0)

        validation_group_keys.add(group_key)
        validation_count += len(prompt_groups[group_key])

    train_records = []
    val_records = []

    # Preserve original record order within each resulting split.
    for record in records:

        group_key = _normalize_prompt(record.prompt)

        if group_key in validation_group_keys:
            val_records.append(record)
        else:
            train_records.append(record)

    if not train_records or not val_records:
        raise ValueError(
            "Unable to create non-empty train and validation splits."
        )

    logger.info(
        "Preference dataset split completed | "
        "total={} | train={} | validation={} | "
        "unique_prompt_groups={} | validation_groups={} | seed={}",
        len(records),
        len(train_records),
        len(val_records),
        len(group_keys),
        len(validation_group_keys),
        seed,
    )

    return train_records, val_records
