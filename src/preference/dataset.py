
"""JSONL loading, processing, saving and reloading utilities."""

import json
from pathlib import Path
from typing import Any

from loguru import logger

from src.preference.preprocessing import (
    preprocess_preference_records,
)
from src.preference.schema import PreferenceRecord
from src.preference.split import split_preference_records
from src.preference.validation import (
    validate_preference_records,
)


def load_preference_jsonl(
    file_path: str | Path,
) -> list[PreferenceRecord]:
    """Load raw preference records from a JSONL file.

    Each line must contain id, prompt, chosen and rejected fields.
    Metadata is optional.

    Args:
        file_path: Path to the raw JSONL file.

    Returns:
        List of validated schema instances.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: If a line contains invalid JSON or schema data.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Preference dataset not found: {file_path}"
        )

    if not file_path.is_file():
        raise ValueError(
            f"Preference dataset path is not a file: {file_path}"
        )

    records = []

    with file_path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                raw_record = json.loads(line)

                record = PreferenceRecord.from_dict(raw_record)

                records.append(record)

            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid preference record at "
                    f"line {line_number}: {error}"
                ) from error

    if not records:
        raise ValueError(
            f"No preference records found in {file_path}."
        )

    logger.info(
        "Loaded raw preference dataset | examples={}",
        len(records),
    )

    return records


def save_preference_jsonl(
    records: list[dict[str, Any]],
    file_path: str | Path,
) -> Path:
    """Save preference records as JSONL.

    Args:
        records: Serializable preference records.
        file_path: Destination JSONL path.

    Returns:
        Destination path.

    Raises:
        TypeError: If records is not a list.
        ValueError: If records is empty.
    """

    if not isinstance(records, list):
        raise TypeError("records must be a list.")

    if not records:
        raise ValueError("Cannot save an empty dataset.")

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as file:

        for record in records:

            if not isinstance(record, dict):
                raise TypeError(
                    "Every record must be a dictionary."
                )

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

    logger.success(
        "Preference dataset saved | path={} | examples={}",
        file_path,
        len(records),
    )

    return file_path


def load_processed_preference_jsonl(
    file_path: str | Path,
) -> list[dict[str, Any]]:
    """Load a previously processed preference JSONL dataset.

    Validates the presence and basic structure of tokenized fields.

    Args:
        file_path: Processed JSONL path.

    Returns:
        List of processed preference dictionaries.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the processed data is malformed.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Processed preference dataset not found: {file_path}"
        )

    if not file_path.is_file():
        raise ValueError(
            f"Processed dataset path is not a file: {file_path}"
        )

    records = []

    required_fields = {
        "id",
        "prompt_input_ids",
        "chosen_input_ids",
        "rejected_input_ids",
        "metadata",
    }

    token_fields = [
        "prompt_input_ids",
        "chosen_input_ids",
        "rejected_input_ids",
    ]

    with file_path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError(
                        "Each processed record must be a dictionary."
                    )

                missing_fields = required_fields - set(record)

                if missing_fields:
                    raise ValueError(
                        f"Missing processed fields: "
                        f"{sorted(missing_fields)}"
                    )

                if not isinstance(record["id"], str) or not record["id"].strip():
                    raise ValueError(
                        "'id' must be a non-empty string."
                    )

                if not isinstance(record["metadata"], dict):
                    raise ValueError(
                        "'metadata' must be a dictionary."
                    )

                for field_name in token_fields:
                    token_ids = record[field_name]

                    if not isinstance(token_ids, list) or not token_ids:
                        raise ValueError(
                            f"'{field_name}' must be a non-empty list."
                        )

                    if not all(
                        isinstance(token_id, int)
                        and not isinstance(token_id, bool)
                        for token_id in token_ids
                    ):
                        raise ValueError(
                            f"'{field_name}' must contain integer IDs."
                        )

                records.append(record)

            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid processed record at "
                    f"line {line_number}: {error}"
                ) from error

    if not records:
        raise ValueError(
            f"No processed records found in {file_path}."
        )

    logger.info(
        "Loaded processed preference dataset | "
        "path={} | examples={}",
        file_path,
        len(records),
    )

    return records


def prepare_preference_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    tokenizer: Any,
    validation_ratio: float = 0.20,
    seed: int = 42,
    max_seq_len: int | None = None,
    remove_duplicates: bool = True,
) -> tuple[Path, Path]:
    """Prepare and save train/validation preference datasets.

    Pipeline:
        1. Load raw JSONL.
        2. Validate preference records.
        3. Remove duplicate preference pairs if requested.
        4. Split by normalized prompt groups.
        5. Tokenize train and validation records.
        6. Save processed JSONL files.

    Args:
        input_path: Raw preference JSONL path.
        output_dir: Directory for processed train/val files.
        tokenizer: HFTokenizer wrapper or native HF tokenizer.
        validation_ratio: Target validation fraction.
        seed: Random seed for group splitting.
        max_seq_len: Maximum combined prompt and response length.
        remove_duplicates: Whether duplicate pairs should be removed.

    Returns:
        Tuple containing training and validation output paths.
    """

    logger.info(
        "Starting preference dataset preparation."
    )

    records = load_preference_jsonl(input_path)

    validated_records = validate_preference_records(
        records=records,
        remove_duplicates=remove_duplicates,
    )

    train_records, val_records = split_preference_records(
        records=validated_records,
        validation_ratio=validation_ratio,
        seed=seed,
    )

    processed_train = preprocess_preference_records(
        records=train_records,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
    )

    processed_val = preprocess_preference_records(
        records=val_records,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
    )

    output_dir = Path(output_dir)

    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"

    save_preference_jsonl(
        records=processed_train,
        file_path=train_path,
    )

    save_preference_jsonl(
        records=processed_val,
        file_path=val_path,
    )

    logger.success(
        "Preference dataset preparation completed | "
        "raw={} | validated={} | train={} | validation={}",
        len(records),
        len(validated_records),
        len(processed_train),
        len(processed_val),
    )

    return train_path, val_path
