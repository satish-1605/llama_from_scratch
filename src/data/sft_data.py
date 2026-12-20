
"""Utilities for preparing supervised fine-tuning datasets."""

from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from loguru import logger

from configs.sft_config import SFTDataConfig


VALID_ROLES = {"system", "user", "assistant", "tool"}


def validate_sft_record(record: dict[str, Any]) -> None:
    """Validate a normalized SFT conversation.

    Args:
        record: Dataset record containing a messages field.

    Raises:
        ValueError: If the conversation structure is invalid.
    """

    if not isinstance(record, dict):
        raise ValueError("Each SFT record must be a dictionary.")

    messages = record.get("messages")

    if not isinstance(messages, list):
        raise ValueError("'messages' must be a list.")

    if len(messages) < 2:
        raise ValueError(
            "A conversation must contain at least two messages."
        )

    roles = set()

    for index, message in enumerate(messages):

        if not isinstance(message, dict):
            raise ValueError(
                f"Message at index {index} must be a dictionary."
            )

        role = message.get("role")
        content = message.get("content")

        if role not in VALID_ROLES:
            raise ValueError(
                f"Invalid role '{role}' at message index {index}."
            )

        if not isinstance(content, str):
            raise ValueError(
                f"Message content at index {index} must be a string."
            )

        if not content.strip():
            raise ValueError(
                f"Message content at index {index} cannot be empty."
            )

        roles.add(role)

    if "user" not in roles:
        raise ValueError("Conversation must contain a user message.")

    if "assistant" not in roles:
        raise ValueError(
            "Conversation must contain an assistant message."
        )


def normalize_sft_record(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Convert supported SFT formats into the canonical messages format.

    Supported formats:
        1. messages
        2. instruction/input/output
        3. prompt/completion

    Args:
        record: Raw dataset record.

    Returns:
        Normalized record containing a messages list.

    Raises:
        ValueError: If the record has an unsupported or invalid format.
    """

    if not isinstance(record, dict):
        raise ValueError("Dataset record must be a dictionary.")

    # Format 1: Conversation/messages format.
    if "messages" in record:

        messages = record["messages"]

        if not isinstance(messages, list):
            raise ValueError("'messages' must be a list.")

        normalized_messages = []

        for message in messages:

            if not isinstance(message, dict):
                raise ValueError(
                    "Every message must be a dictionary."
                )

            normalized_messages.append(
                {
                    "role": message.get("role"),
                    "content": message.get("content"),
                }
            )

    # Format 2: Instruction/input/output format.
    elif "instruction" in record and (
        "output" in record or "response" in record
    ):

        instruction = record["instruction"]
        additional_input = record.get(
            "input",
            record.get("context", ""),
        )
        output = record.get("output", record.get("response"))

        if not isinstance(instruction, str):
            raise ValueError("'instruction' must be a string.")

        if not isinstance(additional_input, str):
            raise ValueError("'input/context' must be a string.")

        if not isinstance(output, str):
            raise ValueError("'output/response' must be a string.")

        user_content = instruction.strip()

        if additional_input.strip():
            user_content = (
                f"{user_content}\n\nContext:\n{additional_input.strip()}"
            )

        normalized_messages = [
            {
                "role": "user",
                "content": user_content,
            },
            {
                "role": "assistant",
                "content": output.strip(),
            },
        ]

    # Format 3: Prompt/completion format.
    elif "prompt" in record and "completion" in record:

        prompt = record["prompt"]
        completion = record["completion"]

        if not isinstance(prompt, str):
            raise ValueError("'prompt' must be a string.")

        if not isinstance(completion, str):
            raise ValueError("'completion' must be a string.")

        normalized_messages = [
            {
                "role": "user",
                "content": prompt,
            },
            {
                "role": "assistant",
                "content": completion,
            },
        ]

    else:
        raise ValueError(
            "Unsupported SFT format. Expected messages, "
            "instruction/output, or prompt/completion."
        )

    normalized_record = {
        "messages": normalized_messages
    }

    validate_sft_record(normalized_record)

    return normalized_record



def normalize_sft_dataset(dataset: Dataset) -> Dataset:
    """Normalize every example in a Hugging Face dataset.

    Original dataset columns are replaced with the canonical messages
    column.

    Args:
        dataset: Raw Hugging Face dataset.

    Returns:
        Normalized Hugging Face dataset.
    """

    logger.info(
        "Normalizing SFT dataset | examples={}",
        len(dataset),
    )

    normalized_records = []

    for index, record in enumerate(dataset):

        try:
            normalized_record = normalize_sft_record(dict(record))
            normalized_records.append(normalized_record)

        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(
                f"Invalid SFT example at index {index}: {error}"
            ) from error

    normalized_dataset = Dataset.from_list(normalized_records)

    logger.success(
        "SFT normalization completed | examples={}",
        len(normalized_dataset),
    )

    return normalized_dataset


def select_dataset_subset(
    dataset: Dataset,
    max_samples: int | None,
    seed: int,
) -> Dataset:
    """Shuffle a dataset and optionally select a smaller subset.

    Args:
        dataset: Input Hugging Face dataset.
        max_samples: Maximum number of examples to select.
        seed: Random seed for reproducibility.

    Returns:
        Shuffled or subsetted dataset.
    """

    dataset = dataset.shuffle(seed=seed)

    if max_samples is not None:
        sample_count = min(max_samples, len(dataset))
        dataset = dataset.select(range(sample_count))

    return dataset


def split_sft_dataset(
    dataset: DatasetDict,
    config: SFTDataConfig,
) -> tuple[Dataset, Dataset]:
    """Create training and validation splits.

    Uses an existing validation split when available. Otherwise,
    creates a validation split from the training data.

    Args:
        dataset: Hugging Face DatasetDict.
        config: SFT data configuration.

    Returns:
        Tuple containing training and validation datasets.
    """

    if config.train_split not in dataset:
        raise ValueError(
            f"Training split '{config.train_split}' not found. "
            f"Available splits: {list(dataset.keys())}"
        )

    train_dataset = dataset[config.train_split]

    if config.validation_split in dataset:

        val_dataset = dataset[config.validation_split]

        logger.info(
            "Using existing validation split '{}'.",
            config.validation_split,
        )

    else:

        if len(train_dataset) < 2:
            raise ValueError(
                "At least two training examples are required "
                "to create a validation split."
            )

        logger.info(
            "Validation split not found. Creating one using ratio={}.",
            config.validation_ratio,
        )

        split_dataset = train_dataset.train_test_split(
            test_size=config.validation_ratio,
            seed=config.random_seed,
        )

        train_dataset = split_dataset["train"]
        val_dataset = split_dataset["test"]

    return train_dataset, val_dataset


def load_sft_datasets(
    config: SFTDataConfig,
) -> tuple[Dataset, Dataset]:
    """Load, split, normalize, and subset an SFT dataset.

    Args:
        config: SFT data configuration.

    Returns:
        Tuple containing normalized training and validation datasets.
    """

    if not config.dataset_name:
        raise ValueError(
            "dataset_name must be provided in SFTDataConfig."
        )

    logger.info(
        "Loading SFT dataset: {}",
        config.dataset_name,
    )

    raw_dataset = load_dataset(config.dataset_name)

    if not isinstance(raw_dataset, DatasetDict):
        raise TypeError(
            "Expected load_dataset() to return a DatasetDict."
        )

    train_dataset, val_dataset = split_sft_dataset(
        raw_dataset,
        config,
    )

    train_dataset = select_dataset_subset(
        train_dataset,
        config.max_train_samples,
        config.random_seed,
    )

    val_dataset = select_dataset_subset(
        val_dataset,
        config.max_val_samples,
        config.random_seed,
    )

    train_dataset = normalize_sft_dataset(train_dataset)
    val_dataset = normalize_sft_dataset(val_dataset)

    logger.info(
        "SFT dataset preparation summary | train={} | validation={}",
        len(train_dataset),
        len(val_dataset),
    )

    return train_dataset, val_dataset


def save_processed_sft_dataset(
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: SFTDataConfig,
) -> tuple[Path, Path]:
    """Save processed training and validation datasets to disk.

    Args:
        train_dataset: Normalized training dataset.
        val_dataset: Normalized validation dataset.
        config: SFT data configuration.

    Returns:
        Tuple containing training and validation output paths.
    """

    train_path = config.train_output_dir
    val_path = config.val_output_dir

    train_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Saving SFT training dataset: {}", train_path)
    train_dataset.save_to_disk(str(train_path))

    logger.info("Saving SFT validation dataset: {}", val_path)
    val_dataset.save_to_disk(str(val_path))

    logger.success("Processed SFT datasets saved successfully.")

    return train_path, val_path


def load_processed_sft_dataset(
    config: SFTDataConfig,
) -> tuple[Dataset, Dataset]:
    """Load previously processed SFT datasets from disk.

    Args:
        config: SFT data configuration.

    Returns:
        Tuple containing training and validation datasets.
    """

    train_path = config.train_output_dir
    val_path = config.val_output_dir

    if not train_path.exists():
        raise FileNotFoundError(
            f"SFT training dataset not found: {train_path}"
        )

    if not val_path.exists():
        raise FileNotFoundError(
            f"SFT validation dataset not found: {val_path}"
        )

    train_dataset = load_from_disk(str(train_path))
    val_dataset = load_from_disk(str(val_path))

    logger.success(
        "Processed SFT datasets loaded | train={} | validation={}",
        len(train_dataset),
        len(val_dataset),
    )

    return train_dataset, val_dataset
