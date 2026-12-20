
"""Prepare a small real-world SFT dataset for smoke testing."""

from loguru import logger

from configs.sft_config import SFTDataConfig
from src.data.sft_data import (
    load_processed_sft_dataset,
    load_sft_datasets,
    save_processed_sft_dataset,
)


def main() -> None:
    """Run the Dolly SFT data preparation smoke test."""

    config = SFTDataConfig(
        dataset_name="databricks/databricks-dolly-15k",
        train_split="train",
        validation_split="validation",
        validation_ratio=0.10,
        random_seed=42,
        max_train_samples=256,
        max_val_samples=64,
    )

    logger.info("Starting Dolly SFT smoke test.")

    # Download, split, subset, and normalize.
    train_dataset, val_dataset = load_sft_datasets(config)

    # Verify the normalized dataset structure.
    assert len(train_dataset) == 256
    assert len(val_dataset) == 64

    assert train_dataset.column_names == ["messages"]
    assert val_dataset.column_names == ["messages"]

    # Save processed datasets.
    train_path, val_path = save_processed_sft_dataset(
        train_dataset,
        val_dataset,
        config,
    )

    # Reload from disk.
    loaded_train, loaded_val = load_processed_sft_dataset(config)

    assert len(loaded_train) == 256
    assert len(loaded_val) == 64

    # Inspect one example.
    sample = loaded_train[0]

    assert len(sample["messages"]) >= 2

    logger.info("Sample conversation:")
    for message in sample["messages"]:
        logger.info(
            "{}: {}",
            message["role"],
            message["content"][:200],
        )

    logger.success(
        "Dolly SFT smoke test passed | train={} | val={}",
        len(loaded_train),
        len(loaded_val),
    )

    logger.info("Training data saved at: {}", train_path)
    logger.info("Validation data saved at: {}", val_path)


if __name__ == "__main__":
    main()
