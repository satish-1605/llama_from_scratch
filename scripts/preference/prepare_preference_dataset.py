
"""CLI for preparing preference optimization datasets."""

import argparse
from pathlib import Path

from loguru import logger

from src.preference.dataset import (
    load_processed_preference_jsonl,
    prepare_preference_dataset,
)
from src.tokenizer.hf_tokenizer import HFTokenizer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Prepare tokenized preference datasets "
            "for preference optimization."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "artifacts/preference/raw/preference_raw.jsonl"
        ),
        help="Path to raw preference JSONL.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "artifacts/preference/processed"
        ),
        help="Directory for processed train/validation datasets.",
    )

    parser.add_argument(
        "--tokenizer",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Hugging Face tokenizer model name.",
    )

    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.20,
        help="Fraction of prompt groups assigned to validation.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting.",
    )

    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=512,
        help="Maximum combined prompt and response length.",
    )

    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Disable duplicate preference-pair removal.",
    )

    return parser.parse_args()


def main() -> None:
    """Execute the preference dataset preparation pipeline."""

    args = parse_args()

    logger.info("Starting preference dataset preparation CLI.")

    logger.info("Input: {}", args.input)
    logger.info("Output: {}", args.output_dir)
    logger.info("Tokenizer: {}", args.tokenizer)

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Raw preference dataset not found: {args.input}"
        )

    if not 0.0 < args.validation_ratio < 1.0:
        raise ValueError(
            "validation_ratio must be between 0 and 1."
        )

    if args.max_seq_len < 2:
        raise ValueError(
            "max_seq_len must be at least 2."
        )

    tokenizer = HFTokenizer(
        model_name=args.tokenizer,
    )

    train_path, val_path = prepare_preference_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        tokenizer=tokenizer,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
        max_seq_len=args.max_seq_len,
        remove_duplicates=not args.keep_duplicates,
    )

    # Reload saved datasets to verify persistence.
    train_records = load_processed_preference_jsonl(
        train_path
    )

    val_records = load_processed_preference_jsonl(
        val_path
    )

    logger.success(
        "Preference dataset preparation successful."
    )

    logger.info(
        "Final dataset statistics | train={} | validation={} | total={}",
        len(train_records),
        len(val_records),
        len(train_records) + len(val_records),
    )

    logger.info("Training dataset: {}", train_path)
    logger.info("Validation dataset: {}", val_path)


if __name__ == "__main__":
    main()
