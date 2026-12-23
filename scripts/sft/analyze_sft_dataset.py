
"""
Analyze the SFT training and validation datasets.

Provides dataset statistics, token-length analysis, response quality
checks, duplicate detection, and representative conversation samples.
"""

import json
import random
import statistics
from collections import Counter
from pathlib import Path

from datasets import load_from_disk
from loguru import logger
from transformers import AutoTokenizer


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

TRAIN_PATH = Path("artifacts/processed/sft/train")
VAL_PATH = Path("artifacts/processed/sft/val")

TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

MAX_SEQ_LEN = 512
NUM_SAMPLES = 10
RANDOM_SEED = 42

OUTPUT_PATH = Path("artifacts/evaluation/sft_dataset_analysis.json")


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def percentile(values, percentage):
    """Calculate a percentile from a list of numeric values."""

    if not values:
        return 0

    sorted_values = sorted(values)

    index = int((percentage / 100) * (len(sorted_values) - 1))

    return sorted_values[index]


def calculate_statistics(values):
    """Calculate descriptive statistics for numeric values."""

    if not values:
        return {}

    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
    }


def tokenize_length(tokenizer, text):
    """Return the number of tokens in a text."""

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
        )
    )


def get_messages(example):
    """Extract and validate conversation messages."""

    messages = example.get("messages")

    if not isinstance(messages, list):
        return None

    return messages


# ---------------------------------------------------------
# Dataset Analysis
# ---------------------------------------------------------

def analyze_dataset(dataset, tokenizer, dataset_name):
    """Analyze one SFT dataset split."""

    logger.info("Analyzing {} dataset...", dataset_name)

    total_examples = len(dataset)

    user_lengths = []
    assistant_lengths = []
    total_lengths = []

    assistant_char_lengths = []
    user_char_lengths = []

    empty_responses = []
    short_responses = []
    long_sequences = []

    duplicate_prompts = Counter()

    role_counts = Counter()

    invalid_examples = []

    total_user_tokens = 0
    total_assistant_tokens = 0

    samples = []

    for index, example in enumerate(dataset):

        messages = get_messages(example)

        if messages is None:
            invalid_examples.append(index)
            continue

        user_messages = []
        assistant_messages = []

        conversation_text = []

        for message in messages:

            role = message.get("role")
            content = message.get("content", "")

            role_counts[role] += 1

            if not isinstance(content, str):
                invalid_examples.append(index)
                continue

            conversation_text.append(content)

            if role == "user":
                user_messages.append(content)

            elif role == "assistant":
                assistant_messages.append(content)

        if not user_messages or not assistant_messages:
            invalid_examples.append(index)
            continue

        user_text = "\n".join(user_messages)
        assistant_text = "\n".join(assistant_messages)

        user_tokens = tokenize_length(
            tokenizer,
            user_text,
        )

        assistant_tokens = tokenize_length(
            tokenizer,
            assistant_text,
        )

        full_text = "\n".join(conversation_text)

        total_tokens = tokenize_length(
            tokenizer,
            full_text,
        )

        # Store lengths
        user_lengths.append(user_tokens)
        assistant_lengths.append(assistant_tokens)
        total_lengths.append(total_tokens)

        user_char_lengths.append(len(user_text))
        assistant_char_lengths.append(len(assistant_text))

        total_user_tokens += user_tokens
        total_assistant_tokens += assistant_tokens

        # Empty responses
        if not assistant_text.strip():
            empty_responses.append(index)

        # Unusually short responses
        if assistant_tokens <= 3:
            short_responses.append({
                "index": index,
                "response": assistant_text,
                "tokens": assistant_tokens,
            })

        # Overlength sequences
        if total_tokens > MAX_SEQ_LEN:
            long_sequences.append({
                "index": index,
                "tokens": total_tokens,
            })

        # Duplicate prompts
        duplicate_prompts[user_text.strip()] += 1

        # Representative samples
        if len(samples) < NUM_SAMPLES:
            samples.append({
                "index": index,
                "user": user_text[:500],
                "assistant": assistant_text[:500],
                "user_tokens": user_tokens,
                "assistant_tokens": assistant_tokens,
                "total_tokens": total_tokens,
            })

    duplicate_count = sum(
        count - 1
        for count in duplicate_prompts.values()
        if count > 1
    )

    duplicate_examples = [
        {
            "prompt": prompt[:300],
            "count": count,
        }
        for prompt, count in duplicate_prompts.items()
        if count > 1
    ]

    results = {
        "dataset_name": dataset_name,
        "total_examples": total_examples,
        "valid_examples": len(total_lengths),
        "invalid_examples": invalid_examples,

        "role_counts": dict(role_counts),

        "user_token_statistics": calculate_statistics(
            user_lengths
        ),

        "assistant_token_statistics": calculate_statistics(
            assistant_lengths
        ),

        "total_sequence_statistics": calculate_statistics(
            total_lengths
        ),

        "user_character_statistics": calculate_statistics(
            user_char_lengths
        ),

        "assistant_character_statistics": calculate_statistics(
            assistant_char_lengths
        ),

        "assistant_to_user_token_ratio": round(
            total_assistant_tokens / max(total_user_tokens, 1),
            4,
        ),

        "overlength_examples": {
            "count": len(long_sequences),
            "examples": long_sequences[:20],
        },

        "empty_responses": empty_responses,

        "short_responses": {
            "count": len(short_responses),
            "examples": short_responses[:20],
        },

        "duplicate_prompts": {
            "unique_duplicate_prompts": len(duplicate_examples),
            "total_duplicate_occurrences": duplicate_count,
            "examples": duplicate_examples[:20],
        },

        "samples": samples,
    }

    logger.success(
        "{} analysis completed | Examples={} | "
        "Valid={} | Overlength={} | Short Responses={}",
        dataset_name,
        total_examples,
        len(total_lengths),
        len(long_sequences),
        len(short_responses),
    )

    return results


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    """Load tokenizer and datasets, then generate analysis."""

    random.seed(RANDOM_SEED)

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    if not VAL_PATH.exists():
        raise FileNotFoundError(VAL_PATH)

    logger.info("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_NAME,
        use_fast=True,
    )

    logger.info("Loading SFT datasets...")

    train_dataset = load_from_disk(str(TRAIN_PATH))
    val_dataset = load_from_disk(str(VAL_PATH))

    logger.info(
        "Dataset sizes | Train={} | Validation={}",
        len(train_dataset),
        len(val_dataset),
    )

    logger.info(
        "Dataset columns | Train={} | Validation={}",
        train_dataset.column_names,
        val_dataset.column_names,
    )

    train_results = analyze_dataset(
        train_dataset,
        tokenizer,
        "train",
    )

    val_results = analyze_dataset(
        val_dataset,
        tokenizer,
        "validation",
    )

    results = {
        "configuration": {
            "tokenizer": TOKENIZER_NAME,
            "max_seq_len": MAX_SEQ_LEN,
        },
        "train": train_results,
        "validation": val_results,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.success(
        "SFT dataset analysis completed | Output={}",
        OUTPUT_PATH,
    )

    # Important summary
    logger.info("========== SUMMARY ==========")

    for name, result in [
        ("TRAIN", train_results),
        ("VALIDATION", val_results),
    ]:

        logger.info(
            "{} | Examples={} | Mean Sequence Length={} | "
            "Mean Assistant Length={} | Overlength={} | "
            "Short Responses={}",
            name,
            result["total_examples"],
            result["total_sequence_statistics"].get("mean", 0),
            result["assistant_token_statistics"].get("mean", 0),
            result["overlength_examples"]["count"],
            result["short_responses"]["count"],
        )


if __name__ == "__main__":
    main()
