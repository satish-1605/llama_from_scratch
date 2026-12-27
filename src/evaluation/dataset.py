
"""JSONL dataset loading utilities for LLM evaluation."""

import json
from pathlib import Path
from typing import TypeVar

from src.evaluation.schema import (
    EvaluationCategory,
    EvaluationMetric,
    EvaluationSample,
    LanguageModelingSample,
    PreferenceEvaluationSample,
)


T = TypeVar(
    "T",
    EvaluationSample,
    LanguageModelingSample,
    PreferenceEvaluationSample,
)


def load_jsonl(
    file_path: str | Path,
    sample_type: type[T],
) -> list[T]:
    """Load and validate a JSONL evaluation dataset.

    Args:
        file_path: Path to the JSONL dataset.
        sample_type: Dataclass type used to construct each sample.

    Returns:
        A list of validated evaluation samples.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If the file is empty, contains invalid JSON,
            duplicate IDs, or invalid sample data.
        TypeError: If the supplied sample_type is unsupported.
    """

    supported_types = {
        EvaluationSample,
        LanguageModelingSample,
        PreferenceEvaluationSample,
    }

    if sample_type not in supported_types:
        raise TypeError(f"Unsupported sample type: {sample_type}")

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    samples: list[T] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}, line {line_number}: {exc.msg}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object at {path}, "
                    f"line {line_number}."
                )

            try:
                if sample_type is EvaluationSample:
                    record["category"] = EvaluationCategory(
                        record["category"]
                    )
                    record["metric"] = EvaluationMetric(
                        record["metric"]
                    )

                sample = sample_type(**record)

            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid sample at {path}, line {line_number}: {exc}"
                ) from exc

            if sample.sample_id in seen_ids:
                raise ValueError(
                    f"Duplicate sample_id '{sample.sample_id}' "
                    f"at {path}, line {line_number}."
                )

            seen_ids.add(sample.sample_id)
            samples.append(sample)

    if not samples:
        raise ValueError(f"Dataset contains no samples: {path}")

    return samples


def load_benchmark_dataset(
    file_path: str | Path,
) -> list[EvaluationSample]:
    """Load the general-purpose benchmark dataset."""

    return load_jsonl(file_path, EvaluationSample)


def load_language_modeling_dataset(
    file_path: str | Path,
) -> list[LanguageModelingSample]:
    """Load the language modeling evaluation dataset."""

    return load_jsonl(file_path, LanguageModelingSample)


def load_preference_dataset(
    file_path: str | Path,
) -> list[PreferenceEvaluationSample]:
    """Load the preference evaluation dataset."""

    return load_jsonl(file_path, PreferenceEvaluationSample)
