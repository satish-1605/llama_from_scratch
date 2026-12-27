
"""Data schemas for LLM evaluation datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EvaluationCategory(str, Enum):
    """Supported categories for instruction and generation evaluation."""

    GENERAL_KNOWLEDGE = "general_knowledge"
    INSTRUCTION_FOLLOWING = "instruction_following"
    REASONING = "reasoning"
    SUMMARIZATION = "summarization"
    MATHEMATICS = "mathematics"
    TEXT_GENERATION = "text_generation"


class EvaluationMetric(str, Enum):
    """Supported evaluation metrics for benchmark samples."""

    EXACT_MATCH = "exact_match"
    TOKEN_F1 = "token_f1"
    ROUGE = "rouge"
    QUALITATIVE = "qualitative"
    INSTRUCTION_COMPLIANCE = "instruction_compliance"


@dataclass
class EvaluationSample:
    """Represent one general-purpose benchmark evaluation sample."""

    sample_id: str
    category: EvaluationCategory
    prompt: str
    metric: EvaluationMetric
    reference: str | None = None
    expected_constraints: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the evaluation sample after initialization."""

        if not isinstance(self.sample_id, str):
            raise TypeError("sample_id must be a string.")

        if not isinstance(self.prompt, str):
            raise TypeError("prompt must be a string.")

        if not isinstance(self.category, EvaluationCategory):
            raise TypeError("category must be an EvaluationCategory.")

        if not isinstance(self.metric, EvaluationMetric):
            raise TypeError("metric must be an EvaluationMetric.")

        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty.")

        if not self.prompt.strip():
            raise ValueError("prompt cannot be empty.")

        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty.")

        if not isinstance(self.category, EvaluationCategory):
            raise TypeError("category must be an EvaluationCategory.")

        if not isinstance(self.metric, EvaluationMetric):
            raise TypeError("metric must be an EvaluationMetric.")

        if not self.prompt.strip():
            raise ValueError("prompt cannot be empty.")

        reference_metrics = {
            EvaluationMetric.EXACT_MATCH,
            EvaluationMetric.TOKEN_F1,
            EvaluationMetric.ROUGE,
        }

        if self.metric in reference_metrics:
            if self.reference is None or not self.reference.strip():
                raise ValueError(
                    f"reference is required for metric: {self.metric.value}"
                )

        if self.reference is not None and not isinstance(
            self.reference, str
        ):
            raise TypeError("reference must be a string or None.")

        if not isinstance(self.expected_constraints, dict):
            raise TypeError("expected_constraints must be a dictionary.")

        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary.")


@dataclass
class LanguageModelingSample:
    """Represent one text sample for language modeling evaluation."""

    sample_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the language modeling sample."""

        if not isinstance(self.sample_id, str):
            raise TypeError("sample_id must be a string.")

        if not isinstance(self.text, str):
            raise TypeError("text must be a string.")

        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty.")

        if not self.text.strip():
            raise ValueError("text cannot be empty.")

        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty.")

        if not self.text.strip():
            raise ValueError("text cannot be empty.")

        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary.")


@dataclass
class PreferenceEvaluationSample:
    """Represent a prompt with preferred and rejected responses."""

    sample_id: str
    prompt: str
    chosen: str
    rejected: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the preference evaluation sample."""

        for field_name in ("sample_id", "prompt", "chosen", "rejected"):
            value = getattr(self, field_name)

            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string.")

            if not value.strip():
                raise ValueError(f"{field_name} cannot be empty.")

        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty.")

        if not self.prompt.strip():
            raise ValueError("prompt cannot be empty.")

        if not self.chosen.strip():
            raise ValueError("chosen response cannot be empty.")

        if not self.rejected.strip():
            raise ValueError("rejected response cannot be empty.")

        if self.chosen.strip() == self.rejected.strip():
            raise ValueError(
                "chosen and rejected responses must be different."
            )

        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary.")
