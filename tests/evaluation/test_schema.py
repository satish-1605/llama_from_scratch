
"""Unit tests for evaluation dataset schemas."""

import pytest

from src.evaluation.schema import (
    EvaluationCategory,
    EvaluationMetric,
    EvaluationSample,
    LanguageModelingSample,
    PreferenceEvaluationSample,
)


def test_valid_evaluation_sample():
    """Test creation of a valid benchmark sample."""

    sample = EvaluationSample(
        sample_id="eval_001",
        category=EvaluationCategory.GENERAL_KNOWLEDGE,
        prompt="What is machine learning?",
        metric=EvaluationMetric.QUALITATIVE,
    )

    assert sample.sample_id == "eval_001"
    assert sample.category == EvaluationCategory.GENERAL_KNOWLEDGE


def test_valid_language_modeling_sample():
    """Test creation of a valid language modeling sample."""

    sample = LanguageModelingSample(
        sample_id="lm_001",
        text="Language models predict the next token.",
    )

    assert sample.sample_id == "lm_001"


def test_valid_preference_sample():
    """Test creation of a valid preference evaluation sample."""

    sample = PreferenceEvaluationSample(
        sample_id="pref_001",
        prompt="Explain machine learning.",
        chosen="Machine learning allows systems to learn from data.",
        rejected="Machine learning is always random guessing.",
    )

    assert sample.chosen != sample.rejected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_id": ""},
        {"prompt": ""},
    ],
)
def test_invalid_evaluation_sample_strings(kwargs):
    """Test rejection of empty required benchmark fields."""

    values = {
        "sample_id": "eval_001",
        "category": EvaluationCategory.GENERAL_KNOWLEDGE,
        "prompt": "Explain AI.",
        "metric": EvaluationMetric.QUALITATIVE,
    }

    values.update(kwargs)

    with pytest.raises(ValueError):
        EvaluationSample(**values)


def test_invalid_category():
    """Test rejection of unsupported category values."""

    with pytest.raises(TypeError):
        EvaluationSample(
            sample_id="eval_001",
            category="unknown",
            prompt="Explain AI.",
            metric=EvaluationMetric.QUALITATIVE,
        )


@pytest.mark.parametrize(
    "metric",
    [
        EvaluationMetric.EXACT_MATCH,
        EvaluationMetric.TOKEN_F1,
        EvaluationMetric.ROUGE,
    ],
)
def test_reference_required_for_reference_metrics(metric):
    """Test that reference-based metrics require reference answers."""

    with pytest.raises(ValueError):
        EvaluationSample(
            sample_id="eval_001",
            category=EvaluationCategory.MATHEMATICS,
            prompt="What is 2 + 2?",
            metric=metric,
        )


def test_empty_language_modeling_text():
    """Test rejection of empty language modeling text."""

    with pytest.raises(ValueError):
        LanguageModelingSample(
            sample_id="lm_001",
            text="",
        )


def test_identical_preference_responses():
    """Test rejection of identical chosen and rejected responses."""

    with pytest.raises(ValueError):
        PreferenceEvaluationSample(
            sample_id="pref_001",
            prompt="Explain AI.",
            chosen="AI is artificial intelligence.",
            rejected="AI is artificial intelligence.",
        )


def test_invalid_metadata_type():
    """Test rejection of non-dictionary metadata."""

    with pytest.raises(TypeError):
        LanguageModelingSample(
            sample_id="lm_001",
            text="Sample text.",
            metadata="invalid",
        )


def test_invalid_string_type():
    """Test rejection of non-string prompt."""

    with pytest.raises(TypeError):
        EvaluationSample(
            sample_id="eval_001",
            category=EvaluationCategory.GENERAL_KNOWLEDGE,
            prompt=123,
            metric=EvaluationMetric.QUALITATIVE,
        )
