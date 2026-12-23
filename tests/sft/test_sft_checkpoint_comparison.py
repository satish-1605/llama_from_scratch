
"""Unit tests for SFT checkpoint comparison utilities."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

import src.evaluation.sft_checkpoint_comparison as comparison


class DummyModel(nn.Module):
    """Minimal model used to test checkpoint loading."""

    def __init__(self, config=None):
        super().__init__()
        self.linear = nn.Linear(2, 2)


@pytest.fixture
def device():
    """Return the CPU device for deterministic unit tests."""

    return torch.device("cpu")


@pytest.fixture
def checkpoint_file(tmp_path):
    """Create a valid checkpoint containing model weights."""

    model = DummyModel()

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "global_step": 48,
        "best_val_loss": 6.892885,
    }

    path = tmp_path / "checkpoint.pt"

    torch.save(checkpoint, path)

    return path


def test_load_evaluation_model_success(
    monkeypatch,
    checkpoint_file,
    device,
):
    """Verify successful checkpoint loading and evaluation mode."""

    monkeypatch.setattr(
        comparison,
        "Llamma",
        DummyModel,
    )

    model, metadata = comparison.load_evaluation_model(
        checkpoint_path=checkpoint_file,
        device=device,
    )

    assert isinstance(model, DummyModel)
    assert model.training is False

    assert metadata["global_step"] == 48
    assert metadata["best_val_loss"] == pytest.approx(6.892885)
    assert metadata["checkpoint"] == str(checkpoint_file)


def test_load_evaluation_model_missing_checkpoint(
    tmp_path,
    device,
):
    """Verify that a missing checkpoint raises FileNotFoundError."""

    missing_path = tmp_path / "missing.pt"

    with pytest.raises(FileNotFoundError):
        comparison.load_evaluation_model(
            checkpoint_path=missing_path,
            device=device,
        )


def test_load_evaluation_model_missing_weights(
    monkeypatch,
    tmp_path,
    device,
):
    """Verify that missing model weights raise KeyError."""

    path = tmp_path / "invalid.pt"

    torch.save(
        {
            "global_step": 10,
            "best_val_loss": 2.5,
        },
        path,
    )

    monkeypatch.setattr(
        comparison,
        "Llamma",
        DummyModel,
    )

    with pytest.raises(
        KeyError,
        match="model_state_dict",
    ):
        comparison.load_evaluation_model(
            checkpoint_path=path,
            device=device,
        )


def test_evaluate_checkpoint_returns_metrics(
    monkeypatch,
    checkpoint_file,
    device,
):
    """Verify checkpoint evaluation returns expected metrics."""

    dummy_model = DummyModel()

    monkeypatch.setattr(
        comparison,
        "load_evaluation_model",
        lambda **kwargs: (
            dummy_model,
            {
                "checkpoint": str(checkpoint_file),
                "global_step": 48,
                "best_val_loss": 6.89,
            },
        ),
    )

    expected_metrics = {
        "val_loss": 6.5,
        "perplexity": 665.14,
        "valid_tokens": 1000,
        "batches": 5,
    }

    evaluate_mock = MagicMock(
        return_value=expected_metrics
    )

    monkeypatch.setattr(
        comparison,
        "evaluate_model",
        evaluate_mock,
    )

    result = comparison.evaluate_checkpoint(
        checkpoint_path=checkpoint_file,
        val_loader=MagicMock(),
        device=device,
    )

    assert result["val_loss"] == pytest.approx(6.5)
    assert result["perplexity"] == pytest.approx(665.14)
    assert result["valid_tokens"] == 1000
    assert result["batches"] == 5

    evaluate_kwargs = evaluate_mock.call_args.kwargs

    assert evaluate_kwargs["max_batches"] is None
    assert evaluate_kwargs["autocast_dtype"] is None


def test_compare_checkpoints_evaluates_all_checkpoints(
    monkeypatch,
    device,
):
    """Verify all named checkpoints are evaluated independently."""

    checkpoints = {
        "baseline": Path("baseline.pt"),
        "best_sft": Path("best.pt"),
        "final_sft": Path("latest.pt"),
    }

    expected_results = {
        name: {
            "checkpoint": str(path),
            "val_loss": 6.0,
            "perplexity": 403.4,
            "valid_tokens": 100,
            "batches": 2,
        }
        for name, path in checkpoints.items()
    }

    evaluate_mock = MagicMock(
        side_effect=[
            expected_results["baseline"],
            expected_results["best_sft"],
            expected_results["final_sft"],
        ]
    )

    monkeypatch.setattr(
        comparison,
        "evaluate_checkpoint",
        evaluate_mock,
    )

    results = comparison.compare_checkpoints(
        checkpoints=checkpoints,
        val_loader=MagicMock(),
        device=device,
    )

    assert list(results.keys()) == [
        "baseline",
        "best_sft",
        "final_sft",
    ]

    assert results == expected_results
    assert evaluate_mock.call_count == 3


def test_compare_checkpoints_rejects_empty_input(device):
    """Verify empty checkpoint configuration raises ValueError."""

    with pytest.raises(
        ValueError,
        match="At least one checkpoint",
    ):
        comparison.compare_checkpoints(
            checkpoints={},
            val_loader=MagicMock(),
            device=device,
        )
