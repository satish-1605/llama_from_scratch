
import torch
import torch.nn as nn
import pytest

from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

from src.models.loss import CausalLMLoss
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.training.validation import evaluate_model


class DummyLanguageModel(nn.Module):
    """Small language model used for checkpoint and validation tests."""

    def __init__(self, vocab_size=16, hidden_size=8):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids):
        """Return logits with shape [B, T, V]."""

        return self.output(self.embedding(input_ids))


@pytest.fixture
def setup_components():
    """Create model, optimizer, scheduler and validation loader."""

    torch.manual_seed(42)

    model = DummyLanguageModel()

    optimizer = AdamW(model.parameters(), lr=3e-4)

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: 1.0,
    )

    input_ids = torch.randint(0, 16, (10, 6))
    labels = torch.randint(0, 16, (10, 6))

    labels[0, :2] = -100

    dataset = TensorDataset(input_ids, labels)

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        drop_last=False,
    )

    return model, optimizer, scheduler, loader


def test_checkpoint_save_and_load(tmp_path, setup_components):
    """Verify model and optimizer states are restored."""

    model, optimizer, scheduler, _ = setup_components

    checkpoint_path = tmp_path / "latest.pt"

    save_checkpoint(
        path=str(checkpoint_path),
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=25,
        best_val_loss=2.5,
        config={"test": True},
    )

    expected_parameters = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    new_model = DummyLanguageModel()
    new_optimizer = AdamW(new_model.parameters(), lr=3e-4)

    new_scheduler = LambdaLR(
        new_optimizer,
        lr_lambda=lambda step: 1.0,
    )

    metadata = load_checkpoint(
        path=str(checkpoint_path),
        model=new_model,
        optimizer=new_optimizer,
        scheduler=new_scheduler,
        device="cpu",
        restore_rng=False,
    )

    assert metadata["global_step"] == 25
    assert metadata["best_val_loss"] == 2.5
    assert metadata["config"] == {"test": True}

    for expected, actual in zip(
        expected_parameters,
        new_model.parameters(),
    ):
        assert torch.equal(expected, actual)


def test_checkpoint_missing_file(tmp_path, setup_components):
    """Verify loading a missing checkpoint raises an error."""

    model, optimizer, scheduler, _ = setup_components

    with pytest.raises(FileNotFoundError):
        load_checkpoint(
            path=str(tmp_path / "missing.pt"),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )


def test_validation_returns_finite_metrics(setup_components):
    """Verify validation loss and perplexity are finite."""

    model, _, _, loader = setup_components

    metrics = evaluate_model(
        model=model,
        val_loader=loader,
        criterion=CausalLMLoss(),
        device=torch.device("cpu"),
    )

    assert torch.isfinite(torch.tensor(metrics["val_loss"]))
    assert torch.isfinite(torch.tensor(metrics["perplexity"]))
    assert metrics["valid_tokens"] > 0
    assert metrics["batches"] == len(loader)


def test_validation_respects_max_batches(setup_components):
    """Verify validation evaluates only the requested batch count."""

    model, _, _, loader = setup_components

    metrics = evaluate_model(
        model=model,
        val_loader=loader,
        criterion=CausalLMLoss(),
        device=torch.device("cpu"),
        max_batches=1,
    )

    assert metrics["batches"] == 1


def test_validation_restores_training_mode(setup_components):
    """Verify validation restores the model's original training mode."""

    model, _, _, loader = setup_components

    model.train()

    evaluate_model(
        model=model,
        val_loader=loader,
        criterion=CausalLMLoss(),
        device=torch.device("cpu"),
    )

    assert model.training is True


def test_validation_preserves_eval_mode(setup_components):
    """Verify an initially evaluated model remains in eval mode."""

    model, _, _, loader = setup_components

    model.eval()

    evaluate_model(
        model=model,
        val_loader=loader,
        criterion=CausalLMLoss(),
        device=torch.device("cpu"),
    )

    assert model.training is False


def test_validation_rejects_empty_loader(setup_components):
    """Verify validation raises an error for an empty loader."""

    model, _, _, _ = setup_components

    empty_dataset = TensorDataset(
        torch.empty((0, 6), dtype=torch.long),
        torch.empty((0, 6), dtype=torch.long),
    )

    empty_loader = DataLoader(
        empty_dataset,
        batch_size=4,
    )

    with pytest.raises(RuntimeError, match="valid target tokens"):
        evaluate_model(
            model=model,
            val_loader=empty_loader,
            criterion=CausalLMLoss(),
            device=torch.device("cpu"),
        )
