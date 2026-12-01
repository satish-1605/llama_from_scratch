import pytest
import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

from configs.train_config import TrainConfig
from src.training.trainer import Trainer


# -------------------------------------------------
# Fixtures
# -------------------------------------------------

class DummyLanguageModel(nn.Module):
    """Small decoder-like model for Trainer testing."""

    def __init__(self, vocab_size=32):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, 16)
        self.output = nn.Linear(16, vocab_size)

    def forward(self, input_ids):
        """Return vocabulary logits."""

        x = self.embedding(input_ids)
        return self.output(x)


@pytest.fixture
def training_setup():

    torch.manual_seed(42)

    vocab_size = 32
    batch_size = 4
    seq_len = 8

    model = DummyLanguageModel(vocab_size)

    input_ids = torch.randint(
        0, vocab_size, (16, seq_len)
    )

    labels = torch.randint(
        0, vocab_size, (16, seq_len)
    )

    dataset = TensorDataset(input_ids, labels)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    config = TrainConfig(
        batch_size=batch_size,
        gradient_accumulation_step=2,
        learning_rate=3e-4,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        eps=1e-8,
        max_steps=3,
        warmup_steps=1,
        max_grad_norm=1.0,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
    )

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: 1.0,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=loader,
        config=config,
        scheduler=scheduler,
        device="cpu",
    )

    return trainer, model, input_ids, labels


# -------------------------------------------------
# Initialization tests
# -------------------------------------------------

def test_trainer_initialization(training_setup):

    trainer, model, _, _ = training_setup

    assert trainer.model is model
    assert trainer.global_step == 0
    assert trainer.device == torch.device("cpu")


def test_trainer_uses_causal_lm_loss(training_setup):

    trainer, _, _, _ = training_setup

    from src.models.loss import CausalLMLoss

    assert isinstance(trainer.criterion, CausalLMLoss)


# -------------------------------------------------
# Batch preparation tests
# -------------------------------------------------

def test_prepare_batch_shapes(training_setup):

    trainer, _, input_ids, labels = training_setup

    prepared_input, prepared_labels = trainer._prepare_batch(
        (input_ids[:4], labels[:4])
    )

    assert prepared_input.shape == (4, 8)
    assert prepared_labels.shape == (4, 8)


def test_prepare_batch_does_not_shift_labels(training_setup):

    trainer, _, input_ids, labels = training_setup

    prepared_input, prepared_labels = trainer._prepare_batch(
        (input_ids[:4], labels[:4])
    )

    assert torch.equal(prepared_input, input_ids[:4])
    assert torch.equal(prepared_labels, labels[:4])


def test_prepare_batch_moves_to_device(training_setup):

    trainer, _, input_ids, labels = training_setup

    x, y = trainer._prepare_batch(
        (input_ids[:4], labels[:4])
    )

    assert x.device == trainer.device
    assert y.device == trainer.device


def test_prepare_batch_invalid_format(training_setup):

    trainer, _, _, _ = training_setup

    with pytest.raises(TypeError):
        trainer._prepare_batch(torch.ones(4, 8))


def test_prepare_batch_invalid_shape(training_setup):

    trainer, _, _, _ = training_setup

    with pytest.raises(ValueError):
        trainer._prepare_batch(
            (torch.ones(4, 8), torch.ones(4, 7))
        )


def test_prepare_batch_invalid_dimension(training_setup):

    trainer, _, _, _ = training_setup

    with pytest.raises(ValueError):
        trainer._prepare_batch(
            (torch.ones(4, 8, 2), torch.ones(4, 8, 2))
        )


# -------------------------------------------------
# Training tests
# -------------------------------------------------

def test_train_updates_parameters(training_setup):

    trainer, model, _, _ = training_setup

    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    trainer.train()

    after = list(model.parameters())

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, after)
    )


def test_global_step_increment(training_setup):

    trainer, _, _, _ = training_setup

    trainer.train()

    assert trainer.global_step == trainer.config.max_steps


def test_train_returns_correct_number_of_losses(training_setup):

    trainer, _, _, _ = training_setup

    losses = trainer.train()

    assert len(losses) == trainer.config.max_steps


def test_training_losses_are_finite(training_setup):

    trainer, _, _, _ = training_setup

    losses = trainer.train()

    assert all(
        torch.isfinite(torch.tensor(loss))
        for loss in losses
    )


def test_scheduler_steps_once_per_optimizer_update(training_setup):

    trainer, _, _, _ = training_setup

    initial_scheduler_step = trainer.scheduler.last_epoch

    trainer.train()

    expected_steps = trainer.config.max_steps

    assert (
        trainer.scheduler.last_epoch - initial_scheduler_step
        == expected_steps
    )


def test_empty_dataloader(training_setup):

    trainer, _, _, _ = training_setup

    trainer.train_loader = DataLoader(
        TensorDataset(
            torch.empty(0, 8, dtype=torch.long),
            torch.empty(0, 8, dtype=torch.long),
        ),
        batch_size=4,
    )

    with pytest.raises(RuntimeError, match="empty"):
        trainer.train()


# -------------------------------------------------
# Configuration validation tests
# -------------------------------------------------

def test_invalid_max_steps(training_setup):

    trainer, _, _, _ = training_setup

    trainer.config.max_steps = 0

    # Constructor validates configuration.
    with pytest.raises(ValueError):
        Trainer(
            model=trainer.model,
            optimizer=trainer.optimizer,
            train_loader=trainer.train_loader,
            config=trainer.config,
        )


def test_invalid_gradient_accumulation(training_setup):

    trainer, _, _, _ = training_setup

    trainer.config.gradient_accumulation_step = 0

    with pytest.raises(ValueError):
        Trainer(
            model=trainer.model,
            optimizer=trainer.optimizer,
            train_loader=trainer.train_loader,
            config=trainer.config,
        )
