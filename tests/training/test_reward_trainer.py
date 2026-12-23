
"""Tests for reward model trainer."""

import torch
import pytest

from torch.utils.data import DataLoader, Dataset

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.reward_model import RewardModel
from src.data.reward_dataset import RewardPreferenceCollator
from src.training.reward_trainer import RewardTrainer


class DummyPreferenceDataset(Dataset):
    """Small preference dataset for trainer testing."""

    def __len__(self):
        """Return dataset length."""
        return 4

    def __getitem__(self, index):
        """Return a synthetic preference example."""
        return {
            "id": str(index),
            "chosen_input_ids": [10, 11, 12, 2],
            "rejected_input_ids": [10, 13, 2],
        }


def build_trainer(tmp_path):
    """Create a small reward trainer for tests."""
    config = ModelConfig()
    backbone = Llamma(config=config)
    model = RewardModel(backbone)

    dataset = DummyPreferenceDataset()

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=RewardPreferenceCollator(pad_token_id=0),
    )

    optimizer_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("backbone.lm_head.")
    ]

    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=1e-5,
    )

    return RewardTrainer(
        model=model,
        optimizer=optimizer,
        train_loader=loader,
        val_loader=loader,
        device="cpu",
        checkpoint_dir=tmp_path,
    )


def test_reward_trainer_train_epoch(tmp_path):
    """Verify one training epoch completes."""
    trainer = build_trainer(tmp_path)

    metrics = trainer.train_epoch()

    assert metrics["loss"] >= 0
    assert 0 <= metrics["preference_accuracy"] <= 1
    assert trainer.global_step == 2


def test_reward_trainer_evaluate(tmp_path):
    """Verify validation metrics are returned."""
    trainer = build_trainer(tmp_path)

    metrics = trainer.evaluate()

    assert metrics["loss"] >= 0
    assert 0 <= metrics["preference_accuracy"] <= 1


def test_reward_trainer_checkpoint_save(tmp_path):
    """Verify reward checkpoint is saved correctly."""
    trainer = build_trainer(tmp_path)

    path = trainer.save_checkpoint(
        filename="test.pt",
        epoch=1,
    )

    assert path.exists()

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint
    assert checkpoint["epoch"] == 1


def test_reward_trainer_rejects_invalid_epochs(tmp_path):
    """Verify invalid epoch count is rejected."""
    trainer = build_trainer(tmp_path)

    with pytest.raises(ValueError):
        trainer.fit(epochs=0)


def test_reward_trainer_fit(tmp_path):
    """Verify complete train and validation cycle."""
    trainer = build_trainer(tmp_path)

    history = trainer.fit(epochs=2)

    assert len(history) == 2
    assert (tmp_path / "latest.pt").exists()
    assert (tmp_path / "best.pt").exists()
