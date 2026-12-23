
"""Entry point for reward model training."""

import torch

from torch.utils.data import DataLoader
from loguru import logger

from configs.model_config import ModelConfig

from src.models.llama import Llamma
from src.data.reward_dataset import (
    RewardPreferenceDataset,
    RewardPreferenceCollator,
)
from src.training.reward_checkpoint import initialize_reward_model
from src.training.reward_trainer import RewardTrainer
from src.tokenizer.hf_tokenizer import HFTokenizer
from configs.model_config import ModelConfig


SFT_CHECKPOINT = "artifacts/checkpoints/sft/best.pt"

PREFERENCE_TRAIN = "artifacts/preference/processed/train.jsonl"
PREFERENCE_VAL = "artifacts/preference/processed/val.jsonl"

OUTPUT_DIR = "artifacts/checkpoints/reward_model"

BATCH_SIZE = 2
EPOCHS = 3
LEARNING_RATE = 1e-5
MAX_SEQ_LEN = 512


def main() -> None:
    """Initialize datasets, model, optimizer and reward trainer."""

    logger.info("Starting reward model training.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    config = ModelConfig()
    backbone = Llamma(config=config)

    reward_model = initialize_reward_model(
        sft_checkpoint_path=SFT_CHECKPOINT,
        backbone=backbone,
        device=device,
    )

    TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    model_config = ModelConfig()

    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=model_config.vocab_size,
    )

    pad_token_id = tokenizer.tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
        pad_token_id = 0

    collator = RewardPreferenceCollator(
        pad_token_id=pad_token_id,
        max_seq_len=MAX_SEQ_LEN,
    )

    train_dataset = RewardPreferenceDataset(
        PREFERENCE_TRAIN
    )

    val_dataset = RewardPreferenceDataset(
        PREFERENCE_VAL
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    optimizer_parameters = [
        parameter
        for name, parameter in reward_model.named_parameters()
        if not name.startswith("backbone.lm_head.")
    ]

    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=LEARNING_RATE,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )

    trainer = RewardTrainer(
        model=reward_model,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=OUTPUT_DIR,
        max_grad_norm=1.0,
    )

    history = trainer.fit(epochs=EPOCHS)

    logger.success(
        "Reward training finished | History={}",
        history,
    )


if __name__ == "__main__":
    main()
