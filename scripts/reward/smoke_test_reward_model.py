
"""Run a limited end-to-end reward model training experiment."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from loguru import logger

from configs.model_config import ModelConfig

from src.models.llama import Llamma
from src.tokenizer.hf_tokenizer import HFTokenizer

from src.data.reward_dataset import (
    RewardPreferenceDataset,
    RewardPreferenceCollator,
)

from src.training.reward_checkpoint import initialize_reward_model
from src.training.reward_trainer import RewardTrainer


SFT_CHECKPOINT = Path("artifacts/checkpoints/sft/best.pt")

TRAIN_PATH = Path("artifacts/preference/processed/train.jsonl")
VAL_PATH = Path("artifacts/preference/processed/val.jsonl")

OUTPUT_DIR = Path("artifacts/checkpoints/reward_model_smoke")

TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

BATCH_SIZE = 2
SMOKE_STEPS = 20
MAX_SEQ_LEN = 512
LEARNING_RATE = 1e-5


def main() -> None:
    """Execute a limited reward model training experiment."""

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("Starting reward model smoke test | Device={}", device)

    # 1. Validate artifacts
    for path in (SFT_CHECKPOINT, TRAIN_PATH, VAL_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required artifact missing: {path}")

    # 2. Initialize architecture
    model_config = ModelConfig()
    backbone = Llamma(config=model_config)

    # 3. Load SFT weights
    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=model_config.vocab_size,
    )

    pad_token_id = tokenizer.tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    reward_model = initialize_reward_model(
        sft_checkpoint_path=SFT_CHECKPOINT,
        backbone=backbone,
        device=device,
    )

    # 4. Load datasets
    train_dataset = RewardPreferenceDataset(TRAIN_PATH)
    val_dataset = RewardPreferenceDataset(VAL_PATH)

    logger.info(
        "Dataset sizes | Train={} | Validation={}",
        len(train_dataset),
        len(val_dataset),
    )

    # 5. Limit training to 20 optimizer steps
    train_examples = min(
        len(train_dataset),
        SMOKE_STEPS * BATCH_SIZE,
    )

    smoke_train_dataset = Subset(
        train_dataset,
        range(train_examples),
    )

    smoke_val_dataset = Subset(
        val_dataset,
        range(min(len(val_dataset), 20)),
    )

    collator = RewardPreferenceCollator(
        pad_token_id=pad_token_id,
        max_seq_len=MAX_SEQ_LEN,
    )

    train_loader = DataLoader(
        smoke_train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        smoke_val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    # 6. Optimizer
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

    # 7. Trainer
    trainer = RewardTrainer(
        model=reward_model,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=OUTPUT_DIR,
        max_grad_norm=1.0,
    )

    # 8. Run training
    history = trainer.fit(epochs=1)

    # 9. Verify optimizer steps
    expected_steps = len(train_loader)

    assert trainer.global_step == expected_steps

    if expected_steps < SMOKE_STEPS:
        logger.warning(
            "Dataset contains fewer than {} smoke batches. "
            "Completed {} steps.",
            SMOKE_STEPS,
            expected_steps,
        )

    assert (OUTPUT_DIR / "latest.pt").is_file()
    assert (OUTPUT_DIR / "best.pt").is_file()

    logger.success(
        "Smoke test completed | Steps={} | History={}",
        trainer.global_step,
        history,
    )


if __name__ == "__main__":
    main()
