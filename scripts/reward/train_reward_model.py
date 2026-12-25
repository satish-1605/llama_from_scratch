
"""Entry point for full GPU-based reward model training."""

from pathlib import Path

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


# --------------------------------------------------
# Paths
# --------------------------------------------------

SFT_CHECKPOINT = Path(
    "artifacts/checkpoints/sft/best.pt"
)

PREFERENCE_TRAIN = Path(
    "artifacts/preference/processed/train.jsonl"
)

PREFERENCE_VAL = Path(
    "artifacts/preference/processed/val.jsonl"
)

OUTPUT_DIR = Path(
    "artifacts/checkpoints/reward_model"
)


# --------------------------------------------------
# Training configuration
# --------------------------------------------------

TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

BATCH_SIZE = 8
EPOCHS = 3

LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01

MAX_SEQ_LEN = 512
MAX_GRAD_NORM = 1.0

NUM_WORKERS = 0
SEED = 42


def validate_paths() -> None:
    """Validate all required input files before training."""

    required_paths = [
        SFT_CHECKPOINT,
        PREFERENCE_TRAIN,
        PREFERENCE_VAL,
    ]

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    logger.success("All input files verified.")


def initialize_device() -> torch.device:
    """Initialize and validate the GPU training device."""

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Full GPU training requires CUDA."
        )

    device = torch.device("cuda:0")

    logger.info(
        "GPU selected | Device={} | Name={} | VRAM={:.2f} GB",
        device,
        torch.cuda.get_device_name(device),
        torch.cuda.get_device_properties(device).total_memory
        / (1024 ** 3),
    )

    if torch.cuda.is_bf16_supported():
        logger.info("GPU supports BF16, but this run uses FP32.")

    return device


def main() -> None:
    """Execute complete reward model training."""

    logger.info("Starting full Reward Model training.")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.set_float32_matmul_precision("high")

    validate_paths()

    device = initialize_device()

    # --------------------------------------------------
    # 1. Initialize base architecture
    # --------------------------------------------------

    model_config = ModelConfig()

    backbone = Llamma(
        config=model_config
    )

    # --------------------------------------------------
    # 2. Load SFT checkpoint and initialize reward model
    # --------------------------------------------------

    reward_model = initialize_reward_model(
        sft_checkpoint_path=str(SFT_CHECKPOINT),
        backbone=backbone,
        device=device,
    )

    reward_model.to(device)

    # --------------------------------------------------
    # 3. Initialize tokenizer
    # --------------------------------------------------

    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=model_config.vocab_size,
    )

    pad_token_id = tokenizer.tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    if pad_token_id is None:
        raise ValueError(
            "Tokenizer must provide a valid PAD or EOS token ID."
        )

    logger.info(
        "Tokenizer initialized | PAD token ID={}",
        pad_token_id,
    )

    # --------------------------------------------------
    # 4. Initialize collator
    # --------------------------------------------------

    collator = RewardPreferenceCollator(
        pad_token_id=pad_token_id,
        max_seq_len=MAX_SEQ_LEN,
    )

    # --------------------------------------------------
    # 5. Load processed datasets
    # --------------------------------------------------

    train_dataset = RewardPreferenceDataset(
        str(PREFERENCE_TRAIN)
    )

    val_dataset = RewardPreferenceDataset(
        str(PREFERENCE_VAL)
    )

    logger.info(
        "Preference datasets loaded | Train={} | Validation={}",
        len(train_dataset),
        len(val_dataset),
    )

    # --------------------------------------------------
    # 6. Initialize DataLoaders
    # --------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )

    logger.info(
        "DataLoaders initialized | Train batches={} | "
        "Validation batches={}",
        len(train_loader),
        len(val_loader),
    )

    # --------------------------------------------------
    # 7. Initialize optimizer
    # --------------------------------------------------

    optimizer_parameters = [
        parameter
        for name, parameter in reward_model.named_parameters()
        if parameter.requires_grad
        and not name.startswith("backbone.lm_head.")
    ]

    if not optimizer_parameters:
        raise RuntimeError(
            "No trainable Reward Model parameters found."
        )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in optimizer_parameters
    )

    logger.info(
        "Trainable parameters={:,} ({:.3f} M)",
        trainable_parameters,
        trainable_parameters / 1e6,
    )

    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )

    # --------------------------------------------------
    # 8. Initialize Reward Trainer
    # --------------------------------------------------

    trainer = RewardTrainer(
        model=reward_model,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=OUTPUT_DIR,
        max_grad_norm=MAX_GRAD_NORM,
    )

    # --------------------------------------------------
    # 9. Start full training
    # --------------------------------------------------

    logger.info(
        "Reward training configuration | "
        "Epochs={} | Batch size={} | LR={} | Max seq len={}",
        EPOCHS,
        BATCH_SIZE,
        LEARNING_RATE,
        MAX_SEQ_LEN,
    )

    history = trainer.fit(
        epochs=EPOCHS
    )

    # --------------------------------------------------
    # 10. Final evaluation
    # --------------------------------------------------

    logger.info("Running final validation evaluation.")

    final_metrics = trainer.evaluate()

    logger.success(
        "Final Reward Model evaluation | "
        "Loss={:.6f} | Preference Accuracy={:.4f}",
        final_metrics["loss"],
        final_metrics["preference_accuracy"],
    )

    logger.success(
        "Reward Model training completed | History={}",
        history,
    )

    logger.success(
        "Best checkpoint: {}",
        OUTPUT_DIR / "best.pt",
    )


if __name__ == "__main__":
    main()
