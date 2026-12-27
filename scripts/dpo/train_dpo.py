
"""Entry point for DPO training."""

import random
from pathlib import Path

import numpy as np
import torch

from loguru import logger
from torch.utils.data import DataLoader

from configs.dpo_config import DPOConfig
from configs.model_config import ModelConfig

from src.models.llama import Llamma
from src.tokenizer.hf_tokenizer import HFTokenizer

from src.dpo.dataset import DPODataset, DPOCollator
from src.dpo.trainer import (
    DPOTrainer,
    initialize_policy_and_reference,
)


TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

def setup_logging(log_dir: str | Path) -> None:
    """Configure console and persistent file logging for DPO training."""

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / (
        "dpo_training_{time:YYYY-MM-DD_HH-mm-ss}.log"
    )

    logger.add(
        log_file,
        rotation="100 MB",
        retention="14 days",
        level="DEBUG",
        enqueue=True,
        encoding="utf-8",
    )

    logger.info("DPO file logging initialized | Directory={}", log_dir)

def set_seed(seed: int) -> None:
    """Set random seeds for reproducible training."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    """Initialize and execute DPO training."""

    config = DPOConfig()
    setup_logging(config.log_dir)

    set_seed(config.seed)

    logger.info("Starting DPO training.")

    # --------------------------------------------------
    # 1. Model configuration
    # --------------------------------------------------

    model_config = ModelConfig()

    # --------------------------------------------------
    # 2. Tokenizer
    # --------------------------------------------------

    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=model_config.vocab_size,
    )

    pad_token_id = tokenizer.tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    # --------------------------------------------------
    # 3. Policy and reference initialization
    # --------------------------------------------------

    policy_model, reference_model = (
        initialize_policy_and_reference(
            model_config=model_config,
            checkpoint_path=config.policy_checkpoint,
            device=config.device,
        )
    )

    # --------------------------------------------------
    # 4. Load processed preference datasets
    # --------------------------------------------------

    train_dataset = DPODataset(
        config.preference_train_path
    )

    val_dataset = DPODataset(
        config.preference_val_path
    )

    collator = DPOCollator(
        pad_token_id=pad_token_id,
        max_seq_len=config.max_seq_len,
    )

    # --------------------------------------------------
    # 5. Create DataLoaders
    # --------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=config.device.startswith("cuda"),
        drop_last=False,
        collate_fn=collator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=config.device.startswith("cuda"),
        drop_last=False,
        collate_fn=collator,
    )

    logger.info(
        "DPO datasets loaded | Train={} | Validation={}",
        len(train_dataset),
        len(val_dataset),
    )

    # --------------------------------------------------
    # 6. Initialize trainer
    # --------------------------------------------------

    trainer = DPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
    )

    # --------------------------------------------------
    # 7. Start training
    # --------------------------------------------------

    history = trainer.train()

    logger.success(
        "DPO Training experiment completed | "
        "Optimizer Steps={} | Final Loss={:.6f}",
        len(history),
        history[-1]["loss"],
    )


if __name__ == "__main__":
    main()
