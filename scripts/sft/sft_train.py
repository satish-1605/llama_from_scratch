
"""
SFT training entry point for the LLaMA-style decoder-only model.

Supports single-process, single-GPU and multi-GPU DDP training.
"""

import random
from pathlib import Path
from src.data.chat_template import format_chat
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from loguru import logger

from configs.model_config import ModelConfig
from configs.train_config import TrainConfig
from configs.ddp_config import DDPConfig
from configs.sft_config import SFTDataConfig

from src.models.llama import Llamma

from src.tokenizer.hf_tokenizer import HFTokenizer

from src.data.sft_data import load_processed_sft_dataset
from src.data.sft_preprocessing import preprocess_sft_example

from src.training.distributed import (
    initialize_distributed,
    cleanup_distributed,
    wrap_model_with_ddp,
)

from src.training.optimizer import create_adamw_optimizer
from src.training.scheduler import create_warmup_cosine_scheduler
from src.training.trainer import Trainer
from src.training.checkpoint import load_checkpoint


PRETRAINED_CHECKPOINT = Path("artifacts/checkpoints/base_model/best.pt")
SFT_CHECKPOINT_DIR = "artifacts/checkpoints/sft"

TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def setup_logging(is_main_process: bool) -> None:
    """Configure logging on global rank zero only."""

    if not is_main_process:
        logger.remove()
        return

    log_dir = Path("artifacts/logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.add(
        log_dir / "training_{time:YYYY-MM-DD_HH-mm-ss}.log",
        rotation="100 MB",
        retention="14 days",
        level="DEBUG",
        enqueue=True,
        encoding="utf-8",
    )

    logger.info("Logging initialized.")


def set_seed(seed: int) -> None:
    """Set Python, NumPy and PyTorch random seeds."""

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model() -> tuple[Llamma, ModelConfig]:
    """Initialize the LLaMA model and its configuration."""

    model_config = ModelConfig()

    model = Llamma(config=model_config)

    parameter_info = model.count_parameters()

    logger.info(
        "SFT model initialized | Parameters={:.2f}M",
        parameter_info["total_parameters_millions"],
    )

    return model, model_config


def build_sft_datasets(
    data_config: SFTDataConfig,
    tokenizer: HFTokenizer,
    max_seq_len: int,
):
    """Load normalized datasets and tokenize SFT conversations."""

    train_dataset, val_dataset = load_processed_sft_dataset(
        data_config
    )

    def tokenize_example(example):
        """Tokenize one SFT conversation."""

        return preprocess_sft_example(
            messages=example["messages"],
            tokenizer=tokenizer,
            max_seq_len=None,
        )

    def is_within_context(example):
        """Check whether a conversation fits the model context."""

        tokenized = tokenize_example(example)

        return len(tokenized["input_ids"]) <= max_seq_len

    original_train_size = len(train_dataset)
    original_val_size = len(val_dataset)

    train_dataset = train_dataset.filter(
        is_within_context,
        desc="Filtering overlength training examples",
    )

    val_dataset = val_dataset.filter(
        is_within_context,
        desc="Filtering overlength validation examples",
    )

    logger.info(
        "Overlength filtering | Train removed={} | Val removed={}",
        original_train_size - len(train_dataset),
        original_val_size - len(val_dataset),
    )

    train_dataset = train_dataset.map(
        tokenize_example,
        remove_columns=train_dataset.column_names,
        desc="Tokenizing SFT training data",
    )

    val_dataset = val_dataset.map(
        tokenize_example,
        remove_columns=val_dataset.column_names,
        desc="Tokenizing SFT validation data",
    )

    train_dataset.set_format(
        type="torch",
        columns=["input_ids", "labels"],
    )

    val_dataset.set_format(
        type="torch",
        columns=["input_ids", "labels"],
    )

    logger.success(
        "SFT tokenization completed | Train={} | Validation={}",
        len(train_dataset),
        len(val_dataset),
    )

    return train_dataset, val_dataset


def create_sft_collator(pad_token_id: int):
    """Create a dynamic right-padding collator for SFT batches."""

    def collate_fn(batch):
        """Pad input IDs and labels to the longest sequence."""

        max_length = max(
            len(item["input_ids"])
            for item in batch
        )

        input_ids_batch = []
        labels_batch = []

        for item in batch:

            input_ids = torch.as_tensor(
                item["input_ids"],
                dtype=torch.long,
            )

            labels = torch.as_tensor(
                item["labels"],
                dtype=torch.long,
            )

            padding_length = max_length - input_ids.numel()

            input_ids = torch.nn.functional.pad(
                input_ids,
                (0, padding_length),
                value=pad_token_id,
            )

            labels = torch.nn.functional.pad(
                labels,
                (0, padding_length),
                value=-100,
            )

            input_ids_batch.append(input_ids)
            labels_batch.append(labels)

        return (
            torch.stack(input_ids_batch),
            torch.stack(labels_batch),
        )

    return collate_fn

def filter_overlength_examples(
    dataset,
    tokenizer,
    max_seq_len: int,
):
    """Remove conversations exceeding the model context length."""

    hf_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    def is_within_context(example):
        formatted_text = format_chat(
            messages=example["messages"],
            tokenizer=tokenizer,
            add_generation_prompt=False,
        )

        token_count = len(
            hf_tokenizer(
                formatted_text,
                add_special_tokens=False,
            )["input_ids"]
        )

        return token_count <= max_seq_len

    original_size = len(dataset)

    filtered_dataset = dataset.filter(
        is_within_context,
        desc="Filtering overlength SFT examples",
    )

    removed = original_size - len(filtered_dataset)

    logger.info(
        "SFT length filtering | Original={} | "
        "Remaining={} | Removed={} | Max Length={}",
        original_size,
        len(filtered_dataset),
        removed,
        max_seq_len,
    )

    if len(filtered_dataset) == 0:
        raise RuntimeError(
            "No SFT examples remain after length filtering."
        )

    return filtered_dataset

def main() -> None:
    """Execute supervised fine-tuning and evaluation."""

    # --------------------------------------------------
    # 1. Training configuration
    # --------------------------------------------------

    train_config = TrainConfig(
        batch_size=4,
        gradient_accumulation_step=4,
        learning_rate=2e-5,
        max_steps=20,
        warmup_steps=2,
        eval_interval=10,
        eval_steps=5,
        save_interval=20,
        dtype=(
            "bfloat16"
            if torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
            else "float32"
        ),
    )

    data_config = SFTDataConfig()

    backend = (
        "nccl"
        if torch.cuda.is_available()
        else "gloo"
    )

    ddp_config = DDPConfig(backend=backend)

    context = initialize_distributed(ddp_config)

    try:

        setup_logging(context.is_main_process)

        set_seed(train_config.seed)

        if context.is_main_process:
            logger.info(
                "Starting SFT | World Size={} | Device={}",
                context.world_size,
                context.device,
            )

        # --------------------------------------------------
        # 2. Initialize model configuration
        # --------------------------------------------------

        model, model_config = build_model()

        # --------------------------------------------------
        # 3. Load pretrained checkpoint
        # --------------------------------------------------

        if not PRETRAINED_CHECKPOINT.is_file():
            raise FileNotFoundError(
                f"Pretrained checkpoint not found: "
                f"{PRETRAINED_CHECKPOINT}"
            )

        load_checkpoint(
            path=str(PRETRAINED_CHECKPOINT),
            model=model,
            optimizer=None,
            scheduler=None,
            device=str(context.device),
            restore_rng=False,
        )

        if context.is_main_process:
            logger.success(
                "Pretrained weights loaded successfully."
            )

        # --------------------------------------------------
        # 4. Initialize tokenizer
        # --------------------------------------------------

        tokenizer = HFTokenizer(
            model_name=TOKENIZER_NAME,
            expected_vocab_size=model_config.vocab_size,
        )

        pad_token_id = tokenizer.tokenizer.pad_token_id

        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id

        # --------------------------------------------------
        # 5. Load and tokenize SFT datasets
        # --------------------------------------------------

        train_dataset, val_dataset = build_sft_datasets(
            data_config=data_config,
            tokenizer=tokenizer,
            max_seq_len=model_config.max_seq_len,
        )

        # --------------------------------------------------
        # 6. Create distributed sampler
        # --------------------------------------------------

        train_sampler = None

        if context.is_distributed:

            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=context.world_size,
                rank=context.rank,
                shuffle=True,
                seed=train_config.seed,
                drop_last=True,
            )

        # --------------------------------------------------
        # 7. Create DataLoaders
        # --------------------------------------------------

        collator = create_sft_collator(
            pad_token_id=pad_token_id
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=train_config.batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=0,
            pin_memory=context.device.type == "cuda",
            drop_last=True,
            collate_fn=collator,
        )

        # Rank-zero validation is handled by Trainer.
        val_loader = DataLoader(
            val_dataset,
            batch_size=train_config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=context.device.type == "cuda",
            drop_last=False,
            collate_fn=collator,
        )

        if context.is_main_process:
            logger.info(
                "SFT DataLoaders | Train Batches={} | "
                "Validation Batches={}",
                len(train_loader),
                len(val_loader),
            )

        # --------------------------------------------------
        # 8. Move model and initialize DDP
        # --------------------------------------------------

        model = wrap_model_with_ddp(
            model=model,
            context=context,
            config=ddp_config,
        )

        set_seed(train_config.seed + context.rank)

        # --------------------------------------------------
        # 9. Initialize optimizer
        # --------------------------------------------------

        optimizer = create_adamw_optimizer(
            model=model,
            lr=train_config.learning_rate,
            betas=train_config.betas,
            eps=train_config.eps,
            weight_decay=train_config.weight_decay,
        )

        # --------------------------------------------------
        # 10. Initialize scheduler
        # --------------------------------------------------

        scheduler = create_warmup_cosine_scheduler(
            optimizer=optimizer,
            total_steps=train_config.max_steps,
            warmup_steps=train_config.warmup_steps,
            min_lr_ratio=0.1,
        )

        # --------------------------------------------------
        # 11. Initialize Trainer
        # --------------------------------------------------

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            train_loader=train_loader,
            config=train_config,
            scheduler=scheduler,
            val_loader=val_loader,
            device=context.device,
            checkpoint_dir=SFT_CHECKPOINT_DIR,
            distributed_context=context,
        )

        # --------------------------------------------------
        # 12. Start SFT training
        # --------------------------------------------------

        losses = trainer.train()

        if context.is_main_process and losses:
            logger.success(
                "SFT completed | Final Loss={:.6f}",
                losses[-1],
            )

    finally:

        cleanup_distributed()


if __name__ == "__main__":
    main()
