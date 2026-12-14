
"""
Single entry point for LLaMA-style model training.

Supports:
    1. Normal single-process CPU/GPU training.
    2. Single-GPU execution.
    3. Multi-GPU DDP execution through torchrun.
"""

import random
from pathlib import Path

import numpy as np
import torch

from loguru import logger

from configs.model_config import ModelConfig
from configs.train_config import TrainConfig
from configs.ddp_config import DDPConfig

from src.models.llama import Llamma

from src.data.dataset import (
    create_dataloader,
    create_distributed_sampler,
    load_packed_datasets,
)

from src.training.distributed import (
    initialize_distributed,
    cleanup_distributed,
    wrap_model_with_ddp,
)

from src.training.optimizer import create_adamw_optimizer
from src.training.scheduler import create_warmup_cosine_scheduler
from src.training.trainer import Trainer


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


def build_model() -> Llamma:
    """Initialize the LLaMA-style decoder-only model."""

    model_config = ModelConfig()

    model = Llamma(config=model_config)

    parameter_info = model.count_parameters()

    logger.info(
        "Model initialized | Total Parameters={:.2f}M",
        parameter_info["total_parameters_millions"],
    )

    return model


def main() -> None:
    """Run single-process or distributed training."""

    train_config = TrainConfig()

    backend = (
        "nccl"
        if torch.cuda.is_available()
        else "gloo"
    )

    ddp_config = DDPConfig(backend=backend)

    context = initialize_distributed(ddp_config)

    try:

        setup_logging(context.is_main_process)

        # --------------------------------------------------
        # 1. Set common seed for model initialization.
        # --------------------------------------------------

        set_seed(train_config.seed)

        if context.is_main_process:
            logger.info(
                "Starting training | World Size={} | Device={}",
                context.world_size,
                context.device,
            )

        # --------------------------------------------------
        # 2. Load packed datasets.
        # --------------------------------------------------

        train_dataset, val_dataset = load_packed_datasets()

        # --------------------------------------------------
        # 3. Distributed training sampler.
        # --------------------------------------------------

        train_sampler = None

        if context.is_distributed:

            train_sampler = create_distributed_sampler(
                dataset=train_dataset,
                num_replicas=context.world_size,
                rank=context.rank,
                shuffle=True,
                seed=train_config.seed,
                drop_last=True,
            )

        # --------------------------------------------------
        # 4. Training DataLoader.
        # --------------------------------------------------

        train_loader = create_dataloader(
            dataset=train_dataset,
            batch_size=train_config.batch_size,
            shuffle=train_sampler is None,
            num_workers=0,
            drop_last=True,
            sampler=train_sampler,
        )

        # --------------------------------------------------
        # 5. Validation DataLoader.
        # Rank zero performs validation.
        # --------------------------------------------------

        val_loader = create_dataloader(
            dataset=val_dataset,
            batch_size=train_config.batch_size,
            shuffle=False,
            num_workers=0,
            drop_last=False,
        )

        if context.is_main_process:

            logger.info(
                "Dataset sizes | Train={} | Validation={}",
                len(train_dataset),
                len(val_dataset),
            )

            logger.info(
                "DataLoader batches | Train={} | Validation={}",
                len(train_loader),
                len(val_loader),
            )

        # --------------------------------------------------
        # 6. Initialize model.
        # --------------------------------------------------

        model = build_model()

        # --------------------------------------------------
        # 7. Move model to device and wrap with DDP.
        # --------------------------------------------------

        model = wrap_model_with_ddp(
            model=model,
            context=context,
            config=ddp_config,
        )

        # Independent random streams for each rank.
        set_seed(train_config.seed + context.rank)

        # --------------------------------------------------
        # 8. Initialize optimizer.
        # --------------------------------------------------

        optimizer = create_adamw_optimizer(
            model=model,
            lr=train_config.learning_rate,
            betas=train_config.betas,
            eps=train_config.eps,
            weight_decay=train_config.weight_decay,
        )

        # --------------------------------------------------
        # 9. Initialize scheduler.
        # --------------------------------------------------

        scheduler = create_warmup_cosine_scheduler(
            optimizer=optimizer,
            total_steps=train_config.max_steps,
            warmup_steps=train_config.warmup_steps,
            min_lr_ratio=0.1,
        )

        # --------------------------------------------------
        # 10. Initialize Trainer.
        # --------------------------------------------------

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            train_loader=train_loader,
            config=train_config,
            scheduler=scheduler,
            val_loader=val_loader,
            device=context.device,
            checkpoint_dir="artifacts/checkpoints",
            distributed_context=context,
        )

        # --------------------------------------------------
        # 11. Optional checkpoint resumption.
        # --------------------------------------------------

        # Keep None for a fresh training run.
        resume_path = None

        if resume_path is not None:
            trainer.resume_from_checkpoint(resume_path)

        # --------------------------------------------------
        # 12. Start training.
        # --------------------------------------------------

        losses = trainer.train()

        if context.is_main_process and losses:

            logger.success(
                "Training experiment completed | Final Loss={:.4f}",
                losses[-1],
            )

    finally:

        # Every process must clean up its process group.
        cleanup_distributed()


if __name__ == "__main__":
    main()
