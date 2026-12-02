import random
import numpy as np
import torch
from loguru import logger
from pathlib import Path
from dataclasses import asdict
from configs.train_config import TrainConfig
from src.data.dataset import load_packed_datasets, create_dataloader

from src.training.optimizer import create_adamw_optimizer
from src.training.scheduler import create_warmup_cosine_scheduler
from src.training.trainer import Trainer

from configs.model_config import ModelConfig
from src.models.llama import Llamma

def setup_logging():
    """Configure console and file logging."""

    log_dir = Path("logs")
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

def set_seed(seed:int)->None:
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_model():
    """Initialize the complete LLaMA-style language model."""

    model_config = ModelConfig()

    model = Llamma(config=model_config)

    parameter_info = model.count_parameters()

    logger.info(
        "Model initialized | Total Parameters={:.2f}M",
        parameter_info["total_parameters_millions"],
    )

    return model

def main():
    """Run single-GPU language model training with validation."""
    config = TrainConfig()
    set_seed(config.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this experiment.")

    device = torch.device("cuda")
    logger.info("Starting single GPU training pipeline")

    # 1. load existing packed datasets
    train_dataset, val_dataset = load_packed_datasets()

    # 2. Create training DataLoader
    train_loader = create_dataloader(
        dataset = train_dataset, 
        batch_size=config.batch_size, 
        shuffle= True, 
        num_workers=0,
        drop_last=True)

    val_loader = create_dataloader(
        dataset= val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )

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

    # 3. Initialize model
    model = build_model()

    logger.info(
        "Model initialized | Parameters={:,}",
        sum(p.numel() for p in model.parameters()),
    )

    # 4. Initialize optimizer
    optimizer = create_adamw_optimizer(
        model=model, 
        lr= config.learning_rate, 
        betas=config.betas, 
        eps=config.eps,
        weight_decay=config.weight_decay)

    # 5. Initialize scheduler
    scheduler = create_warmup_cosine_scheduler(
        optimizer=optimizer,
        total_steps=config.max_steps,
        warmup_steps= config.warmup_steps,
        min_lr_ratio= 0.1
    )

    #6. Initialize Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        scheduler=scheduler,
        device = device, 
        checkpoint_dir= "artifacts/checkpoints"
    )

    # Optional resume
    resume_path = None
    if resume_path is not None:
        trainer.resume_from_checkpoint(resume_path)

    # 7. Start training
    losses = trainer.train()

    if losses:
        logger.success(
            "Training experiment completed | "
            "Final Loss={:.4f}",
            losses[-1],
        )


if __name__ == "__main__":
    setup_logging()
    logger.info("Starting single-GPU training.")
    main()
