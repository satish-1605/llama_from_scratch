import random
import numpy as np
import torch
from loguru import logger

from configs.train_config import TrainConfig
from src.data.dataset import load_packed_datasets, create_dataloader

from src.training.optimizer import create_adamw_optimizer
from src.training.scheduler import create_warmup_cosine_scheduler
from src.training.trainer import Trainer

from configs.model_config import ModelConfig
from src.models.llama import Llamma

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
    """Run single-GPU language model training."""
    config = TrainConfig()
    config.batch_size = 4
    config.gradient_accumulation_step = 2

    config.max_steps = 5
    config.warmup_steps = 1

    config.learning_rate = 3e-4
    config.max_grad_norm = 1.0

    set_seed(config.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this experiment.")

    device = torch.device("cuda")
    logger.info("Starting single GPU training pipeline")

    # 1. load existing packed datasets
    train_dataset, val_dataset = load_packed_datasets()

    # 2. Create training DataLoader
    train_loader = create_dataloader(train_dataset, batch_size=config.batch_size, shuffle= True, num_workers=0)

    logger.info(
        "Training examples: {:,}",
        len(train_dataset),
    )

    logger.info(
        "Training batches per epoch: {:,}",
        len(train_loader),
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
        config=config,
        scheduler=scheduler,
        device = device
    )

    # 7. Start training
    losses = trainer.train()

    logger.success(
        "Training experiment completed | "
        f"Final Loss={losses[-1]:.4f}"
    )


if __name__ == "__main__":
    main()
