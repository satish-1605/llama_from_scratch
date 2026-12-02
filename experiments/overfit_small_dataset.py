"""
Small-dataset overfitting experiment for the LLaMA-style model.

The experiment trains a freshly initialized model repeatedly on
a fixed subset of the training dataset and compares initial and
final training loss.
"""

import random
from pathlib import Path
import numpy as np
import torch
from loguru import logger

from configs.model_config import ModelConfig
from configs.train_config import TrainConfig

from src.data.dataset import load_packed_datasets, create_dataloader
from src.models.llama import Llamma

from src.training.optimizer import create_adamw_optimizer
from src.training.trainer import Trainer
from src.training.validation import evaluate_model

#experiment config 
NUM_SEQUENCES = 32
BATCH_SIZE = 4
MAX_STEPS = 300
LEARNING_RATE = 3e-4
SEED = 42

CHECKPOINT_DIR = Path(
    "artifacts/checkpoints/overfit_experiment"
)

def set_seed(seed: int) -> None:
    """Set random seeds for reproducible experiment setup."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_model() -> Llamma:
    """Initialize a fresh LLaMA-style model."""

    model_config = ModelConfig()

    model = Llamma(config=model_config)

    parameter_info = model.count_parameters()

    logger.info(
        "Fresh model initialized | Parameters={:.2f}M",
        parameter_info["total_parameters_millions"],
    )

    return model


def main()-> None:
    """Run the small-dataset overfitting experiment."""

    set_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for this experiment."
        )

    device = torch.device("cuda")

    logger.info(
        "Starting small-dataset overfitting experiment."
    )

    # 1. Load the existing packed training dataset
    train_dataset, _ = load_packed_datasets()

    if len(train_dataset) < NUM_SEQUENCES:
        raise ValueError(
            f"Training dataset contains only {len(train_dataset)} "
            f"sequences. Required: {NUM_SEQUENCES}."
        )

    # Select a fixed subset.
    small_dataset = train_dataset.select(
        range(NUM_SEQUENCES)
    )

    logger.info(
        "Fixed subset selected | Sequences={}",
        len(small_dataset),
    )

    # 2. Create a deterministic DataLoader
    overfit_loader = create_dataloader(dataset=small_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,)

    logger.info(
        "Overfit DataLoader created | Batches={}",
        len(overfit_loader),
    )

    # 3. Initialize a fresh model
    model = build_model()

     # 4. Initialize AdamW optimizer
    config = TrainConfig(
        batch_size=BATCH_SIZE,
        gradient_accumulation_step=1,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,
        max_steps=MAX_STEPS,
        warmup_steps=0,
        max_grad_norm=1.0,
        eval_interval=0,
        eval_steps=len(overfit_loader),
        save_interval=0,
        seed=SEED,
    )

    optimizer = create_adamw_optimizer(
        model=model,
        lr=config.learning_rate,
        betas=config.betas,
        eps=config.eps,
        weight_decay=config.weight_decay,
    )
    # 5. Initialize Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=overfit_loader,
        config=config,
        scheduler=None,
        device=device,
        val_loader=None,
        checkpoint_dir=CHECKPOINT_DIR,
    )

    # 6. Measure initial loss
    initial_metrics = evaluate_model(
        model=model,
        val_loader=overfit_loader,
        criterion=trainer.criterion,
        device=device,
        max_batches=len(overfit_loader),
    )

    initial_loss = initial_metrics["val_loss"]
    logger.info(
        "Initial training loss={:.6f}",
        initial_loss,
    )
    # 7. Train repeatedly on the same subset
    trainer.train()

    # 8. Measure final loss
    final_metrics = evaluate_model(
        model=model,
        val_loader=overfit_loader,
        criterion=trainer.criterion,
        device=device,
        max_batches=len(overfit_loader),
    )

    final_loss = final_metrics["val_loss"]

    reduction = (
        (initial_loss - final_loss) / initial_loss
    ) * 100.0

    logger.info(
        "Initial Loss={:.6f} | Final Loss={:.6f} | "
        "Loss Reduction={:.2f}%",
        initial_loss,
        final_loss,
        reduction,
    )

    # 9. Report experiment result
    if final_loss < initial_loss * 0.8:
        logger.success(
            "Overfitting experiment passed | "
            "Training loss reduced by at least 20%."
        )
    elif final_loss < initial_loss:
        logger.warning(
            "Training loss decreased, but reduction was "
            "less than 20%. Consider increasing MAX_STEPS."
        )
    else:
        logger.warning(
            "Training loss did not decrease. "
            "Investigate optimization and model behavior."
        )
        
if __name__ == "__main__":
    main()
