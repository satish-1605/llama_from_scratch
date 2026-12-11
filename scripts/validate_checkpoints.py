import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
import torch
from pathlib import Path
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.loss import CausalLMLoss

from src.data.dataset import (
    load_packed_datasets,
    create_dataloader,
)

from src.training.checkpoint import load_checkpoint
from src.training.validation import evaluate_model


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("Validation device: {}", device)

    _, val_dataset = load_packed_datasets()

    val_loader = create_dataloader(
        dataset=val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    checkpoint_paths = [
        # Path("artifacts/checkpoints/best.pt"),
        Path("artifacts/checkpoints/best.pt"),
    ]

    criterion = CausalLMLoss()

    for checkpoint_path in checkpoint_paths:

        if not checkpoint_path.is_file():
            logger.error("Checkpoint missing: {}", checkpoint_path)
            continue

        logger.info("Evaluating checkpoint: {}", checkpoint_path)

        model = Llamma(config=ModelConfig()).to(device)

        metadata = load_checkpoint(
            path=str(checkpoint_path),
            model=model,
            optimizer=None,
            scheduler=None,
            device=str(device),
            restore_rng=False,
        )

        model.eval()

        metrics = evaluate_model(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            max_batches=50,
        )

        logger.success(
            "{} | Step={} | Best Loss={:.6f} | "
            "Current Val Loss={:.6f} | Perplexity={:.4f}",
            checkpoint_path.name,
            metadata["global_step"],
            metadata["best_val_loss"],
            metrics["val_loss"],
            metrics["perplexity"],
        )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
