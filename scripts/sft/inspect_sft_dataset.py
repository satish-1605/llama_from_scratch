
from pathlib import Path
from datasets import load_from_disk
from loguru import logger

DATASET_DIR = Path("artifacts/processed/sft")

train_path = DATASET_DIR / "train"
val_path = DATASET_DIR / "val"

train_dataset = load_from_disk(str(train_path))
val_dataset = load_from_disk(str(val_path))

logger.info("Training examples: {}", len(train_dataset))
logger.info("Validation examples: {}", len(val_dataset))

logger.info("Training columns: {}", train_dataset.column_names)
logger.info("Validation columns: {}", val_dataset.column_names)

logger.info("\n========== TRAINING EXAMPLES ==========")

for index in range(min(10, len(train_dataset))):
    logger.info("Example {}", index + 1)
    logger.info("{}", train_dataset[index])

logger.info("\n========== VALIDATION EXAMPLES ==========")

for index in range(min(5, len(val_dataset))):
    logger.info("Example {}", index + 1)
    logger.info("{}", val_dataset[index])
