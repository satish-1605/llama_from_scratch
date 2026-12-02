from pathlib import Path
from datasets import load_from_disk
from loguru import logger
from torch.utils.data import DataLoader
import torch

def load_packed_datasets(
        train_path:str = Path("artifacts/processed/pretraining/train"),
        val_path: str = Path("artifacts/processed/pretraining/val")
):
    """
    Load previosly saved packed training and val datasets.
    """

    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")

    if not val_path.exists():
        raise FileNotFoundError(f"Validation dataset not found: {val_path}")

    train_dataset = load_from_disk(str(train_path))
    val_dataset = load_from_disk(str(val_path))

    required_columns = {"input_ids", "labels"}
    for name, dataset in [
        ("train", train_dataset),
        ("val", val_dataset)
    ]:
        missing = required_columns - set(dataset.column_names)
        if missing:
            raise ValueError(
                f"{name} dataset is missing columns: {missing}"
            )

    train_dataset.set_format(
        type = "torch",
        columns = ["input_ids", "labels"]
    )

    val_dataset.set_format(
        type="torch",
        columns=["input_ids", "labels"],
    )

    logger.info(
        "Packed datasets loaded | Train={} | Validation={}",
        len(train_dataset),
        len(val_dataset),
    )

    return train_dataset, val_dataset


def create_dataloader(
        dataset, 
        batch_size : int,
        shuffle : bool = False,
        num_workers : int = 0,
        drop_last : bool = True
):
    """
    Create a DataLoader returning input_ids and labels.

    Args:
        dataset: Packed language-model dataset.
        batch_size: Number of sequences per batch.
        shuffle: Whether to shuffle dataset examples.
        num_workers: Number of DataLoader worker processes.
        drop_last: Whether to drop an incomplete final batch.

    Returns:
        DataLoader yielding (input_ids, labels).
    """

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    def collate_fn(batch):
        """
        Stack packed examples into a batch of tensors.
        """

        input_ids = torch.stack(
            [item['input_ids'] for item in batch]
        )

        labels = torch.stack(
            [item['labels'] for item in batch]
        )

        return input_ids, labels

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle= shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        collate_fn=collate_fn
    )

        



