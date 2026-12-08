
from pathlib import Path
from typing import Optional

import torch
from datasets import load_from_disk
from loguru import logger
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


def load_packed_datasets(
    train_path: str = Path("artifacts/processed/pretraining/train"),
    val_path: str = Path("artifacts/processed/pretraining/val"),
):
    """
    Load previously saved packed training and validation datasets.

    Returns:
        Tuple containing the training and validation datasets.
    """

    train_path = Path(train_path)
    val_path = Path(val_path)

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}"
        )

    if not val_path.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {val_path}"
        )

    train_dataset = load_from_disk(str(train_path))
    val_dataset = load_from_disk(str(val_path))

    required_columns = {"input_ids", "labels"}

    for name, dataset in [
        ("train", train_dataset),
        ("val", val_dataset),
    ]:
        missing = required_columns - set(dataset.column_names)

        if missing:
            raise ValueError(
                f"{name} dataset is missing columns: {missing}"
            )

    train_dataset.set_format(
        type="torch",
        columns=["input_ids", "labels"],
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


def create_distributed_sampler(
    dataset,
    num_replicas: int,
    rank: int,
    shuffle: bool = True,
    seed: int = 42,
    drop_last: bool = True,
) -> DistributedSampler:
    """
    Create a DistributedSampler for partitioning a dataset across ranks.

    Args:
        dataset: Dataset to partition.
        num_replicas: Total number of distributed processes.
        rank: Global rank of the current process.
        shuffle: Whether to shuffle dataset indices.
        seed: Shared random seed used by all ranks.
        drop_last: Whether to drop indices that cannot be divided
            equally across all replicas.

    Returns:
        DistributedSampler assigned to the current rank.
    """

    if num_replicas < 1:
        raise ValueError("num_replicas must be at least 1.")

    if rank < 0 or rank >= num_replicas:
        raise ValueError(
            "rank must be in the range [0, num_replicas)."
        )

    if len(dataset) == 0:
        raise ValueError("Dataset cannot be empty.")

    if len(dataset) < num_replicas and drop_last:
        raise ValueError(
            "Dataset size must be at least num_replicas "
            "when drop_last=True."
        )

    if not isinstance(shuffle, bool):
        raise TypeError("shuffle must be a boolean.")

    if not isinstance(drop_last, bool):
        raise TypeError("drop_last must be a boolean.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")

    if isinstance(num_replicas, bool) or not isinstance(num_replicas, int):
        raise TypeError("num_replicas must be an integer.")

    if isinstance(rank, bool) or not isinstance(rank, int):
        raise TypeError("rank must be an integer.")

    sampler = DistributedSampler(
        dataset=dataset,
        num_replicas=num_replicas,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
        drop_last=drop_last,
    )

    if sampler is not None and not isinstance(
    sampler,
    torch.utils.data.Sampler,
    ):
        raise TypeError("sampler must be a valid PyTorch Sampler.")

    logger.info(
        "DistributedSampler created | Rank={} | "
        "Replicas={} | Dataset Size={} | Samples per Rank={}",
        rank,
        num_replicas,
        len(dataset),
        len(sampler),
    )

    return sampler


def create_dataloader(
    dataset,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    drop_last: bool = True,
    sampler: Optional[DistributedSampler] = None,
) -> DataLoader:
    """
    Create a DataLoader returning input_ids and labels.

    A sampler can be supplied for distributed data loading.
    When a sampler is provided, DataLoader-level shuffling
    must remain disabled because the sampler controls ordering.

    Args:
        dataset: Packed language-model dataset.
        batch_size: Number of sequences per batch.
        shuffle: Whether to shuffle examples when no sampler is used.
        num_workers: Number of DataLoader worker processes.
        drop_last: Whether to drop an incomplete final batch.
        sampler: Optional sampler controlling dataset indices.

    Returns:
        DataLoader yielding (input_ids, labels).
    """

    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if isinstance(num_workers, bool) or not isinstance(num_workers, int):
        raise TypeError("num_workers must be an integer.")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    if not isinstance(shuffle, bool):
        raise TypeError("shuffle must be a boolean.")

    if not isinstance(drop_last, bool):
        raise TypeError("drop_last must be a boolean.")

    if sampler is not None and shuffle:
        raise ValueError(
            "shuffle must be False when a sampler is provided. "
            "The sampler controls sample ordering."
        )

    def collate_fn(batch):
        """
        Stack packed examples into input and label tensors.
        """

        input_ids = torch.stack(
            [item["input_ids"] for item in batch]
        )

        labels = torch.stack(
            [item["labels"] for item in batch]
        )

        return input_ids, labels

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )
