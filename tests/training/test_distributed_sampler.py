
import pytest
import torch

from torch.utils.data import Dataset

from src.data.dataset import (
    create_distributed_sampler,
    create_dataloader,
)


class DummyPackedDataset(Dataset):
    """Small packed-style dataset for sampler and DataLoader tests."""

    def __init__(self, size: int = 12):
        """Initialize a dataset with a fixed number of examples."""
        self.size = size

    def __len__(self):
        """Return the number of examples."""
        return self.size

    def __getitem__(self, index):
        """Return one input and label example."""
        return {
            "input_ids": torch.tensor([index, index + 1]),
            "labels": torch.tensor([index + 1, index + 2]),
        }


def test_distributed_sampler_partitions_dataset_without_overlap():
    """Each rank should receive a disjoint subset of the dataset."""

    dataset = DummyPackedDataset(size=12)
    world_size = 3

    samplers = [
        create_distributed_sampler(
            dataset=dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=True,
        )
        for rank in range(world_size)
    ]

    rank_indices = [
        list(sampler)
        for sampler in samplers
    ]

    assert all(len(indices) == 4 for indices in rank_indices)

    # No sample should occur on multiple ranks.
    all_indices = [
        index
        for indices in rank_indices
        for index in indices
    ]

    assert len(all_indices) == len(set(all_indices))
    assert set(all_indices) == set(range(12))


def test_distributed_sampler_shuffles_deterministically():
    """Same seed and epoch should produce the same ordering."""

    dataset = DummyPackedDataset(size=12)

    sampler_a = create_distributed_sampler(
        dataset=dataset,
        num_replicas=2,
        rank=0,
        shuffle=True,
        seed=42,
        drop_last=True,
    )

    sampler_b = create_distributed_sampler(
        dataset=dataset,
        num_replicas=2,
        rank=0,
        shuffle=True,
        seed=42,
        drop_last=True,
    )

    assert list(sampler_a) == list(sampler_b)


def test_distributed_sampler_changes_order_after_set_epoch():
    """Changing the sampler epoch should change shuffled ordering."""

    dataset = DummyPackedDataset(size=20)

    sampler = create_distributed_sampler(
        dataset=dataset,
        num_replicas=2,
        rank=0,
        shuffle=True,
        seed=42,
        drop_last=True,
    )

    sampler.set_epoch(0)
    epoch_zero_indices = list(sampler)

    sampler.set_epoch(1)
    epoch_one_indices = list(sampler)

    assert epoch_zero_indices != epoch_one_indices


def test_distributed_sampler_validates_rank():
    """Rank must be within the valid distributed rank range."""

    dataset = DummyPackedDataset(size=12)

    with pytest.raises(ValueError):
        create_distributed_sampler(
            dataset=dataset,
            num_replicas=2,
            rank=2,
        )


def test_distributed_sampler_validates_world_size():
    """World size must be positive."""

    dataset = DummyPackedDataset(size=12)

    with pytest.raises(ValueError):
        create_distributed_sampler(
            dataset=dataset,
            num_replicas=0,
            rank=0,
        )


def test_distributed_dataloader_returns_expected_batch():
    """DataLoader should work with a DistributedSampler."""

    dataset = DummyPackedDataset(size=12)

    sampler = create_distributed_sampler(
        dataset=dataset,
        num_replicas=2,
        rank=0,
        shuffle=True,
        drop_last=True,
    )

    loader = create_dataloader(
        dataset=dataset,
        batch_size=2,
        shuffle=False,
        drop_last=True,
        sampler=sampler,
    )

    input_ids, labels = next(iter(loader))

    assert input_ids.shape == (2, 2)
    assert labels.shape == (2, 2)


def test_dataloader_rejects_shuffle_with_sampler():
    """DataLoader must not independently shuffle when sampler is used."""

    dataset = DummyPackedDataset(size=12)

    sampler = create_distributed_sampler(
        dataset=dataset,
        num_replicas=2,
        rank=0,
    )

    with pytest.raises(ValueError):
        create_dataloader(
            dataset=dataset,
            batch_size=2,
            shuffle=True,
            sampler=sampler,
        )
