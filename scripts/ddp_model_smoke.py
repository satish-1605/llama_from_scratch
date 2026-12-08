
"""Two-process CPU/Gloo DDP model wrapping smoke test."""

import os
import tempfile
import uuid
from pathlib import Path

import torch
import torch.nn as nn
import torch.multiprocessing as mp

from torch.nn.parallel import DistributedDataParallel as DDP

from configs.ddp_config import DDPConfig
from src.training.distributed import (
    initialize_distributed,
    cleanup_distributed,
    wrap_model_with_ddp,
)


def train_worker(rank, world_size, init_method):

    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    config = DDPConfig(
        backend="gloo",
        init_method=init_method,
    )

    context = initialize_distributed(config)

    try:
        torch.manual_seed(42)

        model = nn.Linear(4, 2)

        ddp_model = wrap_model_with_ddp(
            model=model,
            context=context,
            config=config,
        )

        assert isinstance(ddp_model, DDP)

        # Forward pass.
        inputs = torch.randn(2, 4)
        targets = torch.zeros(2, 2)

        outputs = ddp_model(inputs)

        loss = nn.functional.mse_loss(outputs, targets)

        # Backward pass.
        loss.backward()

        # Verify gradients exist.
        for parameter in ddp_model.parameters():
            assert parameter.grad is not None

        print(
            f"Rank {rank}: DDP wrapping PASSED | "
            f"Loss={loss.item():.6f}",
            flush=True,
        )

    finally:
        cleanup_distributed()


def main():

    world_size = 2

    rendezvous_file = (
        Path(tempfile.gettempdir())
        / f"ddp_model_{uuid.uuid4().hex}"
    )

    init_method = rendezvous_file.as_uri()

    print("Starting two-process DDP model test...", flush=True)

    mp.spawn(
        train_worker,
        args=(world_size, init_method),
        nprocs=world_size,
        join=True,
    )

    print("\nDDP MODEL WRAPPING TEST PASSED!", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
