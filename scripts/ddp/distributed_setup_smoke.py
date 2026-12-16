
"""Two-process CPU/Gloo distributed setup test for Windows."""

import os
import tempfile
import uuid
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from configs.ddp_config import DDPConfig
from src.training.distributed import (
    initialize_distributed,
    cleanup_distributed,
)


def train_worker(rank: int, world_size: int, init_method: str):
    """Initialize and test one distributed process."""

    # Set environment variables expected by initialize_distributed().
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    # Configure Gloo and file-based rendezvous.
    config = DDPConfig(
        backend="gloo",
        init_method=init_method,
    )

    context = initialize_distributed(config)

    try:
        print(
            f"Rank={context.rank} | "
            f"Local Rank={context.local_rank} | "
            f"World Size={context.world_size} | "
            f"Device={context.device} | "
            f"Main Process={context.is_main_process}",
            flush=True,
        )

        assert context.rank == rank
        assert context.local_rank == rank
        assert context.world_size == world_size
        assert context.is_distributed
        assert context.device.type == "cpu"
        assert context.is_main_process == (rank == 0)
        assert dist.is_initialized()

        print(
            f"Rank {rank}: Distributed setup PASSED",
            flush=True,
        )

    finally:
        cleanup_distributed()


def main():

    world_size = 2

    rendezvous_file = (
        Path(tempfile.gettempdir())
        / f"ddp_setup_{uuid.uuid4().hex}"
    )

    init_method = rendezvous_file.as_uri()

    print("Starting two CPU/Gloo processes...", flush=True)

    mp.spawn(
        train_worker,
        args=(world_size, init_method),
        nprocs=world_size,
        join=True,
    )

    print("\nDISTRIBUTED SETUP TEST PASSED!", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
