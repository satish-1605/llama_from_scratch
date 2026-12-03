
"""
Distributed training utilities.

This module provides process-group initialization, rank information,
device selection, and process-group cleanup for PyTorch DDP training.

It supports:
    1. Normal single-process execution.
    2. Single-GPU execution through torchrun.
    3. Multi-GPU Distributed Data Parallel execution.
    4. CPU-based distributed testing with the Gloo backend.
"""

import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
from loguru import logger

from configs.ddp_config import DDPConfig


@dataclass(frozen=True)
class DistributedContext:
    """
    Store distributed process information and execution device.

    Attributes:
        rank: Global process rank.
        local_rank: Process rank within the current node.
        world_size: Total number of distributed processes.
        device: Device assigned to the current process.
        backend: Distributed communication backend, if initialized.
        is_distributed: Whether multiple processes participate.
        process_group_initialized: Whether a process group is initialized.
    """

    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: Optional[str]
    is_distributed: bool
    process_group_initialized: bool

    @property
    def is_main_process(self) -> bool:
        """Return True only for global rank zero."""
        return self.rank == 0


def initialize_distributed(
    config: DDPConfig,
) -> DistributedContext:
    """
    Initialize the distributed process group when launched by torchrun.

    If torchrun environment variables are absent, the function falls
    back to normal single-process execution.

    Args:
        config: Distributed execution configuration.

    Returns:
        DistributedContext containing rank, device and process-group data.

    Raises:
        TypeError: If config is not a DDPConfig instance.
        ValueError: If distributed environment variables are invalid.
        RuntimeError: If the requested backend is unavailable or
                      the distributed process group cannot be initialized.
    """

    if not isinstance(config, DDPConfig):
        raise TypeError("config must be an instance of DDPConfig.")

    if not config.backend:
        raise ValueError("Distributed backend cannot be empty.")

    if not config.init_method:
        raise ValueError("Distributed init_method cannot be empty.")

    # Check whether a process group already exists.
    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        local_rank = int(os.environ.get("LOCAL_RANK", "0"))

        if torch.cuda.is_available():
            if local_rank >= torch.cuda.device_count():
                raise ValueError(
                    f"LOCAL_RANK={local_rank} exceeds available GPU count."
                )

            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")

        backend = str(dist.get_backend())

        logger.info(
            "Existing process group detected | Rank={} | "
            "Local Rank={} | World Size={} | Backend={}",
            rank,
            local_rank,
            world_size,
            backend,
        )

        return DistributedContext(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            device=device,
            backend=backend,
            is_distributed=world_size > 1,
            process_group_initialized=True,
        )

    # Read torchrun environment variables.
    env_variables = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    present_variables = [
        variable
        for variable in env_variables
        if variable in os.environ
    ]

    # No torchrun environment: normal single-process execution.
    if not present_variables:
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
            device = torch.device("cuda", 0)
        else:
            device = torch.device("cpu")

        logger.info(
            "Single-process execution | Device={}",
            device,
        )

        return DistributedContext(
            rank=0,
            local_rank=0,
            world_size=1,
            device=device,
            backend=None,
            is_distributed=False,
            process_group_initialized=False,
        )

    # Partial torchrun environment is invalid.
    if len(present_variables) != len(env_variables):
        missing_variables = set(env_variables) - set(present_variables)

        raise ValueError(
            "Incomplete distributed environment. "
            f"Missing variables: {sorted(missing_variables)}"
        )

    try:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    except ValueError as exc:
        raise ValueError(
            "RANK, LOCAL_RANK and WORLD_SIZE must contain integers."
        ) from exc

    # Validate process information.
    if world_size < 1:
        raise ValueError("WORLD_SIZE must be at least 1.")

    if rank < 0 or rank >= world_size:
        raise ValueError(
            f"RANK must be in [0, {world_size - 1}], got {rank}."
        )

    if local_rank < 0:
        raise ValueError("LOCAL_RANK cannot be negative.")

    # Select the communication backend.
    backend = config.backend.lower()

    if backend not in ("nccl", "gloo"):
        raise ValueError(
            f"Unsupported backend: {config.backend}. "
            "Supported backends are 'nccl' and 'gloo'."
        )

    # Select the process device.
    cuda_available = torch.cuda.is_available()

    if backend == "nccl":
        if not cuda_available:
            raise RuntimeError(
                "NCCL backend requires CUDA, but CUDA is unavailable."
            )

        if not dist.is_nccl_available():
            raise RuntimeError(
                "NCCL backend is not available in this PyTorch installation."
            )

        gpu_count = torch.cuda.device_count()

        if local_rank >= gpu_count:
            raise ValueError(
                f"LOCAL_RANK={local_rank} is invalid. "
                f"Available GPU count: {gpu_count}."
            )

        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)

    else:
        if cuda_available:
            gpu_count = torch.cuda.device_count()

            if local_rank >= gpu_count:
                raise ValueError(
                    f"LOCAL_RANK={local_rank} is invalid. "
                    f"Available GPU count: {gpu_count}."
                )

            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")

        if not dist.is_gloo_available():
            raise RuntimeError(
                "Gloo backend is not available in this PyTorch installation."
            )

    logger.info(
        "Initializing process group | Backend={} | Rank={} | "
        "Local Rank={} | World Size={} | Device={}",
        backend,
        rank,
        local_rank,
        world_size,
        device,
    )

    try:
        dist.init_process_group(
            backend=backend,
            init_method=config.init_method,
            rank=rank,
            world_size=world_size,
        )
    except Exception:
        logger.exception(
            "Failed to initialize distributed process group."
        )
        raise

    logger.success(
        "Distributed process group initialized | "
        "Rank={} | World Size={} | Backend={}",
        rank,
        world_size,
        backend,
    )

    return DistributedContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        backend=backend,
        is_distributed=world_size > 1,
        process_group_initialized=True,
    )


def cleanup_distributed() -> None:
    """
    Destroy the distributed process group if it is initialized.

    This function is safe to call during normal single-process execution.
    """

    if dist.is_initialized():
        logger.info("Destroying distributed process group.")
        dist.destroy_process_group()
        logger.success("Distributed process group destroyed.")
    else:
        logger.debug(
            "No distributed process group to destroy."
        )