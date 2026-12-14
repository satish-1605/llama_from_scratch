import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

from loguru import logger
from configs.ddp_config import DDPConfig

import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

@dataclass(frozen=True)
class DistributedContext:
    """
    Store distributed process information.

    Attributes:
        rank: Global process rank.
        local_rank: Local process rank.
        world_size: Total number of processes.
        device: Device assigned to current process.
        backend: Distributed communication backend.
        is_distributed: Whether multiple processes are running.
    """

    rank: int
    local_rank : int
    world_size : int
    backend : Optional[str]
    device : torch.device
    is_distributed : bool

    @property
    def is_main_process(self)->bool:
        """check whether current process is ranked zero"""
        return self.rank == 0

def initialize_distributed(config: DDPConfig)->DistributedContext:
    """
    Initialize distributed execution.

    Supports:
        - Normal single-process execution.
        - CPU distributed execution using Gloo.
        - GPU distributed execution using NCCL.
    """

    if not isinstance(config, DDPConfig):
        raise TypeError("config must be a DDPConfig instance")

    #check whether torch run launched the processes
    required_variables = (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE"
    )

    if not any(var in os.environ for var in required_variables):
        #Normal single GPU process
        if torch.cuda.is_available():
            device = torch.device("cuda", 0)
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")

        logger.info("SIngle GPU execution process | Device = {}", device)

        return DistributedContext(
            rank = 0,
            local_rank= 0,
            world_size= 1,
            device= device,
            backend= None,
            is_distributed= False
        )

    # read torchrun env vars
    missing_vars = [
    var for var in required_variables
    if var not in os.environ]

    if missing_vars:
        raise ValueError(
            f"Incomplete distributed environment. "
            f"Missing variables: {missing_vars}"
        )

    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])

    # validate process information

    if world_size < 1:
        raise ValueError("WORLD SIZE must be at least 1.")

    if rank < 0 or rank >= world_size:
        raise ValueError(
            f"RANK must be between 0 and {world_size - 1}, got {rank}."
        )

    if local_rank < 0:
        raise ValueError("LOCAL_RANK cannot be negative.")

    backend = config.backend.lower().strip()

    if backend not in ("nccl", "gloo"):
        raise ValueError(f"Unsupported Backend {backend}")

    #select device
    if backend == "nccl":
        if not torch.cuda.is_available():
            raise RuntimeError("NCCL requires cuda but cuda is not available")

        if not dist.is_nccl_available():
            raise RuntimeError("NCCL is not available in this pytorch installation")

        if local_rank >= torch.cuda.device_count():
            raise ValueError(
                f"Invalid local rank {local_rank}"
                f"Available GPUs {torch.cuda.device_count()}"
            )

        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)

    else:
        if not dist.is_gloo_available():
            raise RuntimeError("GLOO is not avaialable in this pytorch installation")

        device = torch.device("cpu")

    logger.info("Initializing distributed process |"
                "RANK = {} | Local Rank ={} | world_size = {} | device = {}",
                rank, local_rank, world_size, device)

    #Initialise communication process
    init_kwargs = {
        "backend": backend,
        "init_method": config.init_method,
        "rank": rank,
        "world_size": world_size
    }

    if backend == "nccl":
        init_kwargs['device_id'] = device

    dist.init_process_group(**init_kwargs)

    logger.success("Communication process initialized | Rank = {} | world_size ={}", rank, world_size)
    return DistributedContext(
        rank= rank,
        local_rank= local_rank,
        world_size= world_size,
        backend= backend,
        is_distributed= world_size > 1,
        device= device
    )

def cleanup_distributed()-> None:
    """Destroy the distributed process group."""

    if dist.is_initialized():
        logger.info("CLeaning up the distribution group")
        dist.destroy_process_group()

        logger.success("Successfully cleaned up the distribution group")

def wrap_model_with_ddp(
        model: nn.Module,
        context : DistributedContext,
        config: DDPConfig
        )->nn.Module:
    
    """
    Move the model to the assigned device and wrap it with DDP
    when distributed execution is enabled.

    Args:
        model: LLaMA model.
        context: Distributed process information.
        config: DDP configuration.

    Returns:
        Original model for single-process execution,
        or DistributedDataParallel model for distributed execution.
    """

    #1 validate inputs 
    if not isinstance(model, nn.Module):
        raise TypeError("Model must be a torch.nn.Module instance.")

    if not isinstance(context, DistributedContext):
        raise TypeError(
            "context must be a DistributedContext instance."
        )

    if not isinstance(config, DDPConfig):
        raise TypeError(
            "config must be a DDPConfig instance."
        )

    if context.world_size < 1:
        raise ValueError("world_size must be at least 1.")

    if not 0 <= context.rank < context.world_size:
        raise ValueError("Invalid rank in DistributedContext.")

    # 2 validate and selct device
    if context.device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("cuda is unavailable")

        if context.device.index != context.local_rank:
            raise ValueError(
                "CUDA device index must match local_rank."
            )

        torch.cuda.set_device(context.device)

    elif context.device.type != "cpu":
        raise ValueError(
            f"Unsupported device type: {context.device.type}"
        )

    # 3 move model to assigned device 
    model = model.to(context.device)

    # 4 single process execution : no DDP required
    if context.world_size == 1:
        logger.info("Single process model execution | Device = {}", context.device)

        return model

    # 5  Distributed execution requires an initialized process group.
    if not context.is_distributed:
        raise ValueError("is_distributed must be true, when world size > 1")

    if not dist.is_initialized():
        raise ValueError("Initialize the distributed process group before DDP wrapping")

    if dist.get_world_size() != context.world_size:
        raise ValueError("context world size does not match the process group world size")

    if dist.get_rank() != context.rank:
        raise ValueError("context rank must be equal to process group rank")

    # # 6. Validate backend and device compatibility.
    backend = str(dist.get_backend()).lower()

    if context.device.type == "cuda":
        if backend != "nccl":
            raise RuntimeError("CUDA DDP requires nccl backend")

        ddp_model = DDP(
            model,
            device_ids= [context.device.index],
            output_device= context.device.index,
            find_unused_parameters= config.find_unused_parameters,
            gradient_as_bucket_view= config.gradient_as_bucket_view
        )
    else:
        if backend != "gloo":
            raise RuntimeError("CPU DDP requires Gloo backend")

        ddp_model = DDP(
            model,
            find_unused_parameters= config.find_unused_parameters,
            gradient_as_bucket_view= config.gradient_as_bucket_view
        )
    logger.success(
        "Model wrapped with DDP | Rank = {} | world size = {} | Device {}",
        context.rank,
        context.world_size,
        context.device
    )
    return ddp_model



