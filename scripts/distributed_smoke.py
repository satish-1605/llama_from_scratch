
"""
NCCL distributed smoke test.

Run:
    torchrun --standalone --nproc_per_node=1 \
        tests/smoke/test_distributed_smoke.py

For multi-GPU:
    torchrun --standalone --nproc_per_node=2 \
        tests/smoke/test_distributed_smoke.py
"""

import torch
import torch.distributed as dist
from loguru import logger

from configs.ddp_config import DDPConfig
from src.training.distributed import (
    initialize_distributed,
    cleanup_distributed,
)


def main() -> None:
    """Validate distributed initialization and CUDA All-Reduce."""

    context = None

    try:
        context = initialize_distributed(
            DDPConfig(backend="nccl")
        )

        if context.device.type != "cuda":
            raise RuntimeError(
                f"Expected CUDA device, received {context.device}."
            )

        if not context.process_group_initialized:
            raise RuntimeError("Process group was not initialized.")

        logger.info(
            "Smoke test started | Rank={} | Local Rank={} | "
            "World Size={} | Device={}",
            context.rank,
            context.local_rank,
            context.world_size,
            context.device,
        )

        # Each rank contributes its rank + 1.
        tensor = torch.tensor(
            [float(context.rank + 1)],
            dtype=torch.float32,
            device=context.device,
        )

        logger.info(
            "Before All-Reduce | Rank={} | Value={}",
            context.rank,
            tensor.item(),
        )

        # Sum values contributed by all participating ranks.
        dist.all_reduce(
            tensor,
            op=dist.ReduceOp.SUM,
        )

        expected_value = (
            context.world_size * (context.world_size + 1) / 2
        )

        actual_value = tensor.item()

        if actual_value != expected_value:
            raise AssertionError(
                f"All-Reduce mismatch | Expected={expected_value} | "
                f"Actual={actual_value}"
            )

        logger.success(
            "All-Reduce passed | Rank={} | Result={} | Expected={}",
            context.rank,
            actual_value,
            expected_value,
        )

        # Make sure all ranks reach the end of the test.
        dist.barrier()

        logger.success(
            "NCCL smoke test passed | Rank={} | World Size={}",
            context.rank,
            context.world_size,
        )

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
