
"""Two-process CPU/Gloo DDP gradient synchronization test."""

import os
import tempfile
import uuid
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp

from configs.ddp_config import DDPConfig
from src.training.distributed import (
    initialize_distributed,
    cleanup_distributed,
    wrap_model_with_ddp,
)


def train_worker(rank, world_size, init_method):
    """Verify that DDP synchronizes gradients across processes."""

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

        # Create and wrap model.
        model = nn.Linear(4, 2, bias=False)

        ddp_model = wrap_model_with_ddp(
            model=model,
            context=context,
            config=config,
        )

        # Each rank receives different input.
        inputs = torch.full(
            (2, 4),
            float(rank + 1),
        )

        targets = torch.zeros(2, 2)

        # Forward and backward through DDP.
        outputs = ddp_model(inputs)

        loss = nn.functional.mse_loss(
            outputs,
            targets,
        )

        loss.backward()

        # Save DDP synchronized gradients.
        ddp_gradients = [
            parameter.grad.detach().clone()
            for parameter in ddp_model.parameters()
        ]

        # Calculate local gradients independently
        # using the same initial model parameters.
        reference_model = nn.Linear(4, 2, bias=False)
        reference_model.load_state_dict(
            ddp_model.module.state_dict()
        )

        reference_outputs = reference_model(inputs)

        reference_loss = nn.functional.mse_loss(
            reference_outputs,
            targets,
        )

        reference_loss.backward()

        # Manually calculate expected average gradients.
        for parameter, ddp_gradient in zip(
            reference_model.parameters(),
            ddp_gradients,
        ):

            expected_gradient = parameter.grad.detach().clone()

            dist.all_reduce(
                expected_gradient,
                op=dist.ReduceOp.SUM,
            )

            expected_gradient /= world_size

            assert torch.allclose(
                ddp_gradient,
                expected_gradient,
                atol=1e-6,
            )

        print(
            f"Rank {rank}: Gradient synchronization PASSED | "
            f"Loss={loss.item():.6f}",
            flush=True,
        )

        # Update model parameters.
        optimizer = torch.optim.SGD(
            ddp_model.parameters(),
            lr=0.1,
        )

        optimizer.step()

        # Verify parameters are identical across ranks.
        for parameter in ddp_model.parameters():

            reference_parameter = parameter.detach().clone()

            dist.all_reduce(
                reference_parameter,
                op=dist.ReduceOp.SUM,
            )

            reference_parameter /= world_size

            assert torch.allclose(
                parameter,
                reference_parameter,
                atol=1e-6,
            )

        print(
            f"Rank {rank}: Parameter synchronization PASSED",
            flush=True,
        )

    finally:
        cleanup_distributed()


def main():

    world_size = 2

    rendezvous_file = (
        Path(tempfile.gettempdir())
        / f"ddp_gradient_{uuid.uuid4().hex}"
    )

    init_method = rendezvous_file.as_uri()

    print("Starting two-process gradient synchronization test...")

    mp.spawn(
        train_worker,
        args=(world_size, init_method),
        nprocs=world_size,
        join=True,
    )

    print("\nDDP GRADIENT SYNCHRONIZATION TEST PASSED!")


if __name__ == "__main__":
    mp.freeze_support()
    main()
