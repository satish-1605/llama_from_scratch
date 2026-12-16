
"""
Two-process CPU/Gloo DDP integration smoke test.

Tests:
1. Process-group initialization.
2. DDP model initialization.
3. no_sync() gradient accumulation.
4. Gradient synchronization.
5. Parameter synchronization.
6. Rank-0-only checkpoint saving.
"""

import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from torch.nn.parallel import DistributedDataParallel as DDP

def train_worker(rank, world_size, init_method, checkpoint_path):
    """Run a small DDP training test on one CPU process."""

    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )

    try:
        torch.manual_seed(42)
        # 1. Create and wrap model.
        model = nn.Linear(4, 2, bias=False)
        ddp_model = DDP(model)

        optimizer = torch.optim.SGD(
            ddp_model.parameters(),
            lr=0.01,
        )

        optimizer.zero_grad(set_to_none=True)

        # Each rank receives different input.
        target = torch.zeros(2, 2)

        x1 = torch.full((2, 4), float(rank + 1))
        x2 = torch.full((2, 4), float(rank + 2))

        # 2. First micro-batch: no gradient synchronization.
        with ddp_model.no_sync():
            output = ddp_model(x1)
            loss = nn.functional.mse_loss(output, target)
            loss.backward()

        # Capture local gradients before synchronization.
        local_grad = next(ddp_model.parameters()).grad.detach().clone()

        gathered_grads = [
            torch.zeros_like(local_grad)
            for _ in range(world_size)
        ]

        dist.all_gather(gathered_grads, local_grad)
        if rank == 0:
            assert not torch.allclose(
                gathered_grads[0],
                gathered_grads[1],
                atol=1e-6,
            ), "no_sync() did not preserve different local gradients."

            print("PASS: no_sync() preserved local gradients.")

        # 3. Second micro-batch: normal synchronized backward.
        output = ddp_model(x2)
        loss = nn.functional.mse_loss(output, target)
        loss.backward()

        # 4. Verify gradients are synchronized.
        for parameter in ddp_model.parameters():
            local_grad = parameter.grad.detach().clone()

            gathered_grads = [
                torch.zeros_like(local_grad)
                for _ in range(world_size)
            ]

            dist.all_gather(gathered_grads, local_grad)

            assert torch.allclose(
                gathered_grads[0],
                gathered_grads[1],
                atol=1e-6,
            ), "Gradient synchronization failed."

        if rank == 0:
            print("PASS: Gradient synchronization.")

        # 5. Optimizer update.
        optimizer.step()

        # Verify parameters remain identical.
        for parameter in ddp_model.parameters():
            local_parameter = parameter.detach().clone()

            gathered_parameters = [
                torch.zeros_like(local_parameter)
                for _ in range(world_size)
            ]

            dist.all_gather(
                gathered_parameters,
                local_parameter,
            )

            assert torch.allclose(
                gathered_parameters[0],
                gathered_parameters[1],
                atol=1e-6,
            ), "Parameter synchronization failed."

        if rank == 0:
            print("PASS: Parameter synchronization.")

        # 6. Only rank 0 saves the checkpoint.
        if rank == 0:
            torch.save(
                {
                    "writer_rank": rank,
                    "model_state_dict": ddp_model.module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                checkpoint_path,
            )

            print("PASS: Rank 0 saved checkpoint.")

        # Wait until rank 0 finishes saving.
        dist.barrier()

        # 7. Both ranks verify checkpoint.
        assert Path(checkpoint_path).is_file()

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        assert checkpoint["writer_rank"] == 0

        if rank == 0:
            print("PASS: Checkpoint verification.")

        print(f"Rank {rank}: All checks passed.")

    finally:
        dist.destroy_process_group()


def main():
    world_size = 2

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir = Path(temp_dir)

        rendezvous_file = temp_dir / "ddp_rendezvous"
        checkpoint_path = temp_dir / "ddp_checkpoint.pt"

        init_method = rendezvous_file.as_uri()

        print("Starting two-process CPU/Gloo DDP integration test...")

        mp.spawn(
            train_worker,
            args=(
                world_size,
                init_method,
                str(checkpoint_path),
            ),
            nprocs=world_size,
            join=True,
        )

        print("\nDDP CPU INTEGRATION TEST PASSED!")


if __name__ == "__main__":
    main()

