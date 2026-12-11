
"""
GPU-based DDP smoke test for the LLaMA-style model.

Validates:
    - 2-GPU CUDA/NCCL initialization
    - Existing LLaMA model construction
    - DDP wrapping
    - BF16 forward/backward
    - Gradient synchronization
    - Optimizer updates
    - Rank-0 checkpoint saving and reload

This is a smoke test, NOT full pretraining.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from loguru import logger
from torch.nn.parallel import DistributedDataParallel as DDP

from configs.model_config import ModelConfig
from src.models.llama import Llamma


def log(message):
    """Print rank-aware smoke-test messages."""
    print(message, flush=True)


def extract_logits(output):
    """Extract logits from common model output formats."""
    if isinstance(output, torch.Tensor):
        return output

    if isinstance(output, dict):
        if "logits" in output:
            return output["logits"]

    if isinstance(output, (tuple, list)) and len(output) > 0:
        if isinstance(output[0], torch.Tensor):
            return output[0]

    if hasattr(output, "logits"):
        return output.logits

    raise TypeError(
        f"Unsupported model output type: {type(output)}"
    )


def main():
    """Run the two-GPU DDP smoke test."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if world_size != 2:
        raise RuntimeError(
            f"Expected 2 processes, received {world_size}."
        )

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # Initialize NCCL process group.
    dist.init_process_group(backend="nccl")

    try:
        log(
            f"[Rank {rank}] Connected to "
            f"{torch.cuda.get_device_name(local_rank)}"
        )

        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "BF16 is not supported on this GPU."
            )

        # Same seed before model initialization.
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        # Build existing project model.
        config = ModelConfig()
        model = Llamma(config=config).to(device)

        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )

        # Different random data on each rank.
        torch.manual_seed(42 + rank)
        torch.cuda.manual_seed_all(42 + rank)

        # Use a small synthetic batch for infrastructure testing.
        batch_size = 2
        sequence_length = 128
        vocab_size = config.vocab_size

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=1e-4,
        )

        log(f"[Rank {rank}] Model and DDP initialized.")

        for step in range(1, 101):
            input_ids = torch.randint(
                0,
                vocab_size,
                (batch_size, sequence_length),
                device=device,
            )

            targets = torch.randint(
                0,
                vocab_size,
                (batch_size, sequence_length),
                device=device,
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                output = model(input_ids)
                logits = extract_logits(output)

                loss = F.cross_entropy(
                    logits.reshape(-1, vocab_size).float(),
                    targets.reshape(-1),
                )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at step {step}, rank {rank}"
                )

            loss.backward()

            # Verify that all ranks have identical gradients
            # after DDP's gradient all-reduce.
            if step == 1:
                for parameter in model.parameters():
                    if parameter.grad is None:
                        continue

                    reference_grad = parameter.grad.detach().clone()

                    dist.broadcast(reference_grad, src=0)

                    if not torch.allclose(
                        parameter.grad,
                        reference_grad,
                        atol=1e-5,
                        rtol=1e-4,
                    ):
                        raise RuntimeError(
                            f"Gradient synchronization failed "
                            f"at rank {rank}."
                        )

                if rank == 0:
                    log("PASS: Gradient synchronization.")

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            if step % 20 == 0:
                log(
                    f"[Rank {rank}] Step={step} "
                    f"Loss={loss.item():.4f} "
                    f"Memory={torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB"
                )

        # Verify parameters are identical across GPUs.
        for parameter in model.module.parameters():
            reference = parameter.detach().clone()
            dist.broadcast(reference, src=0)

            if not torch.allclose(
                parameter,
                reference,
                atol=1e-6,
                rtol=1e-5,
            ):
                raise RuntimeError(
                    f"Parameter synchronization failed on rank {rank}."
                )

        log(f"[Rank {rank}] PASS: Parameter synchronization.")

        # Only rank zero saves the checkpoint.
        checkpoint_path = Path(
            "artifacts/checkpoints/ddp_gpu_smoke.pt"
        )

        if rank == 0:
            checkpoint_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            torch.save(
                {
                    "model_state_dict": model.module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "completed_steps": 100,
                    "world_size": world_size,
                },
                checkpoint_path,
            )

            log(f"PASS: Checkpoint saved at {checkpoint_path}")

            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

            assert checkpoint["completed_steps"] == 100
            assert checkpoint["world_size"] == 2

            log("PASS: Checkpoint reload and verification.")

        dist.barrier()

        torch.cuda.synchronize(device)

        log(
            f"[Rank {rank}] GPU smoke test completed successfully."
        )

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()