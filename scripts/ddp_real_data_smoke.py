
"""
Real-data DDP integration smoke test.

Uses the existing:
    - LLaMma model
    - Packed TinyStories dataset
    - DistributedSampler and DataLoader
    - CausalLMLoss
    - Validation utility
    - Checkpoint utility

Runs a short BF16 training experiment on 2 GPUs.
This is NOT the full pretraining run.
"""

import os
import sys
from pathlib import Path
from contextlib import nullcontext

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.distributed as dist

from loguru import logger
from torch.nn.parallel import DistributedDataParallel as DDP

from configs.model_config import ModelConfig
from src.models.llama import Llamma

from src.data.dataset import (
    load_packed_datasets,
    create_distributed_sampler,
    create_dataloader,
)

from src.models.loss import CausalLMLoss
from src.training.validation import evaluate_model
from src.training.checkpoint import save_checkpoint


# ---------------------------------------------------------
# Smoke test configuration
# ---------------------------------------------------------

BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 2
MAX_STEPS = 20
VALIDATION_BATCHES = 2

LEARNING_RATE = 1e-4
MAX_GRAD_NORM = 1.0

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "checkpoints"
    / "ddp_real_data_smoke.pt"
)


def log(message):
    """Print process-aware messages."""
    print(message, flush=True)


def initialize():
    """Initialize CUDA and NCCL distributed execution."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if world_size != 2:
        raise RuntimeError(
            f"Expected 2 processes, received {world_size}."
        )

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(
        backend="nccl",
        device_id=device,
    )

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported.")

    return rank, local_rank, world_size, device


def main():
    """Execute real-data DDP integration test."""

    rank, local_rank, world_size, device = initialize()

    try:
        log(
            f"[Rank {rank}] Initialized on "
            f"{torch.cuda.get_device_name(local_rank)}"
        )

        # -------------------------------------------------
        # 1. Load actual packed datasets
        # -------------------------------------------------

        train_dataset, val_dataset = load_packed_datasets()

        train_sampler = create_distributed_sampler(
            dataset=train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=42,
            drop_last=True,
        )

        train_loader = create_dataloader(
            dataset=train_dataset,
            batch_size=BATCH_SIZE,
            sampler=train_sampler,
            shuffle=False,
            num_workers=0,
            drop_last=True,
        )

        val_loader = None

        if rank == 0:
            val_loader = create_dataloader(
                dataset=val_dataset,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=0,
                drop_last=False,
            )

        if len(train_loader) < GRAD_ACCUM_STEPS:
            raise RuntimeError(
                "Insufficient training batches for gradient accumulation."
            )

        log(
            f"[Rank {rank}] Dataset ready | "
            f"Train samples={len(train_dataset)} | "
            f"Local batches={len(train_loader)}"
        )

        # -------------------------------------------------
        # 2. Initialize model and DDP
        # -------------------------------------------------

        torch.manual_seed(42)

        model_config = ModelConfig()
        model = Llamma(config=model_config).to(device)

        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            betas=(0.9, 0.95),
            weight_decay=0.1,
        )

        criterion = CausalLMLoss()

        log(f"[Rank {rank}] Model wrapped with DDP.")

        # -------------------------------------------------
        # 3. Real-data training
        # -------------------------------------------------

        global_step = 0
        epoch = 0
        data_iterator = iter(train_loader)

        model.train()

        while global_step < MAX_STEPS:

            optimizer.zero_grad(set_to_none=True)

            accumulated_loss = 0.0

            for micro_step in range(GRAD_ACCUM_STEPS):

                try:
                    input_ids, labels = next(data_iterator)

                except StopIteration:
                    epoch += 1
                    train_sampler.set_epoch(epoch)
                    data_iterator = iter(train_loader)

                    try:
                        input_ids, labels = next(data_iterator)
                    except StopIteration as exc:
                        raise RuntimeError(
                            "Training DataLoader produced no batches."
                        ) from exc

                input_ids = input_ids.to(
                    device=device,
                    dtype=torch.long,
                    non_blocking=True,
                )

                labels = labels.to(
                    device=device,
                    dtype=torch.long,
                    non_blocking=True,
                )

                if input_ids.shape != labels.shape:
                    raise RuntimeError(
                        "Input and label shapes do not match."
                    )

                # Synchronize gradients only on the last
                # micro-batch of each optimizer update.
                sync_context = (
                    nullcontext()
                    if micro_step == GRAD_ACCUM_STEPS - 1
                    else model.no_sync()
                )

                with sync_context:
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                    ):
                        logits = model(input_ids)

                        loss = criterion(logits, labels)
                        scaled_loss = (
                            loss / GRAD_ACCUM_STEPS
                        )

                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f"Non-finite loss on rank {rank}."
                        )

                    scaled_loss.backward()

                accumulated_loss += loss.detach().item()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM,
            )

            if not torch.isfinite(grad_norm):
                raise RuntimeError(
                    f"Non-finite gradient norm on rank {rank}."
                )

            optimizer.step()

            global_step += 1

            # Report average loss across ranks.
            loss_tensor = torch.tensor(
                accumulated_loss / GRAD_ACCUM_STEPS,
                device=device,
                dtype=torch.float32,
            )

            dist.all_reduce(
                loss_tensor,
                op=dist.ReduceOp.AVG,
            )

            if global_step % 5 == 0:
                log(
                    f"[Rank {rank}] "
                    f"Step={global_step}/{MAX_STEPS} | "
                    f"Average Loss={loss_tensor.item():.5f} | "
                    f"Grad Norm={grad_norm.item():.4f} | "
                    f"GPU Memory="
                    f"{torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB"
                )

        log(f"[Rank {rank}] Training loop completed.")

        # -------------------------------------------------
        # 4. Validation on rank zero
        # -------------------------------------------------

        dist.barrier(device_ids=[local_rank])

        if rank == 0:
            log("Starting rank-0 validation.")

            # Use the underlying module so validation does
            # not invoke DDP forward collectives on rank 0 only.
            metrics = evaluate_model(
                model=model.module,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                max_batches=VALIDATION_BATCHES,
            )

            val_loss = metrics["val_loss"]

            # -------------------------------------------------
            # 5. Save real-data smoke checkpoint
            # -------------------------------------------------

            save_checkpoint(
                path=str(CHECKPOINT_PATH),
                model=model,
                optimizer=optimizer,
                scheduler=None,
                global_step=global_step,
                best_val_loss=val_loss,
                config={
                    "experiment": "ddp_real_data_smoke",
                    "world_size": world_size,
                    "batch_size_per_gpu": BATCH_SIZE,
                    "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
                    "sequence_length": 512,
                    "precision": "bfloat16",
                    "completed_steps": global_step,
                },
            )

            # Verify checkpoint can be reloaded.
            checkpoint = torch.load(
                CHECKPOINT_PATH,
                map_location="cpu",
                weights_only=False,
            )

            assert checkpoint["global_step"] == MAX_STEPS
            assert "model_state_dict" in checkpoint
            assert "optimizer_state_dict" in checkpoint

            log("PASS: Real-data checkpoint verification.")
            log(f"Validation loss: {val_loss:.6f}")
            log(f"Checkpoint: {CHECKPOINT_PATH}")

        # Both ranks finish validation/checkpoint stage.
        dist.barrier(device_ids=[local_rank])

        log(
            f"[Rank {rank}] REAL-DATA DDP SMOKE TEST PASSED."
        )

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
