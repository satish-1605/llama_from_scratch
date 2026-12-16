
"""
Two-GPU DDP throughput and memory benchmark.

Uses:
    - Existing LLaMma architecture
    - Existing packed TinyStories dataset
    - DistributedSampler
    - CausalLMLoss
    - BF16 autocast
    - DDP gradient synchronization
    - Gradient accumulation

Does not modify production training configuration.
Does not overwrite existing checkpoints.
"""

import os
import sys
import time
from pathlib import Path
from contextlib import nullcontext

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP

from loguru import logger

from configs.model_config import ModelConfig
from configs.train_config import TrainConfig
from configs.ddp_config import DDPConfig

from src.models.llama import Llamma
from src.models.loss import CausalLMLoss

from src.data.dataset import (
    load_packed_datasets,
    create_distributed_sampler,
    create_dataloader,
)

from src.training.distributed import (
    initialize_distributed,
    cleanup_distributed,
)

from src.training.optimizer import create_adamw_optimizer


# ---------------------------------------------------------
# Benchmark settings
# ---------------------------------------------------------

BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 4

WARMUP_STEPS = 5
BENCHMARK_STEPS = 30

LEARNING_RATE = 3e-4
MAX_GRAD_NORM = 1.0

SEQUENCE_LENGTH = 512


def log(message):
    """Print benchmark information."""
    print(message, flush=True)


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported.")

    # -----------------------------------------------------
    # 1. Initialize distributed environment
    # -----------------------------------------------------

    ddp_config = DDPConfig(backend="nccl")

    context = initialize_distributed(ddp_config)

    rank = context.rank
    device = context.device
    world_size = context.world_size

    try:

        if world_size != 2:
            raise RuntimeError(
                f"Expected 2 GPUs, received {world_size}."
            )

        log(
            f"[Rank {rank}] Running on "
            f"{torch.cuda.get_device_name(device)}"
        )

        # -------------------------------------------------
        # 2. Load actual training dataset
        # -------------------------------------------------

        train_dataset, _ = load_packed_datasets()

        sampler = create_distributed_sampler(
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
            sampler=sampler,
            shuffle=False,
            num_workers=0,
            drop_last=True,
        )

        if len(train_loader) < GRAD_ACCUM_STEPS:
            raise RuntimeError(
                "Insufficient training batches."
            )

        log(
            f"[Rank {rank}] Dataset loaded | "
            f"Samples={len(train_dataset)} | "
            f"Local batches={len(train_loader)}"
        )

        # -------------------------------------------------
        # 3. Initialize model
        # -------------------------------------------------

        torch.manual_seed(42)

        model_config = ModelConfig()

        if model_config.max_seq_len != SEQUENCE_LENGTH:
            raise ValueError(
                "Benchmark sequence length does not match "
                "ModelConfig.max_seq_len."
            )

        model = Llamma(config=model_config).to(device)

        model = DDP(
            model,
            device_ids=[context.local_rank],
            output_device=context.local_rank,
            broadcast_buffers=False,
        )

        optimizer = create_adamw_optimizer(
            model=model,
            lr=LEARNING_RATE,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.1,
        )

        criterion = CausalLMLoss()

        log(f"[Rank {rank}] Model initialized.")

        # -------------------------------------------------
        # 4. Prepare training iterator
        # -------------------------------------------------

        data_iterator = iter(train_loader)
        epoch = 0

        total_steps = WARMUP_STEPS + BENCHMARK_STEPS

        optimizer.zero_grad(set_to_none=True)

        torch.cuda.reset_peak_memory_stats(device)

        measured_start = None
        measured_end = None

        measured_losses = []

        # -------------------------------------------------
        # 5. Training benchmark
        # -------------------------------------------------

        model.train()

        for step in range(1, total_steps + 1):

            step_loss = 0.0

            for micro_step in range(GRAD_ACCUM_STEPS):

                try:
                    input_ids, labels = next(data_iterator)

                except StopIteration:

                    epoch += 1
                    sampler.set_epoch(epoch)

                    data_iterator = iter(train_loader)

                    try:
                        input_ids, labels = next(data_iterator)

                    except StopIteration as exc:
                        raise RuntimeError(
                            "Training DataLoader is empty."
                        ) from exc

                input_ids = input_ids.to(
                    device,
                    dtype=torch.long,
                    non_blocking=True,
                )

                labels = labels.to(
                    device,
                    dtype=torch.long,
                    non_blocking=True,
                )

                if input_ids.shape != labels.shape:
                    raise ValueError(
                        "Input and label shapes differ."
                    )

                if input_ids.shape[1] != SEQUENCE_LENGTH:
                    raise ValueError(
                        f"Expected sequence length "
                        f"{SEQUENCE_LENGTH}, received "
                        f"{input_ids.shape[1]}."
                    )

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
                            f"Non-finite loss at step {step}."
                        )

                    scaled_loss.backward()

                step_loss += loss.detach().float().item()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM,
            )

            if not torch.isfinite(grad_norm):
                raise RuntimeError(
                    f"Non-finite gradient at step {step}."
                )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # Synchronize CUDA before measuring elapsed time.
            if step == WARMUP_STEPS:
                torch.cuda.synchronize(device)
                dist.barrier()

                if rank == 0:
                    measured_start = time.perf_counter()

            elif step > WARMUP_STEPS:
                torch.cuda.synchronize(device)

                if step == total_steps:
                    dist.barrier()

                    if rank == 0:
                        measured_end = time.perf_counter()

            # Aggregate loss across GPUs.
            loss_tensor = torch.tensor(
                step_loss / GRAD_ACCUM_STEPS,
                device=device,
                dtype=torch.float32,
            )

            dist.all_reduce(
                loss_tensor,
                op=dist.ReduceOp.AVG,
            )

            if step > WARMUP_STEPS:

                measured_losses.append(
                    loss_tensor.item()
                )

            if step % 5 == 0:
                log(
                    f"[Rank {rank}] "
                    f"Step={step}/{total_steps} | "
                    f"Loss={loss_tensor.item():.5f} | "
                    f"Memory="
                    f"{torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB"
                )

        # -------------------------------------------------
        # 6. Collect benchmark metrics
        # -------------------------------------------------

        torch.cuda.synchronize(device)

        peak_memory = torch.tensor(
            torch.cuda.max_memory_allocated(device),
            device=device,
            dtype=torch.float64,
        )

        dist.all_reduce(
            peak_memory,
            op=dist.ReduceOp.MAX,
        )

        elapsed = measured_end - measured_start

        global_batch = (
            BATCH_SIZE
            * GRAD_ACCUM_STEPS
            * world_size
        )

        tokens_per_step = (
            global_batch * SEQUENCE_LENGTH
        )

        total_tokens = (
            tokens_per_step * BENCHMARK_STEPS
        )

        tokens_per_second = (
            total_tokens / elapsed
        )

        avg_step_time = (
            elapsed / BENCHMARK_STEPS
        )

        # -------------------------------------------------
        # 7. Report results
        # -------------------------------------------------

        if rank == 0:

            log("\n" + "=" * 60)
            log("DDP THROUGHPUT BENCHMARK RESULTS")
            log("=" * 60)

            log(f"GPUs                 : {world_size}")
            log(f"Batch per GPU        : {BATCH_SIZE}")
            log(f"Gradient accumulation: {GRAD_ACCUM_STEPS}")
            log(f"Sequence length      : {SEQUENCE_LENGTH}")
            log(f"Precision             : BF16")
            log(f"Warmup steps          : {WARMUP_STEPS}")
            log(f"Measured steps        : {BENCHMARK_STEPS}")

            log("-" * 60)

            log(f"Global batch          : {global_batch}")
            log(f"Tokens per step       : {tokens_per_step:,}")
            log(f"Total measured tokens: {total_tokens:,}")

            log(f"Total benchmark time  : {elapsed:.2f} seconds")
            log(f"Average step time     : {avg_step_time:.4f} seconds")

            log(f"Aggregate tokens/sec  : {tokens_per_second:,.2f}")

            log(
                f"Peak VRAM per GPU     : "
                f"{peak_memory.item() / 1024**3:.2f} GB"
            )

            log(
                f"Average measured loss : "
                f"{sum(measured_losses) / len(measured_losses):.5f}"
            )

            estimated_hours = (
                avg_step_time * 10000 / 3600
            )

            log("-" * 60)

            log(
                f"Estimated 10,000-step time "
                f"(training only): {estimated_hours:.2f} hours"
            )

            log("=" * 60)

            log("BENCHMARK COMPLETED SUCCESSFULLY.")

        dist.barrier()

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
