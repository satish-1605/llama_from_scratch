import time
from typing import Dict, Any
import torch

from loguru import logger
from src.generation.generate import generate

def benchmark_generation(
        model,
        input_ids: torch.Tensor,
        max_new_tokens : int,
        **generation_kwargs,     
        )-> Dict[str, Any]:

    """
    Benchmark autoregressive generation.

    Returns:
        Dictionary containing generated output and performance metrics.
    """

    device = input_ids.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()

    output_ids = generate(
        model = model,
        input_ids= input_ids,
        max_new_tokens= max_new_tokens,
        **generation_kwargs
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed_time = time.perf_counter() - start_time
    prompt_length = input_ids.shape[-1]

    generated_token_count = output_ids.shape[-1] - prompt_length

    total_generated_tokens = (generated_token_count * input_ids.shape[0])

    tokens_per_second = (
        total_generated_tokens / elapsed_time
        if elapsed_time > 0 else 0.0
    )

    average_token_latency_ms = (elapsed_time * 1000 / generated_token_count
                                if generated_token_count > 0 else 0.0)

    peak_memory_mb = None

    if device.type == "cuda":
        peak_memory_mb = (
            torch.cuda.max_memory_allocated(device) /(1024 ** 2)
        )

    metrics = {
        "elapsed_seconds": elapsed_time,
        "generated_tokens_per_sequence": generated_token_count,
        "total_generated_tokens": total_generated_tokens,
        "tokens_per_second": tokens_per_second,
        "average_token_latency_ms": average_token_latency_ms,
        "peak_memory_mb": peak_memory_mb,
    }

    logger.info(
        "Generation benchmark | Time={:.3f}s | "
        "Tokens={} | Throughput={:.2f} tokens/s | "
        "Latency={:.2f} ms/token | Peak Memory={} MB",
        elapsed_time,
        total_generated_tokens,
        tokens_per_second,
        average_token_latency_ms,
        (
            f"{peak_memory_mb:.2f}"
            if peak_memory_mb is not None
            else "N/A"
        ),
    )

    return {
        "output_ids": output_ids,
        "metrics": metrics,
    }



