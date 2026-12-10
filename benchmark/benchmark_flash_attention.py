
"""
Benchmark: PyTorch fused GQA SDPA vs custom Triton FlashAttention.

Metrics:
    - Median forward latency
    - P95 forward latency
    - Peak allocated memory
    - Peak reserved memory
    - Effective attention throughput

Inference-only benchmark.
"""

import gc
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from loguru import logger

from src.ops.flash_attention_triton import flash_attention_triton


DEVICE = "cuda"
DTYPE = torch.bfloat16

WARMUP_ITERATIONS = 30
BENCHMARK_ITERATIONS = 100
NUM_ROUNDS = 5

OUTPUT_DIR = Path("benchmark_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


CONFIGS = [
    {"name": "small", "batch": 1, "seq": 128},
    {"name": "medium", "batch": 1, "seq": 512},
    {"name": "large", "batch": 2, "seq": 512},
    {"name": "longer", "batch": 1, "seq": 1024},
    {"name": "larger_batch", "batch": 4, "seq": 512},
]

H_Q = 6
H_KV = 2
HEAD_DIM = 64


def create_inputs(batch, seq_len):
    """Create identical GQA inputs for both implementations."""

    torch.manual_seed(42)

    q = torch.randn(
        batch, H_Q, seq_len, HEAD_DIM,
        device=DEVICE,
        dtype=DTYPE,
    )

    k = torch.randn(
        batch, H_KV, seq_len, HEAD_DIM,
        device=DEVICE,
        dtype=DTYPE,
    )

    v = torch.randn_like(k)

    return q, k, v


def reference_attention(q, k, v):
    """Optimized PyTorch fused GQA reference."""

    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        is_causal=True,
        enable_gqa=True,
    )


def measure_latency(fn):
    """Measure CUDA forward latency using CUDA events."""

    for _ in range(WARMUP_ITERATIONS):
        fn()

    torch.cuda.synchronize()

    round_latencies = []

    for _ in range(NUM_ROUNDS):

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(BENCHMARK_ITERATIONS):
            fn()

        end.record()
        end.synchronize()

        elapsed_ms = start.elapsed_time(end)

        avg_ms = elapsed_ms / BENCHMARK_ITERATIONS

        round_latencies.append(avg_ms)

    return {
        "median_ms": statistics.median(round_latencies),
        "p95_ms": sorted(round_latencies)[
            min(
                len(round_latencies) - 1,
                int(0.95 * len(round_latencies)),
            )
        ],
        "rounds_ms": round_latencies,
    }


def measure_memory(fn):
    """
    Measure incremental peak allocated and reserved GPU memory.

    Inputs are allocated before this function, so the reported
    memory measures additional attention execution memory.
    """

    gc.collect()
    torch.cuda.synchronize()

    baseline_allocated = torch.cuda.memory_allocated()
    baseline_reserved = torch.cuda.memory_reserved()

    torch.cuda.reset_peak_memory_stats()

    output = fn()

    torch.cuda.synchronize()

    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    allocated_delta = max(
        0,
        peak_allocated - baseline_allocated,
    )

    reserved_delta = max(
        0,
        peak_reserved - baseline_reserved,
    )

    del output
    torch.cuda.synchronize()

    return {
        "peak_allocated_mb": allocated_delta / (1024 ** 2),
        "peak_reserved_mb": peak_reserved / (1024 ** 2),
        "baseline_reserved_mb": baseline_reserved / (1024 ** 2),
    }


def benchmark_backend(name, fn):

    latency = measure_latency(fn)
    memory = measure_memory(fn)

    return {
        "backend": name,
        **latency,
        **memory,
    }


def numerical_comparison(q, k, v):

    with torch.inference_mode():

        reference = reference_attention(q, k, v)

        actual = flash_attention_triton(q, k, v)

    difference = (
        actual.float() - reference.float()
    ).abs()

    return {
        "max_abs_error": difference.max().item(),
        "mean_abs_error": difference.mean().item(),
        "allclose": torch.allclose(
            actual,
            reference,
            atol=2e-2,
            rtol=2e-2,
        ),
    }


def run_benchmark():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support BF16.")

    logger.info("GPU: {}", torch.cuda.get_device_name(0))
    logger.info("Dtype: {}", DTYPE)

    all_results = []

    for config in CONFIGS:

        batch = config["batch"]
        seq_len = config["seq"]

        logger.info(
            "Benchmarking {} | B={} | T={}",
            config["name"],
            batch,
            seq_len,
        )

        q, k, v = create_inputs(batch, seq_len)

        with torch.inference_mode():

            correctness = numerical_comparison(q, k, v)

            if not correctness["allclose"]:
                logger.error(
                    "Numerical comparison failed: {}",
                    correctness,
                )
                raise AssertionError(
                    f"Numerical mismatch for {config['name']}"
                )

            reference_result = benchmark_backend(
                "pytorch_fused_sdpa",
                lambda: reference_attention(q, k, v),
            )

            triton_result = benchmark_backend(
                "triton_flash",
                lambda: flash_attention_triton(q, k, v),
            )

        result = {
            **config,
            "dtype": str(DTYPE),
            "correctness": correctness,
            "reference": reference_result,
            "triton": triton_result,
            "latency_speedup": (
                reference_result["median_ms"]
                / triton_result["median_ms"]
            ),
        }

        all_results.append(result)

        logger.info(
            "{} | SDPA={:.4f} ms | Triton={:.4f} ms | "
            "Speedup={:.3f}x",
            config["name"],
            reference_result["median_ms"],
            triton_result["median_ms"],
            result["latency_speedup"],
        )

        del q, k, v
        gc.collect()
        torch.cuda.synchronize()

    output_path = OUTPUT_DIR / "flash_attention_benchmark.json"

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=4)

    logger.success("Benchmark saved: {}", output_path)


if __name__ == "__main__":
    run_benchmark()
