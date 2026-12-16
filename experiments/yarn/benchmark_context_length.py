
"""Benchmark autoregressive generation at different context lengths."""

import argparse
import csv
import time
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.generation.generate import generate


def load_checkpoint(path):
    """Load checkpoint and model configuration."""

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("Missing model_state_dict.")

    config = checkpoint.get("config", {}).get("model_config")

    if config is None:
        raise KeyError("Missing config['model_config'].")

    return checkpoint, config


def build_config(base_config, context_length, use_yarn):
    """Create original RoPE or YaRN configuration."""

    config = dict(base_config)

    config["max_seq_len"] = context_length
    config["attention_backend"] = "sdpa"

    if use_yarn:

        required = {
            "rope_scaling_type": "yarn",
            "rope_scaling_factor": 4.0,
            "original_max_position_embeddings": 512,
            "yarn_beta_fast": 32.0,
            "yarn_beta_slow": 1.0,
        }

        for key, value in required.items():

            if key not in config and not hasattr(ModelConfig, key):
                raise RuntimeError(
                    f"ModelConfig is missing YaRN field: {key}"
                )

            config[key] = value

    return ModelConfig(**config)


def benchmark_generation(
    model,
    input_ids,
    max_new_tokens,
    repeats,
):
    """Measure cached autoregressive generation performance."""

    device = input_ids.device

    # Warm-up.
    with torch.inference_mode():
        generate(
            model=model,
            input_ids=input_ids,
            max_new_tokens=min(2, max_new_tokens),
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    timings = []
    generated_tokens = []

    for _ in range(repeats):

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():
            output_ids = generate(
                model=model,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        timings.append(elapsed)

        generated_tokens.append(
            output_ids.shape[-1] - input_ids.shape[-1]
        )

    avg_time = sum(timings) / len(timings)
    avg_tokens = sum(generated_tokens) / len(generated_tokens)

    throughput = (
        avg_tokens / avg_time
        if avg_time > 0
        else 0.0
    )

    peak_memory = None

    if device.type == "cuda":
        peak_memory = (
            torch.cuda.max_memory_allocated(device)
            / (1024 ** 2)
        )

    return {
        "elapsed_seconds": avg_time,
        "generated_tokens": avg_tokens,
        "tokens_per_second": throughput,
        "average_token_latency_ms": (
            avg_time * 1000 / avg_tokens
            if avg_tokens > 0
            else 0.0
        ),
        "peak_memory_mb": peak_memory,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="artifacts/checkpoints/best.pt",
    )

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    parser.add_argument(
        "--new-tokens",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--output",
        default="artifacts/experiments/context_benchmark.csv",
    )

    args = parser.parse_args()

    if args.new_tokens <= 0 or args.repeats <= 0:
        raise ValueError(
            "new-tokens and repeats must be positive."
        )

    device = torch.device(args.device)

    checkpoint, base_config = load_checkpoint(args.checkpoint)

    state_dict = checkpoint["model_state_dict"]

    experiments = [
    # Original RoPE: total sequence must remain <= 512.
    (512, False, 128, "Original RoPE"),
    (512, False, 480, "Original RoPE"),

    # YaRN: total sequence must remain <= 2048.
    (2048, True, 128, "YaRN"),
    (2048, True, 512, "YaRN"),
    (2048, True, 1024, "YaRN"),
    (2048, True, 2016, "YaRN"),
]

    results = []

    loaded_models = {}

    for context_length, use_yarn, prompt_length, name in experiments:

        if prompt_length + args.new_tokens > context_length:
            raise ValueError(
                f"Prompt {prompt_length} + generation "
                f"{args.new_tokens} exceeds context {context_length}."
            )

        logger.info(
            "Benchmarking {} | prompt={} | context={}",
            name,
            prompt_length,
            context_length,
        )

        # Reuse model for experiments with identical configuration.
        model_key = (context_length, use_yarn)

        if model_key not in loaded_models:

            config = build_config(
                base_config,
                context_length,
                use_yarn,
            )

            model = Llamma(config)

            model.load_state_dict(
                state_dict,
                strict=True,
            )

            model.to(device)
            model.eval()

            loaded_models[model_key] = model

        model = loaded_models[model_key]

        torch.manual_seed(42)

        input_ids = torch.randint(
            low=0,
            high=model.vocab_size,
            size=(1, prompt_length),
            dtype=torch.long,
            device=device,
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()

        metrics = benchmark_generation(
            model=model,
            input_ids=input_ids,
            max_new_tokens=args.new_tokens,
            repeats=args.repeats,
        )

        result = {
            "experiment": name,
            "context_length": context_length,
            "prompt_length": prompt_length,
            "requested_new_tokens": args.new_tokens,
            **metrics,
        }

        results.append(result)

        logger.success(
            "{} | Prompt={} | Throughput={:.2f} tokens/sec | "
            "Latency={:.2f} ms/token | Memory={} MB",
            name,
            prompt_length,
            metrics["tokens_per_second"],
            metrics["average_token_latency_ms"],
            metrics["peak_memory_mb"],
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    logger.success("Benchmark results saved: {}", output_path)


if __name__ == "__main__":
    main()
