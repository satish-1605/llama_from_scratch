
"""Compare original RoPE and YaRN context configurations."""

import argparse
import csv
import time
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma


def load_checkpoint(path):
    """Load checkpoint and recover its model configuration."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("Missing model_state_dict.")

    config_dict = checkpoint.get("config", {}).get("model_config")

    if config_dict is None:
        raise KeyError("Missing config['model_config'].")

    return checkpoint, config_dict


def build_config(base_config, context_length, use_yarn):
    """Build baseline or YaRN ModelConfig."""

    config_dict = dict(base_config)

    config_dict["max_seq_len"] = context_length
    config_dict["attention_backend"] = "sdpa"

    # These fields must exist in the updated ModelConfig.
    yarn_fields = {
        "rope_scaling_type": "yarn" if use_yarn else "none",
        "rope_scaling_factor": 4.0 if use_yarn else 1.0,
        "original_max_position_embeddings": 512,
        "yarn_beta_fast": 32.0,
        "yarn_beta_slow": 1.0,
        "yarn_attention_factor": None,
    }

    for name, value in yarn_fields.items():
        if name in config_dict:
            config_dict[name] = value
        elif hasattr(ModelConfig, name):
            config_dict[name] = value
        else:
            # Fail rather than silently running an unscaled model.
            if use_yarn:
                raise RuntimeError(
                    f"ModelConfig is missing YaRN field: {name}. "
                    "Update ModelConfig before running this experiment."
                )

    return ModelConfig(**config_dict)


def load_experiment_model(
    checkpoint_state,
    base_config,
    context_length,
    use_yarn,
    device,
):
    """Construct model and load identical trained weights."""

    config = build_config(
        base_config,
        context_length,
        use_yarn,
    )

    model = Llamma(config)

    model.load_state_dict(
        checkpoint_state,
        strict=True,
    )

    model.to(device)
    model.eval()

    return model


def benchmark_forward(model, input_ids, warmup=2, repeats=5):
    """Measure forward latency and peak GPU memory."""

    device = input_ids.device

    for _ in range(warmup):
        with torch.inference_mode():
            model(input_ids)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    timings = []

    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():
            logits = model(input_ids)

        if device.type == "cuda":
            torch.cuda.synchronize()

        timings.append(time.perf_counter() - start)

    peak_memory = None

    if device.type == "cuda":
        peak_memory = (
            torch.cuda.max_memory_allocated(device)
            / (1024 ** 2)
        )

    return {
        "latency_ms": 1000 * sum(timings) / len(timings),
        "peak_memory_mb": peak_memory,
        "logits_shape": tuple(logits.shape),
        "finite_logits": bool(torch.isfinite(logits).all()),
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
        "--output",
        default="artifacts/experiments/context_comparison.csv",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    checkpoint, base_config = load_checkpoint(args.checkpoint)

    state_dict = checkpoint["model_state_dict"]

    results = []

    experiments = [
        (512, False, "Original RoPE"),
        (2048, True, "YaRN"),
    ]

    for context_length, use_yarn, name in experiments:

        logger.info(
            "Running {} with context={}",
            name,
            context_length,
        )

        model = load_experiment_model(
            state_dict,
            base_config,
            context_length,
            use_yarn,
            device,
        )

        input_ids = torch.randint(
            0,
            model.vocab_size,
            (args.batch_size, context_length),
            device=device,
        )

        metrics = benchmark_forward(
            model,
            input_ids,
            repeats=args.repeats,
        )

        result = {
            "experiment": name,
            "context_length": context_length,
            "latency_ms": metrics["latency_ms"],
            "peak_memory_mb": metrics["peak_memory_mb"],
            "logits_shape": str(metrics["logits_shape"]),
            "finite_logits": metrics["finite_logits"],
        }

        results.append(result)

        logger.success(
            "{} | Latency={:.2f} ms | Memory={} MB",
            name,
            metrics["latency_ms"],
            metrics["peak_memory_mb"],
        )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(results)

    logger.success("Results saved to {}", output_path)


if __name__ == "__main__":
    main()
