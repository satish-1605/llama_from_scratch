
"""Evaluate language-model quality at different context lengths."""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma


def load_checkpoint(path):
    """Load trained checkpoint."""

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
    """Create context-specific model configuration."""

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
                    f"Missing YaRN config field: {key}"
                )

            config[key] = value

    return ModelConfig(**config)


def load_tokens(path):
    """Load validation token IDs from a PyTorch artifact."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(data, dict):
        if "input_ids" not in data:
            raise KeyError(
                "Dataset dictionary must contain input_ids."
            )
        data = data["input_ids"]

    if not isinstance(data, torch.Tensor):
        raise TypeError(
            "Validation data must be a torch.Tensor."
        )

    if data.dtype != torch.long:
        raise TypeError(
            "Validation token IDs must have dtype torch.long."
        )

    if data.ndim not in (1, 2):
        raise ValueError(
            "Expected token IDs with shape [N] or [B,T]."
        )

    return data.reshape(-1).contiguous()


def evaluate_perplexity(
    model,
    tokens,
    context_length,
    device,
    max_windows=None,
):
    """
    Evaluate next-token cross entropy.

    Each independent window predicts its following tokens.
    The first token of each window is used as context.
    """

    total_loss = 0.0
    total_tokens = 0
    num_windows = 0

    # Each window requires at least two tokens.
    usable_length = (
        (tokens.numel() - 1) // context_length
    ) * context_length

    if usable_length < context_length:
        raise ValueError(
            f"Not enough validation tokens for context "
            f"{context_length}. Need at least "
            f"{context_length + 1} tokens."
        )

    model.eval()

    with torch.inference_mode():

        for start in range(
            0,
            usable_length,
            context_length,
        ):

            if max_windows is not None and num_windows >= max_windows:
                break

            window = tokens[
                start:start + context_length + 1
            ]

            if window.numel() != context_length + 1:
                continue

            input_ids = window[:-1].unsqueeze(0).to(device)
            labels = window[1:].unsqueeze(0).to(device)

            logits = model(input_ids)

            loss_sum = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                labels.reshape(-1),
                reduction="sum",
            )

            total_loss += loss_sum.item()
            total_tokens += labels.numel()
            num_windows += 1

    if total_tokens == 0:
        raise RuntimeError("No validation predictions evaluated.")

    mean_loss = total_loss / total_tokens
    perplexity = torch.exp(
        torch.tensor(mean_loss, dtype=torch.float64)
    ).item()

    return {
        "context_length": context_length,
        "num_windows": num_windows,
        "evaluated_tokens": total_tokens,
        "cross_entropy": mean_loss,
        "perplexity": perplexity,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="artifacts/checkpoints/best.pt",
    )

    parser.add_argument(
        "--validation-data",
        required=True,
        help="Path to packed validation token IDs (.pt).",
    )

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    parser.add_argument(
        "--max-windows",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--output",
        default="artifacts/experiments/long_context_quality.csv",
    )

    args = parser.parse_args()

    if args.max_windows is not None and args.max_windows <= 0:
        raise ValueError("--max-windows must be positive.")

    device = torch.device(args.device)

    checkpoint, base_config = load_checkpoint(args.checkpoint)
    tokens = load_tokens(args.validation_data)

    results = []

    experiments = [
        (512, False, "Original RoPE"),
        (2048, True, "YaRN"),
    ]

    for context_length, use_yarn, name in experiments:

        logger.info(
            "Evaluating {} | context={}",
            name,
            context_length,
        )

        config = build_config(
            base_config,
            context_length,
            use_yarn,
        )

        model = Llamma(config)

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        model.to(device)
        model.eval()

        metrics = evaluate_perplexity(
            model=model,
            tokens=tokens,
            context_length=context_length,
            device=device,
            max_windows=args.max_windows,
        )

        metrics["experiment"] = name
        results.append(metrics)

        logger.success(
            "{} | Loss={:.5f} | PPL={:.5f} | Tokens={}",
            name,
            metrics["cross_entropy"],
            metrics["perplexity"],
            metrics["evaluated_tokens"],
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

    logger.success("Quality results saved: {}", output_path)


if __name__ == "__main__":
    main()
