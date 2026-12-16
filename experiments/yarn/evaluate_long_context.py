
"""Evaluate language-model quality at different context lengths."""

import argparse
import csv
from pathlib import Path
from datasets import load_from_disk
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
    """
    Load packed validation data saved using Hugging Face datasets.

    Expected columns:
        input_ids
        labels

    Returns:
        List of dictionaries containing input_ids and labels.
    """

    path = Path(path)

    if not path.is_dir():
        raise FileNotFoundError(
            f"Validation dataset directory not found: {path}"
        )

    dataset = load_from_disk(str(path))

    required_columns = {"input_ids", "labels"}

    missing = required_columns - set(dataset.column_names)

    if missing:
        raise ValueError(
            f"Validation dataset is missing columns: {missing}"
        )

    logger.info(
        "Validation dataset loaded | Rows={} | Columns={}",
        len(dataset),
        dataset.column_names,
    )

    return dataset



def evaluate_perplexity(
    model,
    dataset,
    context_length,
    device,
    max_windows=None,
):
    """
    Evaluate cross entropy and perplexity on packed validation data.

    Consecutive packed rows are concatenated into context windows.
    Existing pre-shifted labels are preserved.
    """

    total_loss = 0.0
    total_tokens = 0
    num_windows = 0

    model.eval()

    input_buffer = []
    label_buffer = []

    def evaluate_window(input_ids, labels):
        """Calculate summed loss and valid target count."""

        input_ids = input_ids.unsqueeze(0).to(device)
        labels = labels.unsqueeze(0).to(device)

        if input_ids.shape != labels.shape:
            raise ValueError(
                "input_ids and labels must have identical shapes."
            )

        logits = model(input_ids)

        valid_mask = labels != -100
        valid_count = valid_mask.sum().item()

        if valid_count == 0:
            return 0.0, 0

        loss_sum = F.cross_entropy(
            logits.reshape(-1, model.vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )

        return loss_sum.item(), valid_count

    with torch.inference_mode():

        for row in dataset:

            input_ids = torch.as_tensor(
                row["input_ids"],
                dtype=torch.long,
            )

            labels = torch.as_tensor(
                row["labels"],
                dtype=torch.long,
            )

            if input_ids.ndim != 1 or labels.ndim != 1:
                raise ValueError(
                    "Each packed dataset row must contain 1D token IDs."
                )

            if input_ids.shape != labels.shape:
                raise ValueError(
                    "input_ids and labels must have identical lengths."
                )

            input_buffer.append(input_ids)
            label_buffer.append(labels)

            buffered_length = sum(
                tensor.numel() for tensor in input_buffer
            )

            while buffered_length >= context_length:

                inputs = torch.cat(input_buffer)
                targets = torch.cat(label_buffer)

                window_inputs = inputs[:context_length]
                window_labels = targets[:context_length]

                loss, count = evaluate_window(
                    window_inputs,
                    window_labels,
                )

                total_loss += loss
                total_tokens += count
                num_windows += 1

                input_buffer = [
                    inputs[context_length:]
                ] if inputs.numel() > context_length else []

                label_buffer = [
                    targets[context_length:]
                ] if targets.numel() > context_length else []

                buffered_length = sum(
                    tensor.numel() for tensor in input_buffer
                )

                if max_windows is not None and num_windows >= max_windows:
                    break

            if max_windows is not None and num_windows >= max_windows:
                break

    if total_tokens == 0:
        raise RuntimeError(
            "No valid validation tokens evaluated."
        )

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
            dataset=tokens,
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
