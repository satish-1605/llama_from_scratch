
"""Compare pretrained FP32 LLaMA against NF4 QLoRA."""

import argparse
import json
import gc
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.lora_utils import inject_lora
from src.models.qlora_utils import (
    quantize_llama_model,
    load_qlora_adapter,
    verify_frozen_base_model,
    get_quantization_statistics,
)
from src.models.loss import CausalLMLoss
from src.data.lora_dataset import LoRADataset
from src.data.dataset import create_dataloader
from src.training.validation import evaluate_model


BASE_CHECKPOINT = "artifacts/checkpoints/best.pt"

ADAPTER_CHECKPOINT = (
    "artifacts/checkpoints/qlora_smoke/final_adapter.pt"
)

VAL_TOKENS = "artifacts/processed/lora/val_tokens.pt"

OUTPUT_PATH = "artifacts/results/qlora/comparison.json"

SEQUENCE_LENGTH = 512
BATCH_SIZE = 2

RANK = 8
ALPHA = 16.0
DROPOUT = 0.05

COMPUTE_DTYPE = torch.bfloat16


def load_base_checkpoint(path: str):
    """Load original pretrained model checkpoint."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {path}")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("model_state_dict missing.")

    if "config" not in checkpoint:
        raise KeyError("Model configuration missing.")

    return checkpoint


def build_base_model(device: torch.device):
    """Load original FP32 pretrained model."""

    checkpoint = load_base_checkpoint(BASE_CHECKPOINT)

    model_config = ModelConfig(
        **checkpoint["config"]["model_config"]
    )

    model = Llamma(config=model_config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device=device, dtype=torch.float32)
    model.eval()

    logger.success("Original FP32 base model loaded.")

    return model


def build_qlora_model(device: torch.device):
    """Load NF4 quantized model and trained adapters."""

    checkpoint = load_base_checkpoint(BASE_CHECKPOINT)

    model_config = ModelConfig(
        **checkpoint["config"]["model_config"]
    )

    model = Llamma(config=model_config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device=device, dtype=torch.float32)

    quantize_llama_model(
        model=model,
        compute_dtype=COMPUTE_DTYPE,
        quantize_mlp=True,
    )

    inject_lora(
        model=model,
        target_modules=("q_proj", "v_proj"),
        rank=RANK,
        alpha=ALPHA,
        dropout=DROPOUT,
        adapter_dtype=COMPUTE_DTYPE,
    )

    load_qlora_adapter(
        model=model,
        checkpoint_path=ADAPTER_CHECKPOINT,
    )

    verify_frozen_base_model(
        model,
        require_adapters=True,
    )

    statistics = get_quantization_statistics(model)

    if statistics["quantized_layer_count"] != 42:
        raise RuntimeError("Unexpected NF4 layer count.")

    model.eval()

    logger.success("NF4 QLoRA model restored.")

    return model


def load_validation_loader():
    """Load identical WikiText-2 validation data."""

    path = Path(VAL_TOKENS)

    if not path.is_file():
        raise FileNotFoundError(
            f"Validation tokens missing: {path}"
        )

    tokens = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(tokens, torch.Tensor):
        raise TypeError("Expected validation token Tensor.")

    if tokens.ndim != 1:
        raise ValueError("Expected one-dimensional tokens.")

    dataset = LoRADataset(
        token_ids=tokens.tolist(),
        sequence_length=SEQUENCE_LENGTH,
    )

    loader = create_dataloader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    if len(loader) == 0:
        raise RuntimeError("Validation loader is empty.")

    logger.info(
        "Validation ready | Sequences={} | Batches={}",
        len(dataset),
        len(loader),
    )

    return loader


def measure_evaluation(
    model,
    loader,
    criterion,
    device,
    autocast_dtype=None,
):
    """Evaluate model and measure peak GPU memory."""

    torch.cuda.synchronize()

    allocated_before = torch.cuda.memory_allocated()

    torch.cuda.reset_peak_memory_stats()

    metrics = evaluate_model(
        model=model,
        val_loader=loader,
        criterion=criterion,
        device=device,
        max_batches=None,
        autocast_dtype=autocast_dtype,
    )

    torch.cuda.synchronize()

    peak_memory = torch.cuda.max_memory_allocated()

    metrics["allocated_before_eval_gb"] = (
        allocated_before / (1024 ** 3)
    )

    metrics["peak_gpu_memory_gb"] = (
        peak_memory / (1024 ** 3)
    )

    return metrics


def main():
    """Run complete base versus QLoRA comparison."""
    global BASE_CHECKPOINT, ADAPTER_CHECKPOINT, VAL_TOKENS
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-checkpoint",
        default=BASE_CHECKPOINT,
    )

    parser.add_argument(
        "--adapter-checkpoint",
        default=ADAPTER_CHECKPOINT,
    )

    parser.add_argument(
        "--val-tokens",
        default=VAL_TOKENS,
    )

    parser.add_argument(
        "--output",
        default=OUTPUT_PATH,
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required.")

    

    BASE_CHECKPOINT = args.base_checkpoint
    ADAPTER_CHECKPOINT = args.adapter_checkpoint
    VAL_TOKENS = args.val_tokens

    device = torch.device("cuda")

    logger.info(
        "Evaluation started | GPU={}",
        torch.cuda.get_device_name(0),
    )

    validation_loader = load_validation_loader()
    criterion = CausalLMLoss()

    # -----------------------------------------
    # 1. Original FP32 base model
    # -----------------------------------------

    logger.info("Evaluating original FP32 model.")

    base_model = build_base_model(device)

    base_metrics = measure_evaluation(
        model=base_model,
        loader=validation_loader,
        criterion=criterion,
        device=device,
        autocast_dtype=None,
    )

    logger.success(
        "Base evaluation complete | Loss={:.6f} | PPL={:.4f} | Memory={:.3f} GB",
        base_metrics["val_loss"],
        base_metrics["perplexity"],
        base_metrics["peak_gpu_memory_gb"],
    )

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------
    # 2. NF4 QLoRA model
    # -----------------------------------------

    logger.info("Evaluating NF4 QLoRA model.")

    qlora_model = build_qlora_model(device)

    qlora_metrics = measure_evaluation(
        model=qlora_model,
        loader=validation_loader,
        criterion=criterion,
        device=device,
        autocast_dtype=COMPUTE_DTYPE,
    )

    logger.success(
        "QLoRA evaluation complete | Loss={:.6f} | PPL={:.4f} | Memory={:.3f} GB",
        qlora_metrics["val_loss"],
        qlora_metrics["perplexity"],
        qlora_metrics["peak_gpu_memory_gb"],
    )

    # -----------------------------------------
    # 3. Verify identical evaluation coverage
    # -----------------------------------------

    if (
        base_metrics["valid_tokens"]
        != qlora_metrics["valid_tokens"]
    ):
        raise RuntimeError("Evaluated token counts differ.")

    if base_metrics["batches"] != qlora_metrics["batches"]:
        raise RuntimeError("Evaluated batch counts differ.")

    # -----------------------------------------
    # 4. Calculate comparison
    # -----------------------------------------

    loss_difference = (
        qlora_metrics["val_loss"]
        - base_metrics["val_loss"]
    )

    base_memory = base_metrics["peak_gpu_memory_gb"]

    qlora_memory = qlora_metrics["peak_gpu_memory_gb"]

    memory_reduction = (
        (base_memory - qlora_memory) / base_memory * 100
        if base_memory > 0
        else 0.0
    )

    results = {
        "experiment": "base_vs_qlora_wikitext2",
        "gpu": torch.cuda.get_device_name(0),
        "dataset": "WikiText-2",
        "sequence_length": SEQUENCE_LENGTH,
        "batch_size": BATCH_SIZE,
        "validation_batches": base_metrics["batches"],
        "validation_tokens": base_metrics["valid_tokens"],
        "base_model": {
            "weight_dtype": "float32",
            **base_metrics,
        },
        "qlora_model": {
            "quantization": "NF4",
            "compute_dtype": "bfloat16",
            "rank": RANK,
            "alpha": ALPHA,
            **qlora_metrics,
        },
        "comparison": {
            "validation_loss_difference": loss_difference,
            "perplexity_difference": (
                qlora_metrics["perplexity"]
                - base_metrics["perplexity"]
            ),
            "memory_reduction_percent": memory_reduction,
        },
    }

    # -----------------------------------------
    # 5. Save results
    # -----------------------------------------

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    logger.success(
        "Comparison saved: {}",
        output_path,
    )

    logger.success(
        "FINAL COMPARISON | Loss difference={:.6f} | "
        "Memory reduction={:.2f}%",
        loss_difference,
        memory_reduction,
    )

    del qlora_model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    
    main()
