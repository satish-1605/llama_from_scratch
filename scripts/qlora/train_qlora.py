
"""Train the custom LLaMA model using NF4 QLoRA."""

import argparse
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from configs.train_config import TrainConfig

from src.models.llama import Llamma
from src.models.lora_utils import (
    inject_lora,
    count_trainable_parameters,
)

from src.models.qlora_utils import (
    quantize_llama_model,
    verify_frozen_base_model,
    get_quantization_statistics,
    save_qlora_adapter,
)

from src.data.lora_dataset import LoRADataset
from src.data.dataset import create_dataloader

from src.training.trainer import Trainer
from src.training.optimizer import create_adamw_optimizer
from src.training.scheduler import create_warmup_cosine_scheduler


SEQUENCE_LENGTH = 512

TRAIN_TOKENS = "artifacts/processed/lora/train_tokens.pt"
VAL_TOKENS = "artifacts/processed/lora/val_tokens.pt"

BASE_CHECKPOINT = "artifacts/checkpoints/best.pt"

RANK = 8
ALPHA = 16.0
DROPOUT = 0.05

COMPUTE_DTYPE = torch.bfloat16


def load_pretrained_model(
    checkpoint_path: str,
    device: torch.device,
) -> Llamma:
    """Load original pretrained FP32 model."""

    path = Path(checkpoint_path)

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {path}")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    model_config_dict = checkpoint["config"]["model_config"]

    model = Llamma(
        config=ModelConfig(**model_config_dict)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device=device, dtype=torch.float32)
    model.eval()

    logger.success("Base model loaded: {}", path)

    return model


def load_dataset(token_path: str) -> LoRADataset:
    """Reuse the existing pre-tokenized WikiText-2 dataset."""

    path = Path(token_path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset missing: {path}")

    tokens = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(tokens, torch.Tensor):
        raise TypeError("Expected a token tensor.")

    if tokens.ndim != 1:
        raise ValueError("Expected a one-dimensional token tensor.")

    return LoRADataset(
        token_ids=tokens.tolist(),
        sequence_length=SEQUENCE_LENGTH,
    )


def verify_qlora_model(model: torch.nn.Module) -> None:
    """Validate quantization and trainable adapter parameters."""

    verify_frozen_base_model(model)

    quant_stats = get_quantization_statistics(model)

    if quant_stats["quantized_layer_count"] != 42:
        raise RuntimeError(
            f"Expected 42 NF4 layers, got "
            f"{quant_stats['quantized_layer_count']}"
        )

    if quant_stats["standard_linear_count"] != 0:
        raise RuntimeError(
            "Unexpected standard Linear modules: "
            f"{quant_stats['standard_linear_names']}"
        )

    parameter_stats = count_trainable_parameters(model)

    if parameter_stats["trainable_parameters"] != 61440:
        raise RuntimeError(
            "Unexpected trainable parameter count: "
            f"{parameter_stats['trainable_parameters']}"
        )

    trainable_names = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    unexpected = [
        name for name in trainable_names
        if not name.endswith("lora_A")
        and not name.endswith("lora_B")
    ]

    if unexpected:
        raise RuntimeError(
            f"Unexpected trainable parameters: {unexpected}"
        )

    logger.success(
        "QLoRA architecture verified | "
        "NF4 layers={} | Trainable parameters={}",
        quant_stats["quantized_layer_count"],
        parameter_stats["trainable_parameters"],
    )


def main() -> None:
    """Execute a QLoRA training experiment."""

    parser = argparse.ArgumentParser()

    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--checkpoint", default=BASE_CHECKPOINT)
    parser.add_argument(
        "--checkpoint-dir",
        default="artifacts/checkpoints/qlora_smoke",
    )

    parser.add_argument("--train-tokens", default=TRAIN_TOKENS)
    parser.add_argument("--val-tokens", default=VAL_TOKENS)

    args = parser.parse_args()

    if args.max_steps < 2:
        raise ValueError("max_steps must be at least 2.")

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires CUDA.")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported.")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda")

    torch.cuda.reset_peak_memory_stats()

    logger.info(
        "QLoRA experiment | GPU={} | Steps={}",
        torch.cuda.get_device_name(0),
        args.max_steps,
    )

    # 1. Load pretrained base model.

    model = load_pretrained_model(
        args.checkpoint,
        device,
    )

    # 2. Quantize selected base linear layers.

    model = quantize_llama_model(
        model=model,
        compute_dtype=COMPUTE_DTYPE,
        quantize_mlp=True,
    )

    # 3. Inject existing LoRA implementation.

    model = inject_lora(
    model=model,
    target_modules=("q_proj", "v_proj"),
    rank=RANK,
    alpha=ALPHA,
    dropout=DROPOUT,
    adapter_dtype=COMPUTE_DTYPE,
    )

    verify_frozen_base_model(model, require_adapters=True,)

    verify_qlora_model(model)

    # 4. Load existing datasets.

    train_dataset = load_dataset(args.train_tokens)
    val_dataset = load_dataset(args.val_tokens)

    train_config = TrainConfig(
        batch_size=2,
        gradient_accumulation_step=4,

        learning_rate=1e-4,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,

        max_steps=args.max_steps,
        warmup_steps=max(1, args.max_steps // 10),

        max_grad_norm=1.0,

        eval_interval=10,
        eval_steps=50,

        save_interval=0,
        dtype="float32",

        seed=42,
    )

    train_loader = create_dataloader(
        dataset=train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    val_loader = create_dataloader(
        dataset=val_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    if len(train_loader) == 0:
        raise RuntimeError("Training dataloader is empty.")

    logger.info(
        "Dataset ready | Train sequences={} | "
        "Validation sequences={}",
        len(train_dataset),
        len(val_dataset),
    )

    # 5. Optimizer.

    optimizer = create_adamw_optimizer(
        model=model,
        lr=train_config.learning_rate,
        betas=train_config.betas,
        eps=train_config.eps,
        weight_decay=train_config.weight_decay,
    )

    optimized_ids = {
        id(p)
        for group in optimizer.param_groups
        for p in group["params"]
    }

    trainable_ids = {
        id(p)
        for p in model.parameters()
        if p.requires_grad
    }

    if optimized_ids != trainable_ids:
        raise RuntimeError(
            "Optimizer parameters do not match trainable parameters."
        )

    # 6. Scheduler.

    scheduler = create_warmup_cosine_scheduler(
        optimizer=optimizer,
        total_steps=train_config.max_steps,
        warmup_steps=train_config.warmup_steps,
        min_lr_ratio=0.1,
    )

    # 7. Trainer.

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        config=train_config,
        scheduler=scheduler,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=str(checkpoint_dir),
        save_checkpoints=False,
    )

    initial_adapter_state = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    # 8. Train.

    losses = trainer.train()

    if trainer.global_step != args.max_steps:
        raise RuntimeError(
            f"Expected {args.max_steps} optimizer steps, "
            f"got {trainer.global_step}"
        )

    # 9. Verify adapter updates.

    changed = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and not torch.equal(
            initial_adapter_state[name],
            parameter.detach(),
        )
    ]

    if not changed:
        raise RuntimeError("No adapter parameters were updated.")

    # 10. Save adapter-only checkpoint.

    adapter_path = checkpoint_dir / "final_adapter.pt"

    save_qlora_adapter(
        model=model,
        checkpoint_path=str(adapter_path),
        global_step=trainer.global_step,
        rank=RANK,
        alpha=ALPHA,
        dropout=DROPOUT,
        base_checkpoint=args.checkpoint,
    )

    # 11. Summary.

    logger.success(
        "QLoRA completed | Steps={} | "
        "Final loss={:.6f} | Changed tensors={}",
        trainer.global_step,
        losses[-1],
        len(changed),
    )

    logger.info(
        "Peak GPU memory allocated: {:.3f} GB",
        torch.cuda.max_memory_allocated() / (1024 ** 3),
    )

    logger.success("Adapter saved: {}", adapter_path)


if __name__ == "__main__":
    main()
