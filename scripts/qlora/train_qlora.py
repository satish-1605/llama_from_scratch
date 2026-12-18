
"""Train the custom LLaMA model using QLoRA."""

import argparse
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from configs.train_config import TrainConfig

from src.models.llama import Llamma
from src.models.lora import LoRALinear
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


# --------------------------------------------------
# Constants
# --------------------------------------------------

SEQUENCE_LENGTH = 512
BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4

LORA_RANK = 8
LORA_ALPHA = 16.0
LORA_DROPOUT = 0.05

ADAPTER_DTYPE = torch.bfloat16
COMPUTE_DTYPE = torch.bfloat16

TRAIN_TOKEN_PATH = (
    "artifacts/processed/lora/train_tokens.pt"
)

VAL_TOKEN_PATH = (
    "artifacts/processed/lora/val_tokens.pt"
)


# --------------------------------------------------
# 1. Load pretrained model
# --------------------------------------------------

def load_pretrained_model(
    checkpoint_path: str,
    device: torch.device,
) -> Llamma:
    """Load the original pretrained FP32 LLaMA checkpoint."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("model_state_dict missing from checkpoint.")

    checkpoint_config = checkpoint.get("config", {})

    if not isinstance(checkpoint_config, dict):
        raise TypeError("Checkpoint config must be a dictionary.")

    model_config_dict = checkpoint_config.get("model_config")

    if model_config_dict is None:
        raise KeyError(
            "config['model_config'] missing from checkpoint."
        )

    model_config = ModelConfig(**model_config_dict)

    model = Llamma(config=model_config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    # Keep the non-quantized components in FP32.
    model = model.to(
        device=device,
        dtype=torch.float32,
    )

    model.eval()

    logger.success(
        "Pretrained model loaded | Checkpoint={} | Device={}",
        checkpoint_path,
        device,
    )

    return model


# --------------------------------------------------
# 2. Reuse existing dataset loader
# --------------------------------------------------

def load_dataset(token_path: str) -> LoRADataset:
    """Load pre-tokenized WikiText-2 dataset."""

    token_path = Path(token_path)

    if not token_path.is_file():
        raise FileNotFoundError(
            f"Dataset tokens not found: {token_path}"
        )

    tokens = torch.load(
        token_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(tokens, torch.Tensor):
        raise TypeError("Expected a tensor of token IDs.")

    if tokens.ndim != 1:
        raise ValueError(
            "Expected one-dimensional token tensor."
        )

    return LoRADataset(
        token_ids=tokens.tolist(),
        sequence_length=SEQUENCE_LENGTH,
    )


# --------------------------------------------------
# 3. Verify QLoRA parameters
# --------------------------------------------------

def verify_qlora_parameters(
    model: torch.nn.Module,
) -> None:
    """Verify trainable parameters belong only to LoRA."""

    statistics = count_trainable_parameters(model)

    expected_trainable = 61440

    if statistics["trainable_parameters"] != expected_trainable:
        raise RuntimeError(
            "Unexpected QLoRA trainable parameters. "
            f"Expected={expected_trainable}, "
            f"Actual={statistics['trainable_parameters']}"
        )

    trainable_names = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    if not trainable_names:
        raise RuntimeError("No trainable parameters found.")

    unexpected = [
        name
        for name in trainable_names
        if not name.endswith("lora_A")
        and not name.endswith("lora_B")
    ]

    if unexpected:
        raise RuntimeError(
            f"Unexpected trainable parameters: {unexpected}"
        )

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.dtype != ADAPTER_DTYPE:
                raise RuntimeError(
                    f"Incorrect adapter dtype: {name} "
                    f"has {parameter.dtype}"
                )

    logger.success(
        "QLoRA parameter verification passed | "
        "Trainable={} | Frozen={}",
        statistics["trainable_parameters"],
        statistics["frozen_parameters"],
    )


# --------------------------------------------------
# 4. Verify adapter updates
# --------------------------------------------------

def verify_adapter_updates(
    model: torch.nn.Module,
    initial_state: dict[str, torch.Tensor],
) -> list[str]:
    """Check whether trainable adapter parameters changed."""

    changed_parameters = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if not torch.equal(
            initial_state[name],
            parameter.detach(),
        ):
            changed_parameters.append(name)

    if not changed_parameters:
        raise RuntimeError(
            "No QLoRA adapter parameters changed during training."
        )

    logger.success(
        "Adapter updates verified | Changed tensors={}",
        len(changed_parameters),
    )

    return changed_parameters


# --------------------------------------------------
# 5. Main training pipeline
# --------------------------------------------------

def main() -> None:
    """Initialize and execute QLoRA fine-tuning."""

    parser = argparse.ArgumentParser(
        description="Train custom LLaMA using QLoRA."
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/checkpoints/best.pt",
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="artifacts/checkpoints/qlora_smoke",
    )

    parser.add_argument(
        "--train-tokens",
        type=str,
        default=TRAIN_TOKEN_PATH,
    )

    parser.add_argument(
        "--val-tokens",
        type=str,
        default=VAL_TOKEN_PATH,
    )

    args = parser.parse_args()

    if args.max_steps < 2:
        raise ValueError("max_steps must be at least 2.")

    # --------------------------------------------------
    # Environment validation
    # --------------------------------------------------

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires CUDA.")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support BF16.")

    device = torch.device("cuda")

    logger.info(
        "Starting QLoRA training | GPU={} | Steps={}",
        torch.cuda.get_device_name(0),
        args.max_steps,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # --------------------------------------------------
    # Step 1: Load pretrained model
    # --------------------------------------------------

    model = load_pretrained_model(
        checkpoint_path=args.checkpoint,
        device=device,
    )

    # --------------------------------------------------
    # Step 2: NF4 quantization
    # --------------------------------------------------

    model = quantize_llama_model(
        model=model,
        compute_dtype=COMPUTE_DTYPE,
        quantize_mlp=True,
    )

    verify_frozen_base_model(model)

    quantization_stats = get_quantization_statistics(model)

    expected_quantized_layers = (
        model.config.num_layers * 7
    )

    if (
        quantization_stats["quantized_layer_count"]
        != expected_quantized_layers
    ):
        raise RuntimeError(
            "Incorrect quantization layer count. "
            f"Expected={expected_quantized_layers}, "
            f"Actual={quantization_stats['quantized_layer_count']}"
        )

    # --------------------------------------------------
    # Step 3: Inject LoRA adapters
    # --------------------------------------------------

    model = inject_lora(
        model=model,
        target_modules=("q_proj", "v_proj"),
        rank=LORA_RANK,
        alpha=LORA_ALPHA,
        dropout=LORA_DROPOUT,
        adapter_dtype=ADAPTER_DTYPE,
    )

    verify_qlora_parameters(model)

    # --------------------------------------------------
    # Step 4: Load existing datasets
    # --------------------------------------------------

    train_dataset = load_dataset(args.train_tokens)
    val_dataset = load_dataset(args.val_tokens)

    train_config = TrainConfig(
        batch_size=BATCH_SIZE,
        gradient_accumulation_step=GRADIENT_ACCUMULATION_STEPS,

        learning_rate=1e-4,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,

        max_steps=args.max_steps,
        warmup_steps=max(1, args.max_steps // 10),

        max_grad_norm=1.0,

        eval_interval=10,
        eval_steps=50,

        # Keep periodic full-model saves disabled for this run.
        # Confirm Trainer's final-save behaviour before execution.
        save_interval=args.max_steps + 1,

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

    logger.info(
        "Datasets loaded | Train={} | Validation={} | "
        "Train batches={} | Validation batches={}",
        len(train_dataset),
        len(val_dataset),
        len(train_loader),
        len(val_loader),
    )

    # --------------------------------------------------
    # Step 5: Optimizer
    # --------------------------------------------------

    optimizer = create_adamw_optimizer(
        model=model,
        lr=train_config.learning_rate,
        betas=train_config.betas,
        eps=train_config.eps,
        weight_decay=train_config.weight_decay,
    )

    optimized_parameters = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    expected_parameters = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }

    if optimized_parameters != expected_parameters:
        raise RuntimeError(
            "Optimizer parameters do not match "
            "QLoRA trainable parameters."
        )

    # --------------------------------------------------
    # Step 6: Scheduler
    # --------------------------------------------------

    scheduler = create_warmup_cosine_scheduler(
        optimizer=optimizer,
        total_steps=train_config.max_steps,
        warmup_steps=train_config.warmup_steps,
        min_lr_ratio=0.1,
    )

    # --------------------------------------------------
    # Step 7: Initialize Trainer
    # --------------------------------------------------

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        config=train_config,
        scheduler=scheduler,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=str(checkpoint_dir),
    )

    # --------------------------------------------------
    # Step 8: Capture initial adapter state
    # --------------------------------------------------

    initial_adapter_state = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    # --------------------------------------------------
    # Step 9: Train
    # --------------------------------------------------

    logger.info("Starting QLoRA training loop.")

    losses = trainer.train()

    # --------------------------------------------------
    # Step 10: Verify adapter updates
    # --------------------------------------------------

    changed_parameters = verify_adapter_updates(
        model=model,
        initial_state=initial_adapter_state,
    )

    # --------------------------------------------------
    # Step 11: Save adapter-only checkpoint
    # --------------------------------------------------

    adapter_path = (
        checkpoint_dir / "final_adapter.pt"
    )

    save_qlora_adapter(
        model=model,
        checkpoint_path=str(adapter_path),
        global_step=len(losses),
        rank=LORA_RANK,
        alpha=LORA_ALPHA,
        dropout=LORA_DROPOUT,
        base_checkpoint=args.checkpoint,
    )

    # --------------------------------------------------
    # Step 12: Final summary
    # --------------------------------------------------

    logger.success(
        "QLoRA training completed successfully | "
        "Steps={} | Changed tensors={} | Adapter={}",
        len(losses),
        len(changed_parameters),
        adapter_path,
    )

    logger.info(
        "Peak GPU memory allocated: {:.2f} GB",
        torch.cuda.max_memory_allocated() / (1024 ** 3),
    )


if __name__ == "__main__":
    main()
