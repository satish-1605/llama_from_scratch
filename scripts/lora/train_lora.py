"""Train a pretrained LLaMA model using LoRA adapters."""

import argparse
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from configs.train_config import TrainConfig

from src.models.llama import Llamma
from src.models.lora_utils import inject_lora, count_trainable_parameters

from src.data.lora_dataset import LoRADataset
from src.data.dataset import create_dataloader

from src.training.trainer import Trainer
from src.training.optimizer import create_adamw_optimizer
from src.training.scheduler import create_warmup_cosine_scheduler

def load_pretrained_model(
    checkpoint_path: str,
    device: torch.device,
) -> Llamma:
    """Load original pretrained LLaMA checkpoint."""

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
        raise KeyError("config['model_config'] missing.")

    model_config = ModelConfig(**model_config_dict)

    model = Llamma(config=model_config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    logger.success(
        "Pretrained model loaded | Device={}",
        device,
    )

    return model

def load_dataset(token_path: str) -> LoRADataset:
    """Load pre-tokenized WikiText-2 sequences."""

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
        raise ValueError("Expected one-dimensional token tensor.")

    return LoRADataset(
        token_ids=tokens.tolist(),
        sequence_length=512,
    )

def verify_trainable_parameters(model: torch.nn.Module) -> None:
    """Verify that only LoRA parameters are trainable."""

    statistics = count_trainable_parameters(model)

    expected_trainable = 61440

    if statistics["trainable_parameters"] != expected_trainable:
        raise RuntimeError(
            "Unexpected trainable parameter count. "
            f"Expected={expected_trainable}, "
            f"Actual={statistics['trainable_parameters']}"
        )

    if statistics["frozen_parameters"] <= 0:
        raise RuntimeError("Base model parameters are not frozen.")

    logger.success(
        "LoRA parameter verification passed | "
        "Trainable={} | Frozen={}",
        statistics["trainable_parameters"],
        statistics["frozen_parameters"],
    )

def main():
    """Initialize and execute LoRA fine-tuning."""

    parser = argparse.ArgumentParser()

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
        default="artifacts/checkpoints/lora_smoke",
    )

    args = parser.parse_args()

    if args.max_steps < 2:
        raise ValueError("max_steps must be at least 2.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info(
        "Starting LoRA training | Device={} | Steps={}",
        device,
        args.max_steps,
    )

    # 1 load pretrained model 
    model = load_pretrained_model(
        checkpoint_path= args.checkpoint,
        device = device
    )

    # 2. Inject LoRA adapters.
    inject_lora(
        model = model,
        target_modules= ("q_proj", "v_proj"),
        rank = 8,
        alpha = 16.0,
        dropout = 0.05
    )

    verify_trainable_parameters(model)

    # 3. Load train and validation datasets.

    train_dataset = load_dataset("artifacts/processed/lora/train_tokens.pt")
    val_dataset = load_dataset("artifacts/processed/lora/val_tokens.pt")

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

        save_interval=10,
        dtype="float32",

        seed=42,
    )

    train_loader =  create_dataloader(
        dataset= train_dataset,
        batch_size=train_config.batch_size,
        shuffle= True,
        num_workers=0,
        drop_last=True
    )

    val_loader = create_dataloader(
        dataset=val_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    logger.info(
        "Datasets loaded | Train={} | Validation={}",
        len(train_dataset),
        len(val_dataset),
    )

    # 4. Initialize optimizer.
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
            "Optimizer parameters do not match trainable model parameters."
        )

    # 5. Initialize scheduler.
    scheduler = create_warmup_cosine_scheduler(
        optimizer= optimizer,
        total_steps= train_config.max_steps,
        warmup_steps= train_config.warmup_steps,
        min_lr_ratio=0.1,
    )

    # 6. Initialize existing Trainer.
    trainer = Trainer(
        model = model,
        optimizer= optimizer,
        train_loader= train_loader,
        config = train_config,
        scheduler= scheduler,
        val_loader=val_loader,
        device = device,
        checkpoint_dir=args.checkpoint_dir
    )

    # 7. Start training.
    initial_adapter_state = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    losses = trainer.train()

    # 8. Verify that adapters actually changed.
    changed_parameters = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if not torch.equal(
            initial_adapter_state[name],
            parameter.detach(),
        ):
            changed_parameters.append(name)

    if not changed_parameters:
        raise RuntimeError(
            "No LoRA adapter parameters changed during training."
        )

    logger.success(
        "LoRA training smoke test passed | "
        "Steps={} | Changed adapter tensors={}",
        len(losses),
        len(changed_parameters),
    )

    logger.info(
        "LoRA smoke test completed. Checkpoints saved in {}",
        args.checkpoint_dir,
    )


if __name__ == "__main__":
    main()