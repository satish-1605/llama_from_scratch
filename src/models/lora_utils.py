"""Utilities for integrating LoRA into the LLaMA model."""

from typing import Any
import torch.nn as nn
from loguru import logger
import torch
import bitsandbytes as bnb
from src.models.lora import LoRALinear

def inject_lora(
    model: nn.Module,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    adapter_dtype: torch.dtype = torch.bfloat16,
    ) -> nn.Module:

    """
    Inject LoRA into selected standard or NF4 projections.

    All existing model parameters are frozen before LoRA
    adapters are introduced.

    Args:
        model: Existing pretrained LLaMA model.
        target_modules: Attention projection names to adapt.
        rank: LoRA rank.
        alpha: LoRA scaling parameter.
        dropout: LoRA dropout probability.

    Returns:
        The same model with LoRA-wrapped projections.

    Raises:
        TypeError: If model is not an nn.Module.
        ValueError: If target modules are invalid or missing.
        RuntimeError: If the model already contains LoRA adapters.
    """

    if not isinstance(model, nn.Module):
        raise TypeError("model must be nn.Module.")

    if not target_modules:
        raise ValueError("target_modules cannot be empty.")

    if len(set(target_modules)) != len(target_modules):
        raise ValueError("Duplicate target modules are not allowed.")

    if not hasattr(model, "layers"):
        raise AttributeError("Model must expose model.layers.")

    existing = [
        name
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    ]

    if existing:
        raise RuntimeError(
            f"LoRA already injected: {existing}"
        )

    # Validate targets before modifying the model.
    replacements = []

    for layer_idx, block in enumerate(model.layers):

        if not hasattr(block, "attention"):
            raise AttributeError(
                f"Layer {layer_idx} missing attention."
            )

        for target_name in target_modules:

            base_layer = getattr(
                block.attention,
                target_name,
                None,
            )

            if not isinstance(
                base_layer,
                (nn.Linear, bnb.nn.Linear4bit),
            ):
                raise TypeError(
                    f"Unsupported layer at "
                    f"layers.{layer_idx}.attention.{target_name}."
                )

            if base_layer.weight.device.type != "cuda":
                raise RuntimeError(
                    "QLoRA injection requires CUDA-resident "
                    "base layers."
                )

            replacements.append(
                (block.attention, target_name, base_layer)
            )

    if not replacements:
        raise RuntimeError("No LoRA target layers found.")

    # Freeze the complete base model.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Inject trainable adapters.
    for parent, name, base_layer in replacements:

        wrapped_layer = LoRALinear(
            base_layer=base_layer,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            adapter_dtype=adapter_dtype,
        )

        setattr(parent, name, wrapped_layer)

    trainable_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError("No trainable adapter parameters found.")

    if any(
        ".lora_A" not in name and ".lora_B" not in name
        for name, _ in trainable_parameters
    ):
        raise RuntimeError(
            "Unexpected trainable parameters outside LoRA."
        )

    for name, parameter in trainable_parameters:
        if parameter.dtype != adapter_dtype:
            raise RuntimeError(
                f"Incorrect adapter dtype: {name} "
                f"has {parameter.dtype}."
            )

    logger.success(
        "LoRA injection completed | "
        "Targets={} | Adapters={} | Rank={} | Dtype={}",
        target_modules,
        len(replacements),
        rank,
        adapter_dtype,
    )

    return model


def count_trainable_parameters(model: nn.Module) -> dict[str, Any]:
    """Calculate total and trainable parameter statistics."""

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    frozen_parameters = total_parameters - trainable_parameters

    trainable_percentage = (
        100.0 * trainable_parameters / total_parameters
        if total_parameters > 0
        else 0.0
    )

    statistics = {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameters": frozen_parameters,
        "trainable_percentage": trainable_percentage,
        "total_parameters_millions": total_parameters / 1e6,
        "trainable_parameters_millions": trainable_parameters / 1e6,
    }

    logger.info(
        "Parameter statistics | Total={} | Trainable={} | "
        "Frozen={} | Trainable %={:.4f}",
        total_parameters,
        trainable_parameters,
        frozen_parameters,
        trainable_percentage,
    )

    return statistics


def get_lora_state_dict(model: nn.Module) -> dict[str, object]:
    """Extract only LoRA adapter parameters from the model."""

    adapter_state = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    if not adapter_state:
        raise RuntimeError("No trainable LoRA parameters found.")

    return adapter_state

def load_lora_state_dict(
    model: nn.Module,
    adapter_state: dict[str, object],
) -> None:
    """Load adapter parameters into an already LoRA-injected model."""

    if not isinstance(adapter_state, dict) or not adapter_state:
        raise ValueError("adapter_state must be a non-empty dictionary.")

    current_state = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    if set(adapter_state) != set(current_state):
        missing = set(current_state) - set(adapter_state)
        unexpected = set(adapter_state) - set(current_state)

        raise ValueError(
            f"Adapter keys mismatch. Missing={missing}, "
            f"Unexpected={unexpected}"
        )

    for name, tensor in adapter_state.items():

        if not hasattr(tensor, "shape"):
            raise TypeError(f"Invalid tensor for adapter parameter: {name}")

        if tensor.shape != current_state[name].shape:
            raise ValueError(
                f"Shape mismatch for {name}: "
                f"expected {current_state[name].shape}, "
                f"got {tensor.shape}."
            )

    with torch.no_grad():
        for name, tensor in adapter_state.items():
            current_state[name].copy_(
                tensor.to(
                    device=current_state[name].device,
                    dtype=current_state[name].dtype,
                )
            )

    logger.success(
        "Loaded LoRA adapter parameters | Count={}",
        len(adapter_state),
    )