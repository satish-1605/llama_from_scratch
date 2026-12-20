
"""Utilities for NF4 quantization of the custom LLaMA model."""

from typing import Any

import torch
import torch.nn as nn
import bitsandbytes as bnb

from loguru import logger


ATTENTION_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)

MLP_TARGETS = (
    "w1",
    "w2",
    "w3",
)


def _quantize_linear_layer(
    layer: nn.Linear,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> bnb.nn.Linear4bit:
    """Convert an existing pretrained Linear layer to NF4."""

    if not isinstance(layer, nn.Linear):
        raise TypeError("Expected nn.Linear.")

    if layer.weight.device.type != "cuda":
        raise ValueError("Source Linear layer must be on CUDA.")

    quantized_layer = bnb.nn.Linear4bit(
        input_features=layer.in_features,
        output_features=layer.out_features,
        bias=layer.bias is not None,
        compute_dtype=compute_dtype,
        compress_statistics=True,
        quant_type="nf4",
    )

    original_weight = (
        layer.weight.detach()
        .to(device=device, dtype=torch.float32)
        .contiguous()
    )

    quantized_layer.weight = bnb.nn.Params4bit(
        original_weight,
        requires_grad=False,
        compress_statistics=True,
        quant_type="nf4",
    )

    if layer.bias is not None:
        quantized_layer.bias = nn.Parameter(
            layer.bias.detach().to(
                device=device,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )

    # Moving Params4bit to CUDA triggers quantization.
    quantized_layer = quantized_layer.to(device)

    if quantized_layer.weight.quant_state is None:
        raise RuntimeError("NF4 quantization metadata missing.")

    if quantized_layer.weight.requires_grad:
        raise RuntimeError("Quantized base weight must be frozen.")

    return quantized_layer


def quantize_llama_model(
    model: nn.Module,
    compute_dtype: torch.dtype = torch.bfloat16,
    quantize_mlp: bool = True,
) -> nn.Module:
    """Quantize selected LLaMA attention and MLP projections.

    Must be called after loading the original FP32 checkpoint
    and moving the model to CUDA, but before LoRA injection.
    """

    if not isinstance(model, nn.Module):
        raise TypeError("model must be an nn.Module.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for QLoRA.")

    if compute_dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError(
            "compute_dtype must be float16 or bfloat16."
        )

    if not hasattr(model, "layers"):
        raise AttributeError("Model must expose model.layers.")

    device = next(model.parameters()).device

    if device.type != "cuda":
        raise ValueError(
            "Move the pretrained model to CUDA before quantization."
        )

    replacements: list[tuple[nn.Module, str, nn.Linear]] = []

    for layer_idx, block in enumerate(model.layers):

        if not hasattr(block, "attention"):
            raise AttributeError(
                f"Layer {layer_idx} missing attention module."
            )

        if not hasattr(block, "feed_forward"):
            raise AttributeError(
                f"Layer {layer_idx} missing feed_forward module."
            )

        attention = block.attention
        feed_forward = block.feed_forward

        for name in ATTENTION_TARGETS:
            linear = getattr(attention, name, None)

            if not isinstance(linear, nn.Linear):
                raise TypeError(
                    f"Expected nn.Linear at "
                    f"layers.{layer_idx}.attention.{name}."
                )

            replacements.append((attention, name, linear))

        if quantize_mlp:
            for name in MLP_TARGETS:
                linear = getattr(feed_forward, name, None)

                if not isinstance(linear, nn.Linear):
                    raise TypeError(
                        f"Expected nn.Linear at "
                        f"layers.{layer_idx}.feed_forward.{name}."
                    )

                replacements.append((feed_forward, name, linear))

    if not replacements:
        raise RuntimeError("No eligible linear layers found.")

    # Convert only after validating every target.
    converted = []

    for parent, name, original_layer in replacements:

        quantized_layer = _quantize_linear_layer(
            layer=original_layer,
            device=device,
            compute_dtype=compute_dtype,
        )

        converted.append(
            (parent, name, quantized_layer)
        )

    # Replace modules only after all conversions succeed.
    for parent, name, quantized_layer in converted:
        setattr(parent, name, quantized_layer)

    # Freeze the complete pretrained model.
    for parameter in model.parameters():
        parameter.requires_grad = False

    logger.success(
        "NF4 quantization completed | "
        "Layers={} | Compute dtype={} | Device={}",
        len(converted),
        compute_dtype,
        device,
    )

    return model



def get_quantization_statistics(
    model: nn.Module,
) -> dict:
    """Return accurate NF4 and standard Linear statistics."""

    import bitsandbytes as bnb

    if not isinstance(model, nn.Module):
        raise TypeError("model must be an nn.Module.")

    quantized_layers = []
    standard_linear_layers = []

    quantized_weight_elements = 0

    for name, module in model.named_modules():

        if isinstance(module, bnb.nn.Linear4bit):
            quantized_layers.append(name)

            quantized_weight_elements += (
                module.in_features * module.out_features
            )

        elif isinstance(module, nn.Linear):
            standard_linear_layers.append(name)

    statistics = {
        "quantized_layer_count": len(quantized_layers),
        "standard_linear_count": len(standard_linear_layers),
        "quantized_weight_elements": quantized_weight_elements,
        "quantized_layer_names": quantized_layers,
        "standard_linear_names": standard_linear_layers,
    }

    logger.info(
        "Quantization statistics | NF4={} | Standard Linear={} | "
        "Quantized elements={}",
        statistics["quantized_layer_count"],
        statistics["standard_linear_count"],
        statistics["quantized_weight_elements"],
    )

    return statistics




def verify_frozen_base_model(
    model: nn.Module,
    require_adapters: bool = False,
) -> None:
    """Verify frozen base weights and optionally LoRA adapters."""

    trainable_adapters = []
    unexpected_trainable = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if name.endswith("lora_A") or name.endswith("lora_B"):
            trainable_adapters.append(name)
        else:
            unexpected_trainable.append(name)

    if unexpected_trainable:
        raise RuntimeError(
            "Unexpected trainable base-model parameters: "
            f"{unexpected_trainable}"
        )

    if require_adapters and not trainable_adapters:
        raise RuntimeError(
            "No trainable LoRA adapter parameters found."
        )

    if require_adapters and len(trainable_adapters) != 24:
        raise RuntimeError(
            f"Expected 24 trainable adapter tensors, "
            f"found {len(trainable_adapters)}."
        )

    logger.success(
        "Base model verification passed | "
        "Trainable adapters={} | Require adapters={}",
        len(trainable_adapters),
        require_adapters,
    )


def save_qlora_adapter(
    model: nn.Module,
    checkpoint_path: str,
    global_step: int,
    rank: int,
    alpha: float,
    dropout: float,
    base_checkpoint: str,
) -> None:
    """Save only trainable QLoRA adapter parameters."""

    from pathlib import Path
    from src.models.lora_utils import get_lora_state_dict

    if global_step < 0:
        raise ValueError("global_step cannot be negative.")

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    adapter_state = get_lora_state_dict(model)

    checkpoint = {
        "format": "qlora_adapter",
        "version": 1,
        "global_step": global_step,
        "base_checkpoint": base_checkpoint,
        "quantization": {
            "type": "nf4",
            "compute_dtype": "bfloat16",
            "double_quantization": True,
        },
        "lora_config": {
            "target_modules": ("q_proj", "v_proj"),
            "rank": rank,
            "alpha": alpha,
            "dropout": dropout,
            "scaling": alpha / rank,
        },
        "adapter_state_dict": adapter_state,
    }

    torch.save(checkpoint, checkpoint_path)

    logger.success(
        "QLoRA adapter checkpoint saved | Path={} | Step={} | "
        "Adapter tensors={}",
        checkpoint_path,
        global_step,
        len(adapter_state),
    )


def load_qlora_adapter(
    model: nn.Module,
    checkpoint_path: str,
) -> dict:
    """Restore adapters into an already quantized and injected model."""

    from pathlib import Path
    from src.models.lora_utils import load_lora_state_dict

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"QLoRA checkpoint missing: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("format") != "qlora_adapter":
        raise ValueError("Invalid QLoRA checkpoint format.")

    if checkpoint.get("version") != 1:
        raise ValueError("Unsupported QLoRA checkpoint version.")

    config = checkpoint.get("lora_config")

    if not isinstance(config, dict):
        raise ValueError("LoRA configuration missing.")

    if config.get("target_modules") != ("q_proj", "v_proj"):
        raise ValueError("Unexpected LoRA target modules.")

    if config.get("scaling") != (
        config["alpha"] / config["rank"]
    ):
        raise ValueError("Invalid LoRA scaling metadata.")

    load_lora_state_dict(
        model=model,
        adapter_state=checkpoint["adapter_state_dict"],
    )

    logger.success(
        "QLoRA adapter restored | Step={}",
        checkpoint["global_step"],
    )

    return checkpoint
