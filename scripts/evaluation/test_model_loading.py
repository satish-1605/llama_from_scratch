
"""Smoke test for Base and LoRA model loading."""

import torch

from src.evaluation.model_loader import (
    BASE_CHECKPOINT,
    LORA_CHECKPOINT,
    load_base_model,
    load_lora_model,
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

base_model, base_config = load_base_model(
    checkpoint_path=BASE_CHECKPOINT,
    device=device,
)

print("\nBase model loaded successfully.")
print("Context:", base_config.max_seq_len)

if device.type == "cuda":

    lora_model, lora_config = load_lora_model(
        base_checkpoint_path=BASE_CHECKPOINT,
        lora_checkpoint_path=LORA_CHECKPOINT,
        device=device,
    )

    trainable = sum(
        parameter.numel()
        for parameter in lora_model.parameters()
        if parameter.requires_grad
    )

    print("\nLoRA model loaded successfully.")
    print("Context:", lora_config.max_seq_len)
    print("Trainable parameters:", trainable)

    assert trainable > 0

    del lora_model
    torch.cuda.empty_cache()

else:
    print("\nLoRA loading skipped: CUDA required.")

del base_model

print("\nModel loading smoke test completed.")
