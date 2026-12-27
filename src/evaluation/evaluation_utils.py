from pathlib import Path

import torch

from src.models.lora_utils import (
    inject_lora,
    load_lora_state_dict,
)


def load_lora_model(
    model,
    adapter_path: str,
    device: torch.device,
):
    """Inject LoRA adapters and load trained adapter weights."""

    adapter_path = Path(adapter_path)

    if not adapter_path.is_file():
        raise FileNotFoundError(
            f"LoRA adapter not found: {adapter_path}"
        )

    model.to(device)

    inject_lora(
        model=model,
        target_modules=("q_proj", "v_proj"),
        rank=8,
        alpha=16.0,
        dropout=0.05,
        adapter_dtype=torch.bfloat16,
    )

    adapter_state = torch.load(
        adapter_path,
        map_location="cpu",
        weights_only=True,
    )

    load_lora_state_dict(
        model=model,
        adapter_state=adapter_state,
    )

    model.eval()

    return model