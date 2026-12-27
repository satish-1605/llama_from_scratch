
"""Inspect base and LoRA checkpoint structures."""

from pathlib import Path
import torch

checkpoint_paths = {
    "base": Path("artifacts/checkpoints/base_model/best.pt"),
    "lora": Path("artifacts/checkpoints/lora/best.pt"),
}

for name, path in checkpoint_paths.items():

    print(f"\n{'=' * 60}")
    print(f"{name.upper()} CHECKPOINT")
    print(f"{'=' * 60}")

    if not path.is_file():
        print(f"NOT FOUND: {path}")
        continue

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    print("Path:", path)
    print("Keys:", list(checkpoint.keys()))
    print("Global step:", checkpoint.get("global_step"))
    print("Best validation loss:", checkpoint.get("best_val_loss"))

    state_dict = checkpoint.get("model_state_dict", {})

    print("Total state tensors:", len(state_dict))

    lora_keys = [
        key for key in state_dict
        if "lora_A" in key or "lora_B" in key
    ]

    print("LoRA tensors:", len(lora_keys))

    if lora_keys:
        print("Example LoRA keys:")
        for key in lora_keys[:4]:
            print(" ", key)

    config = checkpoint.get("config", {})
    print("Config keys:", list(config.keys()))
