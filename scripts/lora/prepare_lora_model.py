"""Load the pretrained LLaMA model and inject LoRA."""

import argparse
from pathlib import Path
import torch

from loguru import logger
from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.lora_utils import inject_lora, count_trainable_parameters

def load_pretrained_model(
        checkpoint_path : str,
        device = torch.device)-> Llamma:
    """Load the original pretrained LLaMA checkpoint."""

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location= "cpu",
        weights_only= False
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("Model_state_dict missing from checkpoint")

    checkpoint_config = checkpoint.get("config", {})
    if not isinstance(checkpoint_config, dict):
        raise TypeError("Checkpoint config must be a dictionary.")

    model_config_dict = checkpoint_config.get("model_config")

    if model_config_dict is None:
        raise KeyError("config['model_config'] missing from checkpoint.")

    model_config = ModelConfig(**model_config_dict)
    model = Llamma(config = model_config)
    model.load_state_dict(
        checkpoint['model_state_dict'],
        strict= True
    )

    model.to(device)
    model.eval()

    logger.success("Pretrained model loaded | Checkpoint={}", checkpoint_path)
    return model

def main():
    """Load Base model and prepare its LORA adapters"""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/checkpoints/best.pt",
    )

    parser.add_argument(
        "--rank",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=16.0,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.05,
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = load_pretrained_model(
        checkpoint_path= args.checkpoint,
        device = device
    )

    #reference output before LORA injection
    input_ids = torch.randint(
        low=0,
        high=model.vocab_size,
        size=(2, 16),
        device=device,
    )

    with torch.no_grad():
        reference_logits = model(input_ids)

    # Inject LoRA after loading the pretrained checkpoint.
    inject_lora(model = model,
                target_modules= ("q_proj", "v_proj"),
                rank = args.rank,
                alpha = args.alpha,
                dropout= args.dropout)

    model.eval()
    # Verify initial output parity.
    with torch.no_grad():
        lora_logits = model(input_ids)

    torch.testing.assert_close(
        reference_logits,
        lora_logits,
        rtol= 1e-4,
        atol = 1e-5
    )

    statistics = count_trainable_parameters(model)

    logger.success(
        "Initial LoRA parity verified | "
        "Maximum Logit Difference={:.8f}",
        (reference_logits - lora_logits).abs().max().item(),
    )

    logger.info("Parameter statistics: {}", statistics)

if __name__ == "__main__":
    main()
