
"""
Run autoregressive inference using a trained LLaMA-style checkpoint.

Example:
    python -m scripts.generate --prompt "Once upon a time"

Sampling:
    python -m scripts.generate \
        --prompt "Once upon a time" \
        --do-sample \
        --temperature 0.8 \
        --top-k 50 \
        --top-p 0.9
"""

import argparse
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.tokenizer.hf_tokenizer import HFTokenizer

from src.generation.metrics import benchmark_generation


TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def parse_args():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="LLaMA-style autoregressive text generation."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/checkpoints/best.pt",
        help="Path to the trained model checkpoint.",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
        help="Input prompt.",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100,
        help="Maximum number of tokens to generate.",
    )

    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable sampling instead of greedy decoding.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional Top-K filtering.",
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Optional Top-P filtering.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: cuda or cpu. Defaults to CUDA when available.",
    )

    parser.add_argument(
        "--attention-backend",
        type=str,
        choices=["sdpa", "triton_flash"],
        default=None,
        help="Optional attention backend override.",
    )

    return parser.parse_args()


def load_model(
    checkpoint_path: str,
    device: torch.device,
    attention_backend: str = None,
):
    """
    Initialize the model from checkpoint configuration
    and load trained weights.
    """

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    logger.info("Loading checkpoint: {}", checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    checkpoint_config = checkpoint.get("config", {})
    model_config_dict = checkpoint_config.get("model_config")

    if model_config_dict is None:
        raise KeyError(
            "Checkpoint does not contain config['model_config']."
        )

    model_config = ModelConfig(**model_config_dict)

    if attention_backend is not None:
        model_config.attention_backend = attention_backend

    model = Llamma(config=model_config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    logger.success(
        "Model loaded | Step={} | Best Val Loss={:.6f} | Device={}",
        checkpoint.get("global_step", "N/A"),
        checkpoint.get("best_val_loss", float("nan")),
        device,
    )

    logger.info(
        "Attention backend: {}",
        model_config.attention_backend,
    )

    return model, model_config


def main():
    """Run text generation and report inference metrics."""

    args = parse_args()

    if args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens cannot be negative.")

    if args.device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    logger.info("Inference device: {}", device)

    # --------------------------------------------------
    # 1. Load trained model.
    # --------------------------------------------------

    model, model_config = load_model(
        checkpoint_path=args.checkpoint,
        device=device,
        attention_backend=args.attention_backend,
    )

    # --------------------------------------------------
    # 2. Load tokenizer.
    # --------------------------------------------------

    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=model_config.vocab_size,
    )

    # --------------------------------------------------
    # 3. Encode prompt.
    # --------------------------------------------------

    prompt_token_ids = tokenizer.encode(
        args.prompt,
        add_special_tokens=False,
    )

    if not prompt_token_ids:
        raise ValueError("Prompt produced zero tokens.")

    input_ids = torch.tensor(
        [prompt_token_ids],
        dtype=torch.long,
        device=device,
    )

    logger.info(
        "Prompt token count: {}",
        input_ids.shape[-1],
    )

    # --------------------------------------------------
    # 4. Run inference benchmark.
    # --------------------------------------------------

    result = benchmark_generation(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )

    output_ids = result["output_ids"]

    # --------------------------------------------------
    # 5. Decode generated output.
    # --------------------------------------------------

    generated_text = tokenizer.decode(
        output_ids[0].tolist(),
        skip_special_tokens=True,
    )

    generated_only_ids = output_ids[0, input_ids.shape[-1]:]

    generated_only_text = tokenizer.decode(
        generated_only_ids.tolist(),
        skip_special_tokens=True,
    )

    print("\n" + "=" * 70)
    print("PROMPT")
    print("=" * 70)
    print(args.prompt)

    print("\n" + "=" * 70)
    print("GENERATED TEXT")
    print("=" * 70)
    print(generated_only_text)

    print("\n" + "=" * 70)
    print("COMPLETE SEQUENCE")
    print("=" * 70)
    print(generated_text)

    print("\n" + "=" * 70)
    print("INFERENCE METRICS")
    print("=" * 70)

    for key, value in result["metrics"].items():
        if value is not None:
            print(f"{key}: {value}")

    logger.success("Inference completed successfully.")


if __name__ == "__main__":
    main()
