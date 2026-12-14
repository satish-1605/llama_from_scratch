
"""CLI for LLaMA autoregressive generation with RoPE scaling."""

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
    """Parse generation command-line arguments."""

    parser = argparse.ArgumentParser(
        description="LLaMA autoregressive text generation."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/checkpoints/best.pt",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--do-sample",
        action="store_true",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--attention-backend",
        choices=["sdpa", "triton_flash"],
        default=None,
    )

    return parser.parse_args()


def load_model(
    checkpoint_path: str,
    device: torch.device,
    attention_backend: str | None = None,
):
    """
    Load model configuration and trained weights.

    YaRN settings are restored from the checkpoint configuration.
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

    if not isinstance(checkpoint_config, dict):
        raise TypeError("Checkpoint config must be a dictionary.")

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
        "Model loaded | Step={} | Best Val Loss={} | Device={}",
        checkpoint.get("global_step", "N/A"),
        checkpoint.get("best_val_loss", "N/A"),
        device,
    )

    logger.info(
        "Context={} | RoPE={} | Scaling factor={} | Backend={}",
        model_config.max_seq_len,
        getattr(model_config, "rope_scaling_type", "none"),
        getattr(model_config, "rope_scaling_factor", 1.0),
        model_config.attention_backend,
    )

    return model, model_config


def validate_generation_length(
    prompt_length: int,
    max_new_tokens: int,
    max_context_length: int,
) -> None:
    """Validate requested generation against model context."""

    if prompt_length <= 0:
        raise ValueError("Prompt must contain at least one token.")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")

    if prompt_length > max_context_length:
        raise ValueError(
            f"Prompt length {prompt_length} exceeds model context "
            f"{max_context_length}."
        )

    if prompt_length + max_new_tokens > max_context_length:
        raise ValueError(
            f"Requested total length "
            f"{prompt_length + max_new_tokens} exceeds context "
            f"{max_context_length}. Reduce max_new_tokens or use "
            f"a model configured for a longer context."
        )


def main():
    """Run generation and report inference metrics."""

    args = parse_args()

    if args.temperature <= 0:
        raise ValueError("Temperature must be positive.")

    if args.top_k is not None and args.top_k <= 0:
        raise ValueError("top_k must be positive.")

    if args.top_p is not None and not 0.0 < args.top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1].")

    if args.device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    logger.info("Inference device: {}", device)

    # --------------------------------------------------
    # 1. Load model
    # --------------------------------------------------

    model, model_config = load_model(
        checkpoint_path=args.checkpoint,
        device=device,
        attention_backend=args.attention_backend,
    )

    # --------------------------------------------------
    # 2. Load tokenizer
    # --------------------------------------------------

    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=model_config.vocab_size,
    )

    # --------------------------------------------------
    # 3. Encode prompt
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

    prompt_length = input_ids.shape[-1]

    validate_generation_length(
        prompt_length=prompt_length,
        max_new_tokens=args.max_new_tokens,
        max_context_length=model_config.max_seq_len,
    )

    logger.info(
        "Prompt tokens={} | Requested new tokens={} | "
        "Maximum context={}",
        prompt_length,
        args.max_new_tokens,
        model_config.max_seq_len,
    )

    # --------------------------------------------------
    # 4. Generation benchmark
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
    # 5. Decode output
    # --------------------------------------------------

    generated_text = tokenizer.decode(
        output_ids[0].tolist(),
        skip_special_tokens=True,
    )

    generated_only_ids = output_ids[0, prompt_length:]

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

    logger.success("Generation completed successfully.")


if __name__ == "__main__":
    main()
