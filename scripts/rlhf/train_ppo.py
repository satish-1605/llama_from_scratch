
"""PPO-based RLHF training entry point.

Supports:
    - CPU smoke testing
    - Single-GPU PPO training
    - Periodic PPO checkpointing
    - Persistent file and JSONL metric logging
"""

import argparse
import json
import random
import sys

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch

from loguru import logger

from configs.model_config import ModelConfig

from src.models.llama import Llamma
from src.models.reward_model import RewardModel

from src.rlhf_ppo.value_model import ValueModel
from src.rlhf_ppo.ppo_trainer import PPOTrainer

from src.rlhf_ppo.ppo_checkpoint import (
    save_ppo_checkpoint,
    load_ppo_checkpoint,
)

from src.tokenizer.hf_tokenizer import HFTokenizer


# --------------------------------------------------
# Paths
# --------------------------------------------------

SFT_CHECKPOINT = Path(
    "artifacts/checkpoints/sft/best.pt"
)

REWARD_CHECKPOINT = Path(
    "artifacts/checkpoints/reward_model/best.pt"
)

PREFERENCE_TRAIN = Path(
    "artifacts/preference/processed/train.jsonl"
)

OUTPUT_DIR = Path(
    "artifacts/checkpoints/ppo"
)

LOG_DIR = Path(
    "artifacts/logs/ppo"
)

TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


# --------------------------------------------------
# Training configuration
# --------------------------------------------------

SEED = 42

LEARNING_RATE = 1e-6
WEIGHT_DECAY = 0.01

BETA = 0.1
GAMMA = 1.0
GAE_LAMBDA = 0.95

CLIP_EPSILON = 0.2
VALUE_COEFFICIENT = 0.5
ENTROPY_COEFFICIENT = 0.01

MAX_GRAD_NORM = 1.0

PPO_EPOCHS = 2
MINIBATCH_SIZE = 1

MAX_NEW_TOKENS = 32
TEMPERATURE = 1.0
TOP_K = 50

MAX_PROMPT_LENGTH = 256

CHECKPOINT_INTERVAL = 100


# --------------------------------------------------
# Logging
# --------------------------------------------------

def setup_logging() -> tuple[Path, Path]:
    """Configure console, persistent file and JSONL metric logging."""

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    log_path = LOG_DIR / f"ppo_{timestamp}.log"
    metrics_path = LOG_DIR / f"ppo_metrics_{timestamp}.jsonl"

    logger.remove()

    logger.add(
        sys.stderr,
        level="INFO",
        colorize=True,
    )

    logger.add(
        log_path,
        level="DEBUG",
        rotation="100 MB",
        retention="30 days",
        enqueue=True,
        encoding="utf-8",
    )

    logger.success(
        "PPO logging initialized | Log={} | Metrics={}",
        log_path,
        metrics_path,
    )

    return log_path, metrics_path


def log_metrics(
    metrics_path: Path,
    metrics: dict,
) -> None:
    """Append one training metrics record to JSONL."""

    record = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        **metrics,
    }

    with metrics_path.open(
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            json.dumps(record, allow_nan=False) + "\n"
        )


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy and PyTorch."""

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    logger.info("Random seed initialized | Seed={}", seed)


# --------------------------------------------------
# Device
# --------------------------------------------------

def initialize_device(
    requested_device: str,
) -> torch.device:
    """Initialize and validate the requested device."""

    if requested_device == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable."
            )

        device = torch.device("cuda:0")

        logger.info(
            "GPU selected | Name={} | VRAM={:.2f} GB",
            torch.cuda.get_device_name(device),
            torch.cuda.get_device_properties(device).total_memory
            / (1024 ** 3),
        )

    else:
        device = torch.device("cpu")

        logger.info("CPU selected for PPO training.")

    return device


# --------------------------------------------------
# Checkpoint loading
# --------------------------------------------------

def load_sft_state(
    checkpoint_path: Path,
) -> dict:
    """Load and validate an SFT checkpoint."""

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"SFT checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "SFT checkpoint missing model_state_dict."
        )

    logger.success(
        "SFT checkpoint loaded | Path={} | Step={}",
        checkpoint_path,
        checkpoint.get("global_step", "unknown"),
    )

    return checkpoint


def initialize_models(
    config: ModelConfig,
    device: torch.device,
):
    """Initialize all four PPO models from validated checkpoints."""

    sft_checkpoint = load_sft_state(
        SFT_CHECKPOINT
    )

    # Independent policy initialized from SFT.
    policy_model = Llamma(config)

    policy_model.load_state_dict(
        sft_checkpoint["model_state_dict"],
        strict=True,
    )

    # Independent reference initialized from the same SFT weights.
    reference_model = Llamma(config)

    reference_model.load_state_dict(
        sft_checkpoint["model_state_dict"],
        strict=True,
    )

    # Value backbone initialized from SFT.
    value_backbone = Llamma(config)

    value_backbone.load_state_dict(
        sft_checkpoint["model_state_dict"],
        strict=True,
    )

    value_model = ValueModel(
        backbone=value_backbone
    )

    # Reward backbone initialized from SFT.
    reward_backbone = Llamma(config)

    reward_backbone.load_state_dict(
        sft_checkpoint["model_state_dict"],
        strict=True,
    )

    reward_model = RewardModel(
        backbone=reward_backbone
    )

    if not REWARD_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Trained Reward Model checkpoint not found: "
            f"{REWARD_CHECKPOINT}"
        )

    reward_checkpoint = torch.load(
        REWARD_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in reward_checkpoint:
        raise KeyError(
            "Reward checkpoint missing model_state_dict."
        )

    reward_model.load_state_dict(
        reward_checkpoint["model_state_dict"],
        strict=True,
    )

    reward_model.to(device)
    reward_model.eval()

    logger.success(
        "Trained Reward Model loaded | Checkpoint={} | Step={}",
        REWARD_CHECKPOINT,
        reward_checkpoint.get("global_step", "unknown"),
    )

    # Release the temporary checkpoint dictionary.
    del sft_checkpoint
    del reward_checkpoint

    policy_model.to(device)
    reference_model.to(device)
    value_model.to(device)

    logger.info(
        "All four PPO models initialized successfully."
    )

    return (
        policy_model,
        reference_model,
        reward_model,
        value_model,
    )


# --------------------------------------------------
# Prompt dataset
# --------------------------------------------------


def load_prompts(
    dataset_path: Path,
    tokenizer: HFTokenizer,
    max_prompt_length: int,
    max_seq_len: int,
    max_new_tokens: int,
) -> list[torch.Tensor]:
    """Load tokenized prompts from the processed preference dataset.

    The dataset already contains prompt_input_ids, so tokenization
    is not repeated.

    Args:
        dataset_path: Processed preference JSONL path.
        tokenizer: Initialized tokenizer (retained for interface consistency).
        max_prompt_length: Maximum prompt tokens.
        max_seq_len: Model context length.
        max_new_tokens: Maximum generated response tokens.

    Returns:
        List of one-dimensional LongTensor prompt sequences.
    """
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Preference dataset not found: {dataset_path}"
        )

    if max_prompt_length <= 0:
        raise ValueError("max_prompt_length must be positive.")

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")

    if max_prompt_length + max_new_tokens > max_seq_len:
        raise ValueError(
            "Prompt and response lengths exceed model context."
        )

    prompts = []

    total_records = 0
    skipped_records = 0

    with dataset_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            total_records += 1

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}."
                ) from exc

            token_ids = record.get("prompt_input_ids")

            if not isinstance(token_ids, list) or not token_ids:
                skipped_records += 1
                continue

            if any(
                not isinstance(token, int) or isinstance(token, bool)
                for token in token_ids
            ):
                raise ValueError(
                    f"Invalid token IDs at line {line_number}."
                )

            # Retain the latest tokens if prompt exceeds the limit.
            token_ids = token_ids[-max_prompt_length:]

            prompts.append(
                torch.tensor(
                    token_ids,
                    dtype=torch.long,
                )
            )

    if not prompts:
        raise ValueError(
            "No valid prompt_input_ids found in preference dataset."
        )

    logger.success(
        "Tokenized PPO prompts loaded | "
        "Total={} | Valid={} | Skipped={}",
        total_records,
        len(prompts),
        skipped_records,
    )

    logger.info(
        "Prompt length statistics | Min={} | Max={} | Mean={:.2f}",
        min(len(p) for p in prompts),
        max(len(p) for p in prompts),
        sum(len(p) for p in prompts) / len(prompts),
    )

    return prompts



# --------------------------------------------------
# Optimizers and trainer
# --------------------------------------------------

def initialize_trainer(
    policy_model,
    reference_model,
    reward_model,
    value_model,
    device,
) -> PPOTrainer:
    """Initialize policy and value optimizers and PPO trainer."""

    policy_parameters = [
        parameter
        for parameter in policy_model.parameters()
        if parameter.requires_grad
    ]

    value_parameters = [
        parameter
        for parameter in value_model.parameters()
        if parameter.requires_grad
    ]

    policy_optimizer = torch.optim.AdamW(
        policy_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    value_optimizer = torch.optim.AdamW(
        value_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    return PPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        reward_model=reward_model,
        value_model=value_model,
        policy_optimizer=policy_optimizer,
        value_optimizer=value_optimizer,
        device=device,
        beta=BETA,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_epsilon=CLIP_EPSILON,
        value_coefficient=VALUE_COEFFICIENT,
        entropy_coefficient=ENTROPY_COEFFICIENT,
        max_grad_norm=MAX_GRAD_NORM,
        ppo_epochs=PPO_EPOCHS,
        minibatch_size=MINIBATCH_SIZE,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_k=TOP_K,
    )


# --------------------------------------------------
# Training
# --------------------------------------------------

def train(
    trainer: PPOTrainer,
    prompts: list[torch.Tensor],
    tokenizer: HFTokenizer,
    device: torch.device,
    max_steps: int,
    checkpoint_interval: int,
    metrics_path: Path,
    smoke_test: bool,
) -> None:
    """Execute PPO training updates and save metrics/checkpoints."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger.info(
        "Starting PPO training | Updates={} | Device={} | "
        "PPO epochs={} | Max response tokens={}",
        max_steps,
        device,
        PPO_EPOCHS,
        MAX_NEW_TOKENS,
    )

    for update in range(1, max_steps + 1):

        prompt = random.choice(prompts)

        prompts_batch = prompt.unsqueeze(0).to(device)

        metrics = trainer.train_step(
            prompts=prompts_batch,
            eos_token_id=tokenizer.eos_token_id,
        )

        log_metrics(
            metrics_path=metrics_path,
            metrics={
                "update": update,
                "optimizer_step": trainer.global_step,
                "device": str(device),
                **metrics,
            },
        )

        logger.info(
            "Update {}/{} | Optimizer step={} | "
            "Policy loss={:.6f} | Value loss={:.6f} | "
            "Reward={:.6f} | KL={:.6f} | Response length={:.2f}",
            update,
            max_steps,
            trainer.global_step,
            metrics["policy_loss"],
            metrics["value_loss"],
            metrics["mean_reward"],
            metrics["mean_kl"],
            metrics["mean_response_length"],
        )

        should_save = (
            update % checkpoint_interval == 0
            or update == max_steps
        )

        if should_save:

            save_ppo_checkpoint(
                path=OUTPUT_DIR / "latest.pt",
                trainer=trainer,
                config={
                    "smoke_test": smoke_test,
                    "update": update,
                    "learning_rate": LEARNING_RATE,
                    "seed": SEED,
                    "max_new_tokens": MAX_NEW_TOKENS,
                },
            )

    logger.success(
        "PPO training completed | Updates={} | Optimizer steps={}",
        max_steps,
        trainer.global_step,
    )


# --------------------------------------------------
# CLI
# --------------------------------------------------

def parse_args():
    """Parse command-line training arguments."""

    parser = argparse.ArgumentParser(
        description="Train LLaMA using PPO-based RLHF."
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a short CPU or GPU smoke test.",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Number of rollout/training updates.",
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from artifacts/checkpoints/ppo/latest.pt.",
    )

    return parser.parse_args()


def main():
    """Initialize models, data and execute PPO training."""

    args = parse_args()

    _, metrics_path = setup_logging()

    set_seed(SEED)

    device = initialize_device(args.device)

    if args.smoke_test:
        max_steps = 2
        checkpoint_interval = 2

        logger.warning(
            "SMOKE TEST MODE ENABLED | Updates=2"
        )

    else:
        max_steps = args.max_steps
        checkpoint_interval = args.checkpoint_interval

    if max_steps <= 0 or checkpoint_interval <= 0:
        raise ValueError(
            "max_steps and checkpoint_interval must be positive."
        )

    # Initialize tokenizer.
    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=ModelConfig().vocab_size,
    )

    model_config = ModelConfig()

    # Load prompts.
    prompts = load_prompts(
        dataset_path=PREFERENCE_TRAIN,
        tokenizer=tokenizer,
        max_prompt_length=MAX_PROMPT_LENGTH,
        max_seq_len=model_config.max_seq_len,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    # Initialize all PPO models.
    models = initialize_models(
        config=model_config,
        device=device,
    )

    trainer = initialize_trainer(
        *models,
        device=device,
    )

    # Optional resume.
    if args.resume:

        metadata = load_ppo_checkpoint(
            path=OUTPUT_DIR / "latest.pt",
            trainer=trainer,
            restore_rng=True,
        )

        logger.success(
            "PPO training resumed | Global step={}",
            metadata["global_step"],
        )

    # Start training.
    train(
        trainer=trainer,
        prompts=prompts,
        tokenizer=tokenizer,
        device=device,
        max_steps=max_steps,
        checkpoint_interval=checkpoint_interval,
        metrics_path=metrics_path,
        smoke_test=args.smoke_test,
    )

    logger.success(
        "PPO training pipeline completed."
    )


if __name__ == "__main__":
    main()
