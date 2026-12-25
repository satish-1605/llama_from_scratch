
"""Independent evaluation of a trained reward model."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from loguru import logger

from configs.model_config import ModelConfig

from src.models.llama import Llamma
from src.data.reward_dataset import (
    RewardPreferenceDataset,
    RewardPreferenceCollator,
)
from src.models.reward_model import RewardModel
from src.training.reward_checkpoint import initialize_reward_model
from src.training.reward_loss import pairwise_reward_loss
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

PREFERENCE_VAL = Path(
    "artifacts/preference/processed/val.jsonl"
)

OUTPUT_DIR = Path(
    "artifacts/evaluation/reward_model"
)

OUTPUT_PATH = OUTPUT_DIR / "reward_evaluation.json"


# --------------------------------------------------
# Configuration
# --------------------------------------------------

TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

BATCH_SIZE = 8
MAX_SEQ_LEN = 512


def validate_paths() -> None:
    """Validate all required evaluation files."""

    required_paths = [
        SFT_CHECKPOINT,
        REWARD_CHECKPOINT,
        PREFERENCE_VAL,
    ]

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    logger.success("All evaluation files verified.")


def initialize_device() -> torch.device:
    """Initialize the evaluation device."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info(
        "Evaluation device={} ",
        device,
    )

    if device.type == "cuda":
        logger.info(
            "GPU={}",
            torch.cuda.get_device_name(device),
        )

    return device


def load_trained_reward_model(
    device: torch.device,
) -> RewardModel:
    """Initialize and load the trained reward model."""

    config = ModelConfig()

    backbone = Llamma(config=config)

    # Initialize backbone from the SFT checkpoint.
    reward_model = initialize_reward_model(
        sft_checkpoint_path=SFT_CHECKPOINT,
        backbone=backbone,
        device=device,
    )

    # Load trained reward model weights.
    checkpoint = torch.load(
        REWARD_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Reward checkpoint missing model_state_dict."
        )

    reward_model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    reward_model.to(device)
    reward_model.eval()

    logger.success(
        "Trained Reward Model loaded | "
        "Checkpoint={} | Epoch={} | Step={}",
        REWARD_CHECKPOINT,
        checkpoint.get("epoch", "unknown"),
        checkpoint.get("global_step", "unknown"),
    )

    return reward_model


@torch.inference_mode()
def evaluate_reward_model(
    model: RewardModel,
    data_loader: DataLoader,
    device: torch.device,
) -> dict:
    """Evaluate reward scores and preference separation."""

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    chosen_rewards_all = []
    rejected_rewards_all = []

    for batch in data_loader:

        batch = {
            key: value.to(device, non_blocking=True)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in batch.items()
        }

        # Calculate chosen response rewards.
        chosen_rewards = model(
            input_ids=batch["chosen_input_ids"],
            attention_mask=batch["chosen_attention_mask"],
        )

        # Calculate rejected response rewards.
        rejected_rewards = model(
            input_ids=batch["rejected_input_ids"],
            attention_mask=batch["rejected_attention_mask"],
        )

        # Pairwise preference loss.
        loss = pairwise_reward_loss(
            chosen_rewards,
            rejected_rewards,
        )

        batch_size = chosen_rewards.size(0)

        # Reward margin = chosen reward - rejected reward.
        reward_margins = (
            chosen_rewards - rejected_rewards
        )

        total_loss += loss.item() * batch_size

        total_correct += (
            reward_margins > 0
        ).sum().item()

        total_examples += batch_size

        chosen_rewards_all.append(
            chosen_rewards.cpu()
        )

        rejected_rewards_all.append(
            rejected_rewards.cpu()
        )

    if total_examples == 0:
        raise ValueError(
            "Validation DataLoader produced no examples."
        )

    chosen_rewards = torch.cat(
        chosen_rewards_all
    )

    rejected_rewards = torch.cat(
        rejected_rewards_all
    )

    reward_margins = (
        chosen_rewards - rejected_rewards
    )

    # --------------------------------------------------
    # Aggregate metrics
    # --------------------------------------------------

    metrics = {
        "num_examples": total_examples,

        "pairwise_loss": (
            total_loss / total_examples
        ),

        "preference_accuracy": (
            total_correct / total_examples
        ),

        "chosen_reward_mean": (
            chosen_rewards.mean().item()
        ),

        "rejected_reward_mean": (
            rejected_rewards.mean().item()
        ),

        "reward_margin_mean": (
            reward_margins.mean().item()
        ),

        "reward_margin_std": (
            reward_margins.std(unbiased=False).item()
        ),

        "reward_margin_min": (
            reward_margins.min().item()
        ),

        "reward_margin_max": (
            reward_margins.max().item()
        ),

        "reward_margin_median": (
            reward_margins.median().item()
        ),

        "positive_margin_fraction": (
            (reward_margins > 0).float().mean().item()
        ),
    }

    return metrics


def save_metrics(metrics: dict) -> None:
    """Save evaluation metrics as JSON."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
        )

    logger.success(
        "Evaluation results saved | Path={}",
        OUTPUT_PATH,
    )


def main() -> None:
    """Execute independent Reward Model evaluation."""

    logger.info(
        "Starting independent Reward Model evaluation."
    )

    validate_paths()

    device = initialize_device()

    # --------------------------------------------------
    # 1. Load trained reward model
    # --------------------------------------------------

    reward_model = load_trained_reward_model(
        device=device,
    )

    # --------------------------------------------------
    # 2. Initialize tokenizer
    # --------------------------------------------------

    config = ModelConfig()

    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=config.vocab_size,
    )

    pad_token_id = tokenizer.tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    if pad_token_id is None:
        raise ValueError(
            "Tokenizer must provide PAD or EOS token ID."
        )

    # --------------------------------------------------
    # 3. Load validation dataset
    # --------------------------------------------------

    dataset = RewardPreferenceDataset(
        str(PREFERENCE_VAL)
    )

    collator = RewardPreferenceCollator(
        pad_token_id=pad_token_id,
        max_seq_len=MAX_SEQ_LEN,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    logger.info(
        "Evaluation dataset loaded | "
        "Examples={} | Batches={}",
        len(dataset),
        len(data_loader),
    )

    # --------------------------------------------------
    # 4. Evaluate
    # --------------------------------------------------

    metrics = evaluate_reward_model(
        model=reward_model,
        data_loader=data_loader,
        device=device,
    )

    # --------------------------------------------------
    # 5. Display results
    # --------------------------------------------------

    logger.success(
        "Reward Model Evaluation Results"
    )

    for key, value in metrics.items():

        if isinstance(value, float):
            logger.info(
                "{} = {:.6f}",
                key,
                value,
            )
        else:
            logger.info(
                "{} = {}",
                key,
                value,
            )

    # --------------------------------------------------
    # 6. Save results
    # --------------------------------------------------

    save_metrics(metrics)

    logger.success(
        "Independent Reward Model evaluation completed."
    )


if __name__ == "__main__":
    main()
