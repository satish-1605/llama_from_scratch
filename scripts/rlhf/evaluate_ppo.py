
"""Evaluate SFT vs PPO policy on a held-out prompt set."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from configs.model_config import ModelConfig

from src.models.llama import Llamma
from src.tokenizer.hf_tokenizer import HFTokenizer

from src.rlhf_ppo.rollout import collect_rollouts
from src.rlhf_ppo.ppo_checkpoint import load_ppo_checkpoint

from scripts.rlhf.train_ppo import (
    initialize_models,
    initialize_trainer,
)


# ==========================================================
# Configuration
# ==========================================================

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

SFT_CHECKPOINT = Path("artifacts/checkpoints/sft/best.pt")
REWARD_CHECKPOINT = Path("artifacts/checkpoints/reward_model/best.pt")
PPO_CHECKPOINT = Path("artifacts/checkpoints/ppo/ppo_100_updates.pt")

PREFERENCE_VAL = Path("artifacts/preference/processed/val.jsonl")

OUTPUT_DIR = Path("artifacts/evaluation/ppo")
OUTPUT_PATH = OUTPUT_DIR / "ppo_evaluation.json"

TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

MAX_PROMPT_LENGTH = 256
MAX_NEW_TOKENS = 32

NUM_EVAL_SAMPLES = 100

TEMPERATURE = 1.0
TOP_K = None

SEED = 42


# ==========================================================
# Logging and reproducibility
# ==========================================================

def setup_logging():
    """Configure evaluation logging."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.add(
        OUTPUT_DIR / "evaluation_{time:YYYY-MM-DD_HH-mm-ss}.log",
        rotation="50 MB",
        retention="14 days",
        level="DEBUG",
        encoding="utf-8",
    )

    logger.info("PPO evaluation logging initialized.")


def set_seed(seed):
    """Set reproducible random seeds."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================================
# Validation
# ==========================================================

def validate_paths():
    """Validate all required evaluation files."""

    paths = [
        SFT_CHECKPOINT,
        REWARD_CHECKPOINT,
        PPO_CHECKPOINT,
        PREFERENCE_VAL,
    ]

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    logger.success("All evaluation files verified.")


# ==========================================================
# Load held-out prompts
# ==========================================================

def load_evaluation_prompts():
    """Load prompts from the tokenized validation dataset."""

    prompts = []

    with PREFERENCE_VAL.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            record = json.loads(line)

            token_ids = record.get("prompt_input_ids")

            if not isinstance(token_ids, list) or not token_ids:
                continue

            if any(
                not isinstance(token, int) or isinstance(token, bool)
                for token in token_ids
            ):
                raise ValueError(
                    f"Invalid token IDs at line {line_number}."
                )

            token_ids = token_ids[-MAX_PROMPT_LENGTH:]

            if len(token_ids) + MAX_NEW_TOKENS > 512:
                continue

            prompts.append(
                torch.tensor(token_ids, dtype=torch.long)
            )

            if len(prompts) >= NUM_EVAL_SAMPLES:
                break

    if not prompts:
        raise ValueError("No valid evaluation prompts found.")

    logger.success(
        "Evaluation prompts loaded | Count={}",
        len(prompts),
    )

    return prompts


# ==========================================================
# Model initialization
# ==========================================================

def initialize_evaluation_models():
    """Initialize SFT, reference, reward and value models."""

    config = ModelConfig()

    policy, reference, reward, value = initialize_models(
        config=config,
        device=DEVICE,
    )

    trainer = initialize_trainer(
        policy,
        reference,
        reward,
        value,
        DEVICE,
    )

    # Preserve the original SFT policy before loading PPO weights.
    sft_state = {
        key: tensor.detach().cpu().clone()
        for key, tensor in policy.state_dict().items()
    }

    # Restore trained PPO policy and value model.
    metadata = load_ppo_checkpoint(
        path=PPO_CHECKPOINT,
        trainer=trainer,
        restore_rng=False,
    )

    logger.success(
        "PPO checkpoint loaded | Metadata={}",
        metadata,
    )

    return policy, reference, reward, value, trainer, sft_state


# ==========================================================
# Evaluate one policy
# ==========================================================

@torch.inference_mode()
def evaluate_policy(
    policy,
    reference,
    reward,
    value,
    prompts,
    tokenizer,
    eos_token_id,
    policy_name,
):
    """Generate responses and calculate reward and KL metrics."""

    policy_results = []

    reward_scores = []
    sampled_kl_values = []
    k3_kl_values = []
    response_lengths = []

    eos_terminated = 0
    max_length_terminated = 0

    logger.info(
        "Starting policy evaluation | Policy={} | Samples={}",
        policy_name,
        len(prompts),
    )

    for index, prompt in enumerate(prompts):

        # One prompt per rollout because the current rollout
        # implementation requires equal-length prompts.
        prompt_batch = prompt.unsqueeze(0).to(DEVICE)

        # Reset seed per sample for reproducible comparisons.
        set_seed(SEED + index)

        rollout = collect_rollouts(
            policy_model=policy,
            reference_model=reference,
            reward_model=reward,
            value_model=value,
            prompts=prompt_batch,
            eos_token_id=eos_token_id,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_k=TOP_K,
        )

        response_mask = rollout.response_mask.bool()

        old_log_probs = rollout.old_log_probs
        ref_log_probs = rollout.ref_log_probs

        # Log ratio: log(policy / reference).
        log_ratio = old_log_probs - ref_log_probs

        valid_log_ratio = log_ratio[response_mask]

        # Sampled KL estimate.
        sampled_kl = valid_log_ratio.mean()

        # Non-negative K3 estimator.
        # exp(-log_ratio) + log_ratio - 1
        k3 = (
            torch.exp(-valid_log_ratio)
            + valid_log_ratio
            - 1.0
        )

        k3_mean = k3.mean()

        score = rollout.rm_scores.mean().item()

        response = rollout.response_ids[0][
            response_mask[0]
        ]

        response_length = response.numel()

        response_text = tokenizer.decode(
            response.cpu().tolist(),
            skip_special_tokens=True,
        )

        prompt_text = tokenizer.decode(
            prompt.tolist(),
            skip_special_tokens=True,
        )

        terminated_by_eos = (
            response_length > 0
            and response[-1].item() == eos_token_id
        )

        if terminated_by_eos:
            eos_terminated += 1
        else:
            max_length_terminated += 1

        reward_scores.append(score)
        sampled_kl_values.append(sampled_kl.item())
        k3_kl_values.append(k3_mean.item())
        response_lengths.append(response_length)

        policy_results.append({
            "sample_id": index,
            "prompt": prompt_text,
            "response": response_text,
            "reward_score": score,
            "sampled_kl": sampled_kl.item(),
            "k3_kl": k3_mean.item(),
            "response_length": response_length,
            "terminated_by_eos": terminated_by_eos,
        })

        if (index + 1) % 10 == 0:
            logger.info(
                "{} evaluation progress | {}/{}",
                policy_name,
                index + 1,
                len(prompts),
            )

    results = {
        "policy_name": policy_name,
        "num_samples": len(prompts),
        "mean_reward": float(np.mean(reward_scores)),
        "std_reward": float(np.std(reward_scores)),
        "mean_sampled_kl": float(np.mean(sampled_kl_values)),
        "mean_k3_kl": float(np.mean(k3_kl_values)),
        "mean_response_length": float(np.mean(response_lengths)),
        "eos_termination_rate": eos_terminated / len(prompts),
        "max_length_termination_rate": (
            max_length_terminated / len(prompts)
        ),
        "responses": policy_results,
    }

    logger.success(
        "{} evaluation completed | Reward={:.6f} | "
        "Sampled KL={:.6f} | K3 KL={:.6f} | "
        "Response length={:.2f}",
        policy_name,
        results["mean_reward"],
        results["mean_sampled_kl"],
        results["mean_k3_kl"],
        results["mean_response_length"],
    )

    return results


# ==========================================================
# Main
# ==========================================================

def main():
    """Run SFT versus PPO evaluation."""

    setup_logging()
    set_seed(SEED)

    logger.info("======================================")
    logger.info("PPO EVALUATION STARTED")
    logger.info("Device={}", DEVICE)
    logger.info("======================================")

    if DEVICE.type == "cuda":
        logger.info(
            "GPU={}",
            torch.cuda.get_device_name(DEVICE),
        )

    validate_paths()

    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
    )

    prompts = load_evaluation_prompts()

    (
        policy,
        reference,
        reward,
        value,
        trainer,
        sft_state,
    ) = initialize_evaluation_models()

    # ------------------------------------------
    # 1. Evaluate original SFT policy
    # ------------------------------------------

    policy.load_state_dict(sft_state, strict=True)
    policy.eval()

    reference.eval()
    reward.eval()
    value.eval()

    sft_results = evaluate_policy(
        policy=policy,
        reference=reference,
        reward=reward,
        value=value,
        prompts=prompts,
        tokenizer=tokenizer,
        eos_token_id=tokenizer.eos_token_id,
        policy_name="SFT",
    )

    # ------------------------------------------
    # 2. Evaluate PPO-trained policy
    # ------------------------------------------

    policy.load_state_dict(
        trainer.policy_model.state_dict(),
        strict=True,
    )

    policy.eval()

    ppo_results = evaluate_policy(
        policy=policy,
        reference=reference,
        reward=reward,
        value=value,
        prompts=prompts,
        tokenizer=tokenizer,
        eos_token_id=tokenizer.eos_token_id,
        policy_name="PPO",
    )

    # ------------------------------------------
    # 3. Comparison
    # ------------------------------------------

    comparison = {
        "sft_mean_reward": sft_results["mean_reward"],
        "ppo_mean_reward": ppo_results["mean_reward"],
        "reward_difference": (
            ppo_results["mean_reward"]
            - sft_results["mean_reward"]
        ),
        "sft_mean_k3_kl": sft_results["mean_k3_kl"],
        "ppo_mean_k3_kl": ppo_results["mean_k3_kl"],
        "sft_mean_response_length": (
            sft_results["mean_response_length"]
        ),
        "ppo_mean_response_length": (
            ppo_results["mean_response_length"]
        ),
    }

    report = {
        "device": str(DEVICE),
        "checkpoint": str(PPO_CHECKPOINT),
        "num_evaluation_samples": len(prompts),
        "comparison": comparison,
        "sft": sft_results,
        "ppo": ppo_results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.success(
        "======================================"
    )

    logger.success(
        "SFT mean reward={:.6f}",
        sft_results["mean_reward"],
    )

    logger.success(
        "PPO mean reward={:.6f}",
        ppo_results["mean_reward"],
    )

    logger.success(
        "Reward difference={:.6f}",
        comparison["reward_difference"],
    )

    logger.success(
        "Evaluation report saved | Path={}",
        OUTPUT_PATH,
    )

    logger.success(
        "PPO evaluation pipeline completed."
    )


if __name__ == "__main__":
    main()
