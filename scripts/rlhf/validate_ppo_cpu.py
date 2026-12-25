
"""CPU validation for PPO KL estimation and checkpoint restoration."""

import torch
from pathlib import Path
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.models.reward_model import RewardModel
from src.rlhf_ppo.value_model import ValueModel
from src.rlhf_ppo.reward_shaping import compute_token_kl
from src.rlhf_ppo.ppo_checkpoint import load_ppo_checkpoint

from scripts.rlhf.train_ppo import (
    initialize_models,
    initialize_trainer,
)

DEVICE = torch.device("cpu")
PPO_CHECKPOINT = Path("artifacts/checkpoints/ppo/latest.pt")

# --------------------------------------------------
# 1. KL estimator validation
# --------------------------------------------------

def validate_kl():

    logger.info("Starting KL validation.")

    batch_size = 4
    seq_len = 8

    torch.manual_seed(42)

    # Simulated old and reference policy log probabilities.
    old_log_probs = torch.randn(batch_size, seq_len) * 0.5
    ref_log_probs = old_log_probs + torch.randn(
        batch_size, seq_len
    ) * 0.1

    response_mask = torch.ones(
        batch_size, seq_len, dtype=torch.long
    )

    # Sampled KL estimate used in the current implementation.
    sampled_kl = compute_token_kl(
        old_log_probs,
        ref_log_probs,
        response_mask,
    )

    # K3 estimator:
    # KL(old || reference)
    #
    # log_ratio = log(reference / old)
    log_ratio = ref_log_probs - old_log_probs

    k3_kl = (
        torch.exp(log_ratio) - log_ratio - 1.0
    )

    masked_k3 = k3_kl * response_mask

    sampled_mean = (
        sampled_kl.sum() / response_mask.sum()
    )

    k3_mean = (
        masked_k3.sum() / response_mask.sum()
    )

    logger.info(
        "Sampled KL mean: {:.8f}",
        sampled_mean.item(),
    )

    logger.info(
        "K3 KL mean: {:.8f}",
        k3_mean.item(),
    )

    assert torch.isfinite(sampled_kl).all()
    assert torch.isfinite(k3_kl).all()

    # K3 estimator is non-negative up to floating-point tolerance.
    assert torch.all(k3_kl >= -1e-6)

    # Identical policies must produce zero KL.
    identical_kl = compute_token_kl(
        old_log_probs,
        old_log_probs,
        response_mask,
    )

    assert torch.allclose(
        identical_kl,
        torch.zeros_like(identical_kl),
        atol=1e-7,
    )

    identical_k3 = (
        torch.exp(torch.zeros_like(old_log_probs))
        - 0.0 - 1.0
    )

    assert torch.allclose(
        identical_k3,
        torch.zeros_like(identical_k3),
        atol=1e-7,
    )

    # Padding must contribute zero.
    padding_mask = response_mask.clone()
    padding_mask[:, -2:] = 0

    masked_kl = compute_token_kl(
        old_log_probs,
        ref_log_probs,
        padding_mask,
    )

    assert torch.all(masked_kl[:, -2:] == 0)

    logger.success("KL validation PASSED.")


# --------------------------------------------------
# 2. Checkpoint structure validation
# --------------------------------------------------

def validate_checkpoint_exists():

    if not PPO_CHECKPOINT.is_file():
        raise FileNotFoundError(PPO_CHECKPOINT)

    checkpoint = torch.load(
        PPO_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    logger.info(
        "Checkpoint keys: {}",
        list(checkpoint.keys()),
    )

    logger.info(
        "Checkpoint size: {:.2f} MB",
        PPO_CHECKPOINT.stat().st_size / (1024 ** 2),
    )

    return checkpoint


# --------------------------------------------------
# 3. Checkpoint restoration validation
# --------------------------------------------------

def validate_checkpoint_restoration():

    logger.info("Initializing fresh PPO models on CPU.")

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

    logger.info(
        "Fresh trainer initialized | Global step={}",
        trainer.global_step,
    )

    metadata = load_ppo_checkpoint(
        path=PPO_CHECKPOINT,
        trainer=trainer,
        restore_rng=False,
    )

    logger.info(
        "Checkpoint metadata: {}",
        metadata,
    )

    # Verify global step restoration.
    restored_step = trainer.global_step

    assert restored_step > 0, (
        "PPO global step was not restored."
    )

    if isinstance(metadata, dict) and "global_step" in metadata:
        assert metadata["global_step"] == restored_step

    # Verify policy parameters are finite.
    for name, parameter in trainer.policy_model.named_parameters():
        assert torch.isfinite(parameter).all(), (
            f"Invalid policy parameter: {name}"
        )

    # Verify value parameters are finite.
    for name, parameter in trainer.value_model.named_parameters():
        assert torch.isfinite(parameter).all(), (
            f"Invalid value parameter: {name}"
        )

    # Verify optimizer states were restored.
    assert len(trainer.policy_optimizer.state) > 0, (
        "Policy optimizer state is empty."
    )

    assert len(trainer.value_optimizer.state) > 0, (
        "Value optimizer state is empty."
    )

    logger.success(
        "Checkpoint restoration PASSED | Global step={}",
        restored_step,
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    logger.info("======================================")
    logger.info("PPO CPU VALIDATION STARTED")
    logger.info("======================================")

    torch.set_num_threads(4)

    validate_kl()

    validate_checkpoint_exists()

    validate_checkpoint_restoration()

    logger.success("======================================")
    logger.success("ALL PPO CPU VALIDATIONS PASSED")
    logger.success("======================================")


if __name__ == "__main__":
    main()
