
"""Evaluate SFT and DPO policies on held-out preference pairs."""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from loguru import logger

from configs.model_config import ModelConfig
from configs.dpo_config import DPOConfig

from src.models.llama import Llamma
from src.tokenizer.hf_tokenizer import HFTokenizer

from src.dpo.dataset import DPODataset, DPOCollator
from src.dpo.log_probs import compute_sequence_log_probs
from src.dpo.dpo_loss import compute_dpo_loss


TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

SFT_CHECKPOINT = Path("artifacts/checkpoints/sft/best.pt")
DPO_CHECKPOINT = Path("artifacts/checkpoints/dpo/best.pt")

OUTPUT_PATH = Path(
    "artifacts/evaluation/dpo_preference_eval.json"
)


def load_model(checkpoint_path, model_config, device):
    """Load a model from a training checkpoint."""

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = Llamma(config=model_config)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    logger.success(
        "Loaded {} | Step={}",
        checkpoint_path,
        checkpoint.get("global_step"),
    )

    return model


def get_autocast_context(device):
    """Return BF16 autocast when supported."""

    if (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    ):
        return torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        )

    return nullcontext()


@torch.inference_mode()
def evaluate_policy(
    policy_model,
    reference_model,
    val_loader,
    device,
    beta=0.1,
):
    """Evaluate pairwise preference and optional DPO reward metrics."""

    policy_model.eval()

    if reference_model is not None:
        reference_model.eval()

    totals = {
        "examples": 0,
        "chosen_logp": 0.0,
        "rejected_logp": 0.0,
        "preference_margin": 0.0,
        "preference_accuracy": 0.0,
        "dpo_loss": 0.0,
        "reward_margin": 0.0,
        "reward_accuracy": 0.0,
    }

    required_keys = (
        "chosen_input_ids",
        "chosen_attention_mask",
        "chosen_response_mask",
        "rejected_input_ids",
        "rejected_attention_mask",
        "rejected_response_mask",
    )

    autocast = get_autocast_context(device)

    for batch in val_loader:

        for key in required_keys:
            batch[key] = batch[key].to(
                device,
                non_blocking=True,
            )

        # Policy chosen/rejected forward passes.
        with autocast:

            chosen_logits = policy_model(
                batch["chosen_input_ids"]
            )

            rejected_logits = policy_model(
                batch["rejected_input_ids"]
            )

            chosen_logps, _ = compute_sequence_log_probs(
                logits=chosen_logits,
                input_ids=batch["chosen_input_ids"],
                response_mask=batch["chosen_response_mask"],
                attention_mask=batch["chosen_attention_mask"],
            )

            rejected_logps, _ = compute_sequence_log_probs(
                logits=rejected_logits,
                input_ids=batch["rejected_input_ids"],
                response_mask=batch["rejected_response_mask"],
                attention_mask=batch["rejected_attention_mask"],
            )

        margin = chosen_logps - rejected_logps

        batch_size = margin.shape[0]

        totals["examples"] += batch_size
        totals["chosen_logp"] += chosen_logps.sum().item()
        totals["rejected_logp"] += rejected_logps.sum().item()
        totals["preference_margin"] += margin.sum().item()

        # Count ties as half-correct.
        accuracy = torch.where(
            margin > 0,
            1.0,
            torch.where(
                margin == 0,
                0.5,
                0.0,
            ),
        )

        totals["preference_accuracy"] += accuracy.sum().item()

        # DPO-specific implicit reward evaluation.
        if reference_model is not None:

            with autocast:

                reference_chosen_logits = reference_model(
                    batch["chosen_input_ids"]
                )

                reference_rejected_logits = reference_model(
                    batch["rejected_input_ids"]
                )

                reference_chosen_logps, _ = compute_sequence_log_probs(
                    logits=reference_chosen_logits,
                    input_ids=batch["chosen_input_ids"],
                    response_mask=batch["chosen_response_mask"],
                    attention_mask=batch["chosen_attention_mask"],
                )

                reference_rejected_logps, _ = compute_sequence_log_probs(
                    logits=reference_rejected_logits,
                    input_ids=batch["rejected_input_ids"],
                    response_mask=batch["rejected_response_mask"],
                    attention_mask=batch["rejected_attention_mask"],
                )

            losses, chosen_rewards, rejected_rewards = compute_dpo_loss(
                policy_chosen_logps=chosen_logps,
                policy_rejected_logps=rejected_logps,
                reference_chosen_logps=reference_chosen_logps,
                reference_rejected_logps=reference_rejected_logps,
                beta=beta,
            )

            reward_margin = chosen_rewards - rejected_rewards

            totals["dpo_loss"] += losses.sum().item()
            totals["reward_margin"] += reward_margin.sum().item()

            totals["reward_accuracy"] += (
                (reward_margin > 0).float().sum().item()
            )

    count = totals["examples"]

    if count == 0:
        raise RuntimeError("Validation dataset is empty.")

    metrics = {
        "examples": count,
        "chosen_logp": totals["chosen_logp"] / count,
        "rejected_logp": totals["rejected_logp"] / count,
        "preference_margin": totals["preference_margin"] / count,
        "preference_accuracy": totals["preference_accuracy"] / count,
    }

    if reference_model is not None:
        metrics.update({
            "dpo_loss": totals["dpo_loss"] / count,
            "reward_margin": totals["reward_margin"] / count,
            "reward_accuracy": totals["reward_accuracy"] / count,
        })

    return metrics


def main():
    """Run SFT versus DPO preference evaluation."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("Evaluation device: {}", device)

    model_config = ModelConfig()
    dpo_config = DPOConfig()

    # 1. Tokenizer.
    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=model_config.vocab_size,
    )

    pad_token_id = tokenizer.tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    # 2. Load models.
    sft_model = load_model(
        SFT_CHECKPOINT,
        model_config,
        device,
    )

    dpo_model = load_model(
        DPO_CHECKPOINT,
        model_config,
        device,
    )

    # SFT is the frozen reference policy for DPO evaluation.
    sft_model.requires_grad_(False)

    # 3. Load the same preference validation dataset.
    val_dataset = DPODataset(
        dpo_config.preference_val_path
    )

    collator = DPOCollator(
        pad_token_id=pad_token_id,
        max_seq_len=dpo_config.max_seq_len,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=dpo_config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=collator,
    )

    logger.info(
        "Preference validation examples={}",
        len(val_dataset),
    )

    # 4. Evaluate SFT baseline.
    logger.info("Evaluating SFT baseline.")

    sft_metrics = evaluate_policy(
        policy_model=sft_model,
        reference_model=None,
        val_loader=val_loader,
        device=device,
    )

    # 5. Evaluate DPO policy against SFT reference.
    logger.info("Evaluating DPO policy.")

    dpo_metrics = evaluate_policy(
        policy_model=dpo_model,
        reference_model=sft_model,
        val_loader=val_loader,
        device=device,
        beta=dpo_config.beta,
    )

    # 6. Display results.
    results = {
        "dataset": str(dpo_config.preference_val_path),
        "examples": len(val_dataset),
        "sft": sft_metrics,
        "dpo": dpo_metrics,
    }

    logger.info("========== SFT EVALUATION ==========")

    for key, value in sft_metrics.items():
        logger.info("{}: {:.6f}", key, value)

    logger.info("========== DPO EVALUATION ==========")

    for key, value in dpo_metrics.items():
        logger.info("{}: {:.6f}", key, value)

    # 7. Save results.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    logger.success(
        "Evaluation completed | Results={}",
        OUTPUT_PATH,
    )

    del sft_model, dpo_model

    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
