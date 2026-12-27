
"""Evaluate the best DPO checkpoint on held-out preferences."""

from torch.utils.data import DataLoader
from loguru import logger

from configs.dpo_config import DPOConfig
from configs.model_config import ModelConfig

from src.tokenizer.hf_tokenizer import HFTokenizer
from src.dpo.dataset import DPODataset, DPOCollator

from src.dpo.trainer import (
    DPOTrainer,
    initialize_policy_and_reference,
)


TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

DPO_CHECKPOINT = "artifacts/checkpoints/dpo/best.pt"


def main():
    """Evaluate the trained DPO policy."""

    config = DPOConfig()
    model_config = ModelConfig()

    # 1. Load tokenizer
    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=model_config.vocab_size,
    )

    pad_token_id = tokenizer.tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    # 2. Initialize SFT policy and reference
    policy_model, reference_model = (
        initialize_policy_and_reference(
            model_config=model_config,
            checkpoint_path=config.policy_checkpoint,
            device=config.device,
        )
    )

    # 3. Load held-out preference dataset
    val_dataset = DPODataset(
        config.preference_val_path
    )

    collator = DPOCollator(
        pad_token_id=pad_token_id,
        max_seq_len=config.max_seq_len,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=config.device.startswith("cuda"),
        drop_last=False,
        collate_fn=collator,
    )

    # 4. Initialize trainer
    trainer = DPOTrainer(
        policy_model=policy_model,
        reference_model=reference_model,
        train_loader=val_loader,
        val_loader=val_loader,
        config=config,
    )

    # 5. Load trained DPO policy
    trainer.resume_from_checkpoint(
        DPO_CHECKPOINT
    )

    # 6. Run complete validation
    metrics = trainer.evaluate()

    logger.success("DPO Evaluation Completed")

    for name, value in metrics.items():
        logger.info("{} = {:.6f}", name, value)

    return metrics


if __name__ == "__main__":
    main()
