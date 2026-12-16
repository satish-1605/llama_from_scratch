
"""Prepare WikiText-2 for LoRA fine-tuning."""

from pathlib import Path

import torch
from loguru import logger

from src.tokenizer.hf_tokenizer import HFTokenizer
from src.data.lora_dataset import prepare_wikitext_datasets
from src.data.dataset import create_dataloader


TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def main():
    """Prepare and inspect WikiText-2 datasets."""

    output_dir = Path("artifacts/processed/lora")
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=32000,
    )

    train_dataset, val_dataset = prepare_wikitext_datasets(
        tokenizer=tokenizer,
        sequence_length=512,
    )

    # Save tokenized datasets for reproducibility.
    torch.save(
        train_dataset.token_ids,
        output_dir / "train_tokens.pt",
    )

    torch.save(
        val_dataset.token_ids,
        output_dir / "val_tokens.pt",
    )

    train_loader = create_dataloader(
        dataset=train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    val_loader = create_dataloader(
        dataset=val_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    input_ids, labels = next(iter(train_loader))

    assert input_ids.shape == (2, 512)
    assert labels.shape == (2, 512)

    logger.success(
        "Dataset preparation completed | "
        "Train={} | Validation={} | "
        "Train batches={} | Validation batches={}",
        len(train_dataset),
        len(val_dataset),
        len(train_loader),
        len(val_loader),
    )

    logger.info(
        "Sample batch | Input={} | Labels={}",
        tuple(input_ids.shape),
        tuple(labels.shape),
    )


if __name__ == "__main__":
    main()
