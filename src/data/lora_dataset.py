
"""Dataset utilities for LoRA causal language model fine-tuning."""

from typing import Any

import torch
from datasets import load_dataset
from loguru import logger
from torch.utils.data import Dataset


class LoRADataset(Dataset):
    """Fixed-length causal language modeling dataset."""

    def __init__(
        self,
        token_ids: list[int],
        sequence_length: int = 512,
    ) -> None:
        """Create fixed-length input and next-token target sequences."""

        if not isinstance(token_ids, list) or not token_ids:
            raise ValueError("token_ids must be a non-empty list.")

        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int):
            raise TypeError("sequence_length must be an integer.")

        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")

        if not all(isinstance(token, int) and not isinstance(token, bool) for token in token_ids):
            raise TypeError("All token IDs must be integers.")

        if any(token < 0 for token in token_ids):
            raise ValueError("Token IDs cannot be negative.")

        self.sequence_length = sequence_length
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)

        # We need sequence_length + 1 tokens to create
        # input and next-token labels of equal length.
        self.num_sequences = (
            (len(self.token_ids) - 1) // sequence_length
        )

        if self.num_sequences == 0:
            raise ValueError(
                f"Insufficient tokens. At least "
                f"{sequence_length + 1} tokens are required."
            )

        logger.info(
            "LoRA dataset initialized | Tokens={} | "
            "Sequences={} | Sequence length={}",
            len(self.token_ids),
            self.num_sequences,
            sequence_length,
        )

    def __len__(self) -> int:
        """Return the number of complete training sequences."""

        return self.num_sequences

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return input IDs and shifted next-token labels."""

        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("index must be an integer.")

        if index < 0 or index >= self.num_sequences:
            raise IndexError(
                f"Index {index} is outside dataset range."
            )

        start = index * self.sequence_length
        end = start + self.sequence_length + 1

        sequence = self.token_ids[start:end]

        input_ids = sequence[:-1].clone()
        labels = sequence[1:].clone()

        return {
            "input_ids": input_ids,
            "labels": labels,
        }


def tokenize_texts(
    texts: list[str],
    tokenizer: Any,
    eos_token_id: int,
) -> list[int]:
    """Tokenize text documents and append EOS separators."""

    if not isinstance(texts, list):
        raise TypeError("texts must be a list.")

    if not texts:
        raise ValueError("texts cannot be empty.")

    if not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("tokenizer must provide an encode method.")

    if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int):
        raise TypeError("eos_token_id must be an integer.")

    if eos_token_id < 0:
        raise ValueError("eos_token_id cannot be negative.")

    all_token_ids = []

    for text in texts:

        if not isinstance(text, str):
            raise TypeError("Every document must be a string.")

        if not text.strip():
            continue

        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        if token_ids:
            all_token_ids.extend(token_ids)
            all_token_ids.append(eos_token_id)

    if not all_token_ids:
        raise ValueError("Tokenization produced no tokens.")

    logger.info(
        "Tokenization completed | Documents={} | Tokens={}",
        len(texts),
        len(all_token_ids),
    )

    return all_token_ids


def prepare_wikitext_datasets(
    tokenizer: Any,
    sequence_length: int = 512,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
) -> tuple[LoRADataset, LoRADataset]:
    """Download, tokenize and prepare WikiText-2 datasets."""

    if not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("Invalid tokenizer.")

    eos_token_id = getattr(tokenizer, "eos_token_id", None)

    if eos_token_id is None:
        raise ValueError("Tokenizer must provide eos_token_id.")

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive.")

    logger.info("Loading dataset: {}", dataset_name)

    dataset = load_dataset(
        dataset_name,
        dataset_config,
    )

    required_splits = {"train", "validation"}

    if not required_splits.issubset(dataset.keys()):
        raise ValueError(
            f"Dataset must contain {required_splits} splits."
        )

    train_texts = list(dataset["train"]["text"])
    val_texts = list(dataset["validation"]["text"])

    # Tokenize train and validation independently.
    train_tokens = tokenize_texts(
        train_texts,
        tokenizer,
        eos_token_id,
    )

    val_tokens = tokenize_texts(
        val_texts,
        tokenizer,
        eos_token_id,
    )

    train_dataset = LoRADataset(
        token_ids=train_tokens,
        sequence_length=sequence_length,
    )

    val_dataset = LoRADataset(
        token_ids=val_tokens,
        sequence_length=sequence_length,
    )

    logger.success(
        "WikiText-2 prepared | Train sequences={} | "
        "Validation sequences={}",
        len(train_dataset),
        len(val_dataset),
    )

    return train_dataset, val_dataset