
"""Dataset and collator for reward model preference training."""

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from loguru import logger

from src.preference.dataset import load_processed_preference_jsonl

class RewardPreferenceDataset(Dataset):
    """Load tokenized preference pairs for reward model training."""

    def __init__(self, file_path: str | Path) -> None:
        """
        Initialize the reward preference dataset.

        Args:
            file_path: Processed preference JSONL file.
        """
        self.records = load_processed_preference_jsonl(file_path)

        logger.info(
            "Reward preference dataset loaded | Examples={}",
            len(self.records),
        )

    def __len__(self) -> int:
        """Return the number of preference examples."""
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """
        Return one preference example.

        Both responses receive the same prompt prefix.

        Args:
            index: Dataset index.

        Returns:
            Dictionary containing chosen and rejected token sequences.
        """
        if index < 0 or index >= len(self.records):
            raise IndexError(f"Invalid dataset index: {index}")

        record = self.records[index]

        prompt = record["prompt_input_ids"]
        chosen = record["chosen_input_ids"]
        rejected = record["rejected_input_ids"]

        return {
            "id": record["id"],
            "chosen_input_ids": prompt + chosen,
            "rejected_input_ids": prompt + rejected,
        }


class RewardPreferenceCollator:
    """Dynamically right-pad chosen and rejected sequences independently."""

    def __init__(
        self,
        pad_token_id: int,
        max_seq_len: int | None = None,
    ) -> None:
        """
        Initialize the preference collator.

        Args:
            pad_token_id: Token ID used for padding.
            max_seq_len: Optional maximum sequence length.
        """
        if not isinstance(pad_token_id, int) or isinstance(
            pad_token_id, bool
        ):
            raise TypeError("pad_token_id must be an integer.")

        if pad_token_id < 0:
            raise ValueError("pad_token_id cannot be negative.")

        if max_seq_len is not None and max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")

        self.pad_token_id = pad_token_id
        self.max_seq_len = max_seq_len

    def _pad_sequences(
        self,
        sequences: list[list[int]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Right-pad a collection of token sequences.

        Returns:
            input_ids: [B, T_max]
            attention_mask: [B, T_max]
        """
        if not sequences:
            raise ValueError("Cannot pad an empty sequence collection.")

        lengths = []

        for sequence in sequences:
            if not isinstance(sequence, list) or not sequence:
                raise ValueError("Every sequence must be a non-empty list.")

            if not all(
                isinstance(token, int) and not isinstance(token, bool)
                for token in sequence
            ):
                raise TypeError("Token sequences must contain integers.")

            if any(token < 0 for token in sequence):
                raise ValueError("Token IDs cannot be negative.")

            if (
                self.max_seq_len is not None
                and len(sequence) > self.max_seq_len
            ):
                raise ValueError(
                    "Sequence exceeds configured max_seq_len."
                )

            lengths.append(len(sequence))

        max_length = max(lengths)
        batch_size = len(sequences)

        input_ids = torch.full(
            (batch_size, max_length),
            fill_value=self.pad_token_id,
            dtype=torch.long,
        )

        attention_mask = torch.zeros(
            (batch_size, max_length),
            dtype=torch.long,
        )

        for index, sequence in enumerate(sequences):
            sequence_length = len(sequence)

            input_ids[index, :sequence_length] = torch.tensor(
                sequence,
                dtype=torch.long,
            )

            attention_mask[index, :sequence_length] = 1

        return input_ids, attention_mask

    def __call__(
        self,
        batch: list[dict[str, Any]],
    ) -> dict[str, torch.Tensor | list[str]]:
        """
        Collate preference examples into a padded batch.

        Returns:
            Dictionary containing:
                chosen_input_ids: [B, T_chosen]
                chosen_attention_mask: [B, T_chosen]
                rejected_input_ids: [B, T_rejected]
                rejected_attention_mask: [B, T_rejected]
                ids: List of preference IDs.
        """
        if not batch:
            raise ValueError("Cannot collate an empty batch.")

        chosen_sequences = [
            example["chosen_input_ids"] for example in batch
        ]

        rejected_sequences = [
            example["rejected_input_ids"] for example in batch
        ]

        chosen_ids, chosen_mask = self._pad_sequences(
            chosen_sequences
        )

        rejected_ids, rejected_mask = self._pad_sequences(
            rejected_sequences
        )

        return {
            "chosen_input_ids": chosen_ids,
            "chosen_attention_mask": chosen_mask,
            "rejected_input_ids": rejected_ids,
            "rejected_attention_mask": rejected_mask,
            "ids": [example["id"] for example in batch],
        }
