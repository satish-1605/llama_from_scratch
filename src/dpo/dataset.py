
"""Dataset and collation utilities for DPO training."""

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from loguru import logger


class DPODataset(Dataset):
    """Load tokenized preference pairs from a processed JSONL file."""

    REQUIRED_FIELDS = {
        "id",
        "prompt_input_ids",
        "chosen_input_ids",
        "rejected_input_ids",
        "metadata",
    }

    TOKEN_FIELDS = (
        "prompt_input_ids",
        "chosen_input_ids",
        "rejected_input_ids",
    )

    def __init__(self, file_path: str | Path) -> None:
        """Load and validate processed preference examples."""
        self.file_path = Path(file_path)

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"DPO dataset not found: {self.file_path}"
            )

        if not self.file_path.is_file():
            raise ValueError("Dataset path must be a file.")

        self.records = []

        with self.file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                    self._validate_record(record)
                    self.records.append(record)

                except (json.JSONDecodeError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid DPO record at line {line_number}: {error}"
                    ) from error

        if not self.records:
            raise ValueError("DPO dataset cannot be empty.")

        logger.info(
            "DPO dataset loaded | path={} | examples={}",
            self.file_path,
            len(self.records),
        )

    def _validate_record(self, record: dict[str, Any]) -> None:
        """Validate one tokenized preference record."""
        if not isinstance(record, dict):
            raise TypeError("Each record must be a dictionary.")

        missing = self.REQUIRED_FIELDS - set(record)

        if missing:
            raise ValueError(
                f"Missing required fields: {sorted(missing)}"
            )

        if not isinstance(record["id"], str) or not record["id"].strip():
            raise ValueError("Record ID must be a non-empty string.")

        if not isinstance(record["metadata"], dict):
            raise ValueError("Metadata must be a dictionary.")

        for field in self.TOKEN_FIELDS:
            tokens = record[field]

            if not isinstance(tokens, list) or not tokens:
                raise ValueError(
                    f"{field} must be a non-empty list."
                )

            if not all(
                isinstance(token, int) and not isinstance(token, bool)
                for token in tokens
            ):
                raise ValueError(
                    f"{field} must contain integer token IDs."
                )

            if any(token < 0 for token in tokens):
                raise ValueError(
                    f"{field} cannot contain negative token IDs."
                )

    def __len__(self) -> int:
        """Return the number of preference pairs."""
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one preference example."""
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("Dataset index must be an integer.")

        if index < 0 or index >= len(self.records):
            raise IndexError("DPO dataset index out of range.")

        record = self.records[index]

        return {
            "id": record["id"],
            "prompt_input_ids": record["prompt_input_ids"],
            "chosen_input_ids": record["chosen_input_ids"],
            "rejected_input_ids": record["rejected_input_ids"],
            "metadata": record["metadata"],
        }


class DPOCollator:
    """Construct padded chosen and rejected batches for DPO."""

    def __init__(
        self,
        pad_token_id: int,
        max_seq_len: int,
    ) -> None:
        """Initialize DPO batch collation."""
        if (
            not isinstance(pad_token_id, int)
            or isinstance(pad_token_id, bool)
            or pad_token_id < 0
        ):
            raise ValueError("pad_token_id must be a non-negative integer.")

        if (
            not isinstance(max_seq_len, int)
            or isinstance(max_seq_len, bool)
            or max_seq_len < 2
        ):
            raise ValueError("max_seq_len must be an integer >= 2.")

        self.pad_token_id = pad_token_id
        self.max_seq_len = max_seq_len

    def _build_sequences(
        self,
        examples: list[dict[str, Any]],
        response_key: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build padded sequences, response masks and attention masks."""
        sequences = []
        response_masks = []

        for example in examples:
            prompt = example["prompt_input_ids"]
            response = example[response_key]

            if not prompt or not response:
                raise ValueError("Prompt and response cannot be empty.")

            if len(prompt) + len(response) > self.max_seq_len:
                raise ValueError(
                    f"Combined sequence exceeds max_seq_len="
                    f"{self.max_seq_len}."
                )

            sequence = prompt + response

            response_mask = (
                [0] * len(prompt) + [1] * len(response)
            )

            sequences.append(sequence)
            response_masks.append(response_mask)

        batch_max_len = max(len(sequence) for sequence in sequences)

        batch_size = len(sequences)

        input_ids = torch.full(
            (batch_size, batch_max_len),
            fill_value=self.pad_token_id,
            dtype=torch.long,
        )

        attention_mask = torch.zeros(
            (batch_size, batch_max_len),
            dtype=torch.long,
        )

        response_mask_tensor = torch.zeros(
            (batch_size, batch_max_len),
            dtype=torch.long,
        )

        for index, (sequence, response_mask) in enumerate(
            zip(sequences, response_masks)
        ):
            length = len(sequence)

            input_ids[index, :length] = torch.tensor(
                sequence,
                dtype=torch.long,
            )

            attention_mask[index, :length] = 1

            response_mask_tensor[index, :length] = torch.tensor(
                response_mask,
                dtype=torch.long,
            )

        return input_ids, attention_mask, response_mask_tensor

    def __call__(
        self,
        examples: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Collate preference examples into a DPO batch."""
        if not isinstance(examples, list) or not examples:
            raise ValueError("Batch must be a non-empty list.")

        for example in examples:
            if not isinstance(example, dict):
                raise TypeError("Every batch example must be a dictionary.")

            required = {
                "id",
                "prompt_input_ids",
                "chosen_input_ids",
                "rejected_input_ids",
                "metadata",
            }

            if required - set(example):
                raise ValueError("Batch example is missing required fields.")

        (
            chosen_input_ids,
            chosen_attention_mask,
            chosen_response_mask,
        ) = self._build_sequences(
            examples,
            response_key="chosen_input_ids",
        )

        (
            rejected_input_ids,
            rejected_attention_mask,
            rejected_response_mask,
        ) = self._build_sequences(
            examples,
            response_key="rejected_input_ids",
        )

        return {
            "ids": [example["id"] for example in examples],
            "chosen_input_ids": chosen_input_ids,
            "chosen_attention_mask": chosen_attention_mask,
            "chosen_response_mask": chosen_response_mask,
            "rejected_input_ids": rejected_input_ids,
            "rejected_attention_mask": rejected_attention_mask,
            "rejected_response_mask": rejected_response_mask,
            "metadata": [example["metadata"] for example in examples],
        }
