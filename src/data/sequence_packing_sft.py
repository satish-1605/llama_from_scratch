
"""Conversation-aware sequence packing for SFT."""

from typing import Any, Sequence

from loguru import logger


IGNORE_INDEX = -100


def pack_sft_examples(
    examples: Sequence[dict[str, Any]],
    max_seq_len: int,
    pad_token_id: int,
) -> list[dict[str, list[int]]]:
    """Pack complete SFT conversations into fixed-length sequences.

    Conversations are never split across packed sequences.
    Each conversation receives an independent segment ID and
    position IDs restart from zero.

    Args:
        examples:
            Tokenized examples containing input_ids and labels.
        max_seq_len:
            Maximum packed sequence length.
        pad_token_id:
            Token ID used for padding.

    Returns:
        List of packed examples containing input_ids, labels,
        segment_ids and position_ids.

    Raises:
        TypeError: If inputs have invalid types.
        ValueError: If dimensions or sequence lengths are invalid.
    """

    if not isinstance(examples, (list, tuple)):
        raise TypeError("examples must be a list or tuple.")

    if not examples:
        raise ValueError("examples cannot be empty.")

    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int):
        raise TypeError("max_seq_len must be an integer.")

    if max_seq_len < 1:
        raise ValueError("max_seq_len must be positive.")

    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
        raise TypeError("pad_token_id must be an integer.")

    packed_examples = []

    current_ids = []
    current_labels = []
    current_segments = []
    current_positions = []

    segment_id = 0

    def finalize_pack() -> None:
        """Pad and append the current packed sequence."""

        nonlocal current_ids
        nonlocal current_labels
        nonlocal current_segments
        nonlocal current_positions

        if not current_ids:
            return

        padding_length = max_seq_len - len(current_ids)

        current_ids.extend([pad_token_id] * padding_length)
        current_labels.extend([IGNORE_INDEX] * padding_length)
        current_segments.extend([-1] * padding_length)
        current_positions.extend([0] * padding_length)

        packed_examples.append(
            {
                "input_ids": current_ids,
                "labels": current_labels,
                "segment_ids": current_segments,
                "position_ids": current_positions,
            }
        )

        current_ids = []
        current_labels = []
        current_segments = []
        current_positions = []

    for index, example in enumerate(examples):

        if not isinstance(example, dict):
            raise TypeError(
                f"Example {index} must be a dictionary."
            )

        if "input_ids" not in example or "labels" not in example:
            raise ValueError(
                f"Example {index} must contain input_ids and labels."
            )

        input_ids = example["input_ids"]
        labels = example["labels"]

        if not isinstance(input_ids, (list, tuple)):
            raise TypeError(
                f"Example {index}: input_ids must be a list or tuple."
            )

        if not isinstance(labels, (list, tuple)):
            raise TypeError(
                f"Example {index}: labels must be a list or tuple."
            )

        if len(input_ids) != len(labels):
            raise ValueError(
                f"Example {index}: input_ids and labels "
                "must have equal lengths."
            )

        if not input_ids:
            raise ValueError(
                f"Example {index}: conversation cannot be empty."
            )

        if len(input_ids) > max_seq_len:
            raise ValueError(
                f"Example {index} has {len(input_ids)} tokens, "
                f"exceeding max_seq_len={max_seq_len}. "
                "Conversation truncation is not supported."
            )

        if len(current_ids) + len(input_ids) > max_seq_len:
            finalize_pack()
            segment_id = 0

        current_ids.extend(input_ids)
        current_labels.extend(labels)

        current_segments.extend(
            [segment_id] * len(input_ids)
        )

        current_positions.extend(
            range(len(input_ids))
        )

        segment_id += 1

    finalize_pack()

    logger.info(
        "SFT sequence packing completed | "
        "Conversations={} | Packed Sequences={} | Max Length={}",
        len(examples),
        len(packed_examples),
        max_seq_len,
    )

    return packed_examples
