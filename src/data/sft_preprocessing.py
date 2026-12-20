
"""Assistant-only loss masking utilities for SFT preprocessing."""

from typing import Any, Sequence

from loguru import logger

from src.data.chat_template import (
    SUPPORTED_ROLES,
    format_chat,
    validate_messages,
)


IGNORE_INDEX = -100


def _get_hf_tokenizer(tokenizer: Any) -> Any:
    """Return and validate the underlying fast HF tokenizer."""

    hf_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    if not callable(getattr(hf_tokenizer, "apply_chat_template", None)):
        raise TypeError(
            "Tokenizer must provide apply_chat_template()."
        )

    if not callable(hf_tokenizer):
        raise TypeError(
            "Tokenizer must be callable for offset mapping."
        )

    if not getattr(hf_tokenizer, "is_fast", False):
        raise ValueError(
            "Assistant-only masking requires a fast tokenizer "
            "with offset mapping support."
        )

    if hf_tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer EOS token ID is missing.")

    if not hf_tokenizer.eos_token:
        raise ValueError("Tokenizer EOS token is missing.")

    return hf_tokenizer


def _validate_message_content(
    messages: Sequence[dict],
    tokenizer: Any,
) -> None:
    """Reject reserved template markers inside message content."""

    forbidden_markers = [
        f"<|{role}|>"
        for role in SUPPORTED_ROLES
    ]

    forbidden_markers.append(tokenizer.eos_token)

    for index, message in enumerate(messages):
        content = message["content"]

        for marker in forbidden_markers:
            if marker in content:
                raise ValueError(
                    f"Message {index} contains reserved template "
                    f"marker {marker!r}."
                )


def _get_message_character_spans(
    formatted_text: str,
    messages: Sequence[dict],
    tokenizer: Any,
) -> list[dict]:
    """
    Identify content and EOS character spans in serialized chat text.

    Supports the verified TinyLlama template:

        <|role|>\\n{content}</s>\\n
    """

    eos_token = tokenizer.eos_token
    cursor = 0
    spans = []

    for index, message in enumerate(messages):
        role = message["role"]
        content = message["content"]

        header = f"<|{role}|>\n"
        suffix = f"{eos_token}\n"

        if not formatted_text.startswith(header, cursor):
            raise ValueError(
                f"Unexpected chat-template header at message {index} "
                f"for role {role!r}."
            )

        content_start = cursor + len(header)
        content_end = content_start + len(content)

        if formatted_text[content_start:content_end] != content:
            raise ValueError(
                f"Chat-template content mismatch at message {index}."
            )

        if not formatted_text.startswith(suffix, content_end):
            raise ValueError(
                f"Expected EOS and trailing newline after "
                f"message {index}."
            )

        eos_start = content_end
        eos_end = eos_start + len(eos_token)

        spans.append(
            {
                "role": role,
                "content_start": content_start,
                "content_end": content_end,
                "eos_start": eos_start,
                "eos_end": eos_end,
            }
        )

        cursor = content_end + len(suffix)

    if cursor != len(formatted_text):
        raise ValueError(
            "Unexpected trailing content in serialized conversation."
        )

    return spans


def create_assistant_only_labels(
    input_ids: list[int],
    offset_mapping: list[tuple[int, int]],
    message_spans: list[dict],
    tokenizer: Any,
) -> list[int]:
    """
    Generate labels supervising assistant response bodies and EOS tokens.

    Character offsets are mapped to token positions using the fast
    tokenizer's offset_mapping. Non-assistant positions receive -100.
    """

    hf_tokenizer = _get_hf_tokenizer(tokenizer)

    if not isinstance(input_ids, list) or not input_ids:
        raise ValueError("input_ids must be a non-empty list.")

    if len(input_ids) != len(offset_mapping):
        raise ValueError(
            "input_ids and offset_mapping lengths must match."
        )

    if not message_spans:
        raise ValueError("message_spans cannot be empty.")

    labels = [IGNORE_INDEX] * len(input_ids)

    eos_positions = [
        index
        for index, token_id in enumerate(input_ids)
        if token_id == hf_tokenizer.eos_token_id
    ]

    if len(eos_positions) != len(message_spans):
        raise ValueError(
            f"Expected {len(message_spans)} EOS tokens, "
            f"found {len(eos_positions)}."
        )

    supervised_messages = 0

    for message_index, span in enumerate(message_spans):

        if span["role"] != "assistant":
            continue

        content_start = span["content_start"]
        content_end = span["content_end"]

        supervised_positions = []

        for token_index, (token_start, token_end) in enumerate(
            offset_mapping
        ):
            # Ignore special tokens with zero-length offsets.
            if token_start == token_end:
                continue

            # Select tokens overlapping the assistant content span.
            overlaps_content = (
                token_start < content_end
                and token_end > content_start
            )

            if overlaps_content:
                supervised_positions.append(token_index)

        if not supervised_positions:
            raise ValueError(
                f"No tokens found for assistant message {message_index}."
            )

        for token_index in supervised_positions:
            labels[token_index] = input_ids[token_index]

        # Supervise the EOS belonging to this message.
        eos_position = eos_positions[message_index]

        labels[eos_position] = input_ids[eos_position]

        supervised_messages += 1

    if supervised_messages == 0:
        raise ValueError(
            "Conversation contains no assistant response."
        )

    valid_tokens = sum(
        label != IGNORE_INDEX for label in labels
    )

    if valid_tokens == 0:
        raise ValueError("No supervised tokens found.")

    logger.debug(
        "Assistant-only masking completed | "
        "Assistant Messages={} | Valid Tokens={} | Total Tokens={}",
        supervised_messages,
        valid_tokens,
        len(input_ids),
    )

    return labels


def preprocess_sft_example(
    messages: Sequence[dict],
    tokenizer: Any,
    max_seq_len: int | None = None,
) -> dict[str, list[int]]:
    """
    Tokenize a conversation and create assistant-only training labels.

    Args:
        messages: Normalized conversation messages.
        tokenizer: HFTokenizer wrapper or native HF tokenizer.
        max_seq_len: Optional maximum sequence length.

    Returns:
        Dictionary containing input_ids and labels.

    Raises:
        ValueError: For malformed conversations or excessive length.
        TypeError: For invalid arguments.
    """

    validate_messages(messages)

    hf_tokenizer = _get_hf_tokenizer(tokenizer)

    if max_seq_len is not None:
        if isinstance(max_seq_len, bool) or not isinstance(
            max_seq_len, int
        ):
            raise TypeError(
                "max_seq_len must be an integer."
            )

        if max_seq_len < 1:
            raise ValueError(
                "max_seq_len must be positive."
            )

    _validate_message_content(
        messages=messages,
        tokenizer=hf_tokenizer,
    )

    formatted_text = format_chat(
        messages=messages,
        tokenizer=tokenizer,
        add_generation_prompt=False,
    )

    # One tokenizer call produces both IDs and character offsets.
    encoded = hf_tokenizer(
        formatted_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    input_ids = encoded["input_ids"]
    offset_mapping = encoded["offset_mapping"]

    if not input_ids:
        raise ValueError(
            "Tokenization produced an empty sequence."
        )

    if len(input_ids) != len(offset_mapping):
        raise ValueError(
            "Tokenizer returned inconsistent token and offset lengths."
        )

    if max_seq_len is not None and len(input_ids) > max_seq_len:
        raise ValueError(
            f"Sequence length {len(input_ids)} exceeds "
            f"max_seq_len={max_seq_len}. "
            "Truncation is disabled."
        )

    message_spans = _get_message_character_spans(
        formatted_text=formatted_text,
        messages=messages,
        tokenizer=hf_tokenizer,
    )

    labels = create_assistant_only_labels(
        input_ids=input_ids,
        offset_mapping=offset_mapping,
        message_spans=message_spans,
        tokenizer=tokenizer,
    )

    logger.info(
        "SFT preprocessing completed | Sequence Length={} | "
        "Supervised Tokens={}",
        len(input_ids),
        sum(label != IGNORE_INDEX for label in labels),
    )

    return {
        "input_ids": input_ids,
        "labels": labels,
    }
