
"""Chat serialization and tokenization using the native tokenizer template."""

from typing import Any, Sequence

from loguru import logger


SUPPORTED_ROLES = {"system", "user", "assistant"}


def _get_hf_tokenizer(tokenizer: Any) -> Any:
    """Return the underlying Hugging Face tokenizer.

    Supports both the project's HFTokenizer wrapper and a native
    Hugging Face tokenizer.

    Args:
        tokenizer: HFTokenizer wrapper or Hugging Face tokenizer.

    Returns:
        Underlying Hugging Face tokenizer.

    Raises:
        TypeError: If the tokenizer is invalid.
    """

    hf_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    if not callable(getattr(hf_tokenizer, "apply_chat_template", None)):
        raise TypeError(
            "Tokenizer must provide apply_chat_template()."
        )

    if not callable(getattr(hf_tokenizer, "encode", None)):
        raise TypeError(
            "Tokenizer must provide encode()."
        )

    return hf_tokenizer


def validate_messages(messages: Sequence[dict]) -> None:
    """Validate the structure of a conversation.

    Args:
        messages: Sequence of role/content dictionaries.

    Raises:
        ValueError: If the conversation is empty or malformed.
        TypeError: If messages is not a valid sequence.
    """

    if not isinstance(messages, (list, tuple)):
        raise TypeError("messages must be a list or tuple.")

    if not messages:
        raise ValueError("Conversation cannot be empty.")

    for index, message in enumerate(messages):

        if not isinstance(message, dict):
            raise ValueError(
                f"Message at index {index} must be a dictionary."
            )

        role = message.get("role")
        content = message.get("content")

        if role not in SUPPORTED_ROLES:
            raise ValueError(
                f"Unsupported role at index {index}: {role!r}. "
                f"Supported roles: {sorted(SUPPORTED_ROLES)}"
            )

        if not isinstance(content, str):
            raise ValueError(
                f"Message content at index {index} must be a string."
            )

        if not content.strip():
            raise ValueError(
                f"Message content at index {index} cannot be empty."
            )


def format_chat(
    messages: Sequence[dict],
    tokenizer: Any,
    add_generation_prompt: bool = False,
) -> str:
    """Serialize a conversation using the tokenizer's native template.

    Args:
        messages: Conversation messages.
        tokenizer: HFTokenizer wrapper or Hugging Face tokenizer.
        add_generation_prompt: Whether to append an assistant prompt.

    Returns:
        Serialized conversation string.

    Raises:
        ValueError: If the conversation is malformed.
        TypeError: If tokenizer is invalid.
    """

    validate_messages(messages)

    if not isinstance(add_generation_prompt, bool):
        raise TypeError("add_generation_prompt must be a boolean.")

    if add_generation_prompt and messages[-1]["role"] != "user":
        raise ValueError(
            "Generation prompt requires the last message to have role='user'."
        )

    hf_tokenizer = _get_hf_tokenizer(tokenizer)

    formatted_text = hf_tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )

    if not isinstance(formatted_text, str):
        raise TypeError(
            "apply_chat_template(tokenize=False) must return a string."
        )

    return formatted_text


def format_chat_batch(
    conversations: Sequence[Sequence[dict]],
    tokenizer: Any,
    add_generation_prompt: bool = False,
) -> list[str]:
    """Serialize multiple conversations.

    Args:
        conversations: Collection of conversations.
        tokenizer: HFTokenizer wrapper or Hugging Face tokenizer.
        add_generation_prompt: Whether to append assistant prompts.

    Returns:
        List of serialized conversation strings.
    """

    if not isinstance(conversations, (list, tuple)):
        raise TypeError("conversations must be a list or tuple.")

    if not conversations:
        raise ValueError("conversations cannot be empty.")

    formatted_conversations = []

    for index, messages in enumerate(conversations):

        try:
            formatted_text = format_chat(
                messages=messages,
                tokenizer=tokenizer,
                add_generation_prompt=add_generation_prompt,
            )

            formatted_conversations.append(formatted_text)

        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Invalid conversation at batch index {index}: {error}"
            ) from error

    return formatted_conversations


def tokenize_chat(
    messages: Sequence[dict],
    tokenizer: Any,
    add_generation_prompt: bool = False,
) -> list[int]:
    """Convert a conversation into integer token IDs.

    Serialization is performed using the native chat template.
    Special tokens are not added again because the template already
    contains the required message-ending tokens.

    Args:
        messages: Conversation messages.
        tokenizer: HFTokenizer wrapper or Hugging Face tokenizer.
        add_generation_prompt: Whether to append an assistant prompt.

    Returns:
        Flat list of integer token IDs.
    """

    formatted_text = format_chat(
        messages=messages,
        tokenizer=tokenizer,
        add_generation_prompt=add_generation_prompt,
    )

    hf_tokenizer = _get_hf_tokenizer(tokenizer)

    token_ids = hf_tokenizer.encode(
        formatted_text,
        add_special_tokens=False,
    )

    if not isinstance(token_ids, list):
        raise TypeError("Tokenizer encode() must return a list.")

    if not all(isinstance(token_id, int) for token_id in token_ids):
        raise TypeError("Token IDs must be integers.")

    if not token_ids:
        raise ValueError("Tokenization produced an empty sequence.")

    return token_ids


def format_chat_for_generation(
    messages: Sequence[dict],
    tokenizer: Any,
) -> str:
    """Format a conversation as an inference generation prompt.

    The final user message is followed by the native assistant marker.

    Args:
        messages: Conversation ending with a user message.
        tokenizer: HFTokenizer wrapper or Hugging Face tokenizer.

    Returns:
        Serialized prompt ready for autoregressive generation.
    """

    return format_chat(
        messages=messages,
        tokenizer=tokenizer,
        add_generation_prompt=True,
    )