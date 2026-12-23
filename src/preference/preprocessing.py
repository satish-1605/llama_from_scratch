
"""Tokenization and preprocessing utilities for preference datasets."""

from typing import Any

from loguru import logger

from src.data.chat_template import format_chat_for_generation
from src.preference.schema import PreferenceRecord


def _get_hf_tokenizer(tokenizer: Any) -> Any:
    """Return the underlying Hugging Face tokenizer."""

    hf_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    if not callable(getattr(hf_tokenizer, "encode", None)):
        raise TypeError("Tokenizer must provide encode().")

    if hf_tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer EOS token ID is missing.")

    return hf_tokenizer


def _validate_max_seq_len(
    max_seq_len: int | None,
) -> None:
    """Validate the optional maximum sequence length."""

    if max_seq_len is None:
        return

    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int):
        raise TypeError("max_seq_len must be an integer.")

    if max_seq_len < 2:
        raise ValueError("max_seq_len must be at least 2.")


def _encode_response(
    response: str,
    tokenizer: Any,
    max_tokens: int | None = None,
) -> list[int]:
    """Encode an assistant response and append exactly one EOS token.

    Args:
        response: Assistant response text.
        tokenizer: Hugging Face tokenizer or wrapper.
        max_tokens: Maximum number of response tokens including EOS.

    Returns:
        Response token IDs ending with EOS.

    Raises:
        ValueError: If the response produces no tokens.
    """

    hf_tokenizer = _get_hf_tokenizer(tokenizer)

    token_ids = hf_tokenizer.encode(
        response,
        add_special_tokens=False,
    )

    if not isinstance(token_ids, list):
        raise TypeError("Tokenizer encode() must return a list.")

    if not token_ids:
        raise ValueError(
            "Response tokenization produced an empty sequence."
        )

    if not all(
        isinstance(token_id, int) and not isinstance(token_id, bool)
        for token_id in token_ids
    ):
        raise TypeError("Response token IDs must be integers.")

    eos_token_id = hf_tokenizer.eos_token_id

    # Avoid adding duplicate EOS tokens.
    if token_ids[-1] == eos_token_id:
        token_ids = token_ids[:-1]

    if not token_ids:
        raise ValueError(
            "Response must contain at least one non-EOS token."
        )

    if max_tokens is not None:
        if max_tokens < 2:
            raise ValueError(
                "At least one response token and one EOS token "
                "must fit within the sequence budget."
            )

        token_ids = token_ids[:max_tokens - 1]

    token_ids.append(eos_token_id)

    return token_ids


def preprocess_preference_record(
    record: PreferenceRecord,
    tokenizer: Any,
    max_seq_len: int | None = None,
) -> dict[str, Any]:
    """Tokenize a preference record into prompt and response sequences.

    The prompt is serialized using the existing native chat template.
    Chosen and rejected responses are independently tokenized and
    terminated with EOS.

    When max_seq_len is provided, both responses are truncated to fit
    the remaining sequence budget after the prompt. The prompt itself
    is never truncated.

    Args:
        record: Validated preference record.
        tokenizer: HFTokenizer wrapper or native HF tokenizer.
        max_seq_len: Optional maximum combined sequence length.

    Returns:
        Dictionary containing:
            - id
            - prompt_input_ids
            - chosen_input_ids
            - rejected_input_ids
            - metadata

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If the prompt or responses are invalid, or the
            prompt leaves insufficient response capacity.
    """

    if not isinstance(record, PreferenceRecord):
        raise TypeError(
            "record must be a PreferenceRecord instance."
        )

    _validate_max_seq_len(max_seq_len)

    hf_tokenizer = _get_hf_tokenizer(tokenizer)

    # Serialize the user prompt with an assistant generation prefix.
    prompt_messages = [
        {
            "role": "user",
            "content": record.prompt,
        }
    ]

    formatted_prompt = format_chat_for_generation(
        messages=prompt_messages,
        tokenizer=tokenizer,
    )

    prompt_input_ids = hf_tokenizer.encode(
        formatted_prompt,
        add_special_tokens=False,
    )

    if not isinstance(prompt_input_ids, list) or not prompt_input_ids:
        raise ValueError(
            "Prompt tokenization produced an empty sequence."
        )

    if not all(
        isinstance(token_id, int) and not isinstance(token_id, bool)
        for token_id in prompt_input_ids
    ):
        raise TypeError("Prompt token IDs must be integers.")

    
    remaining_tokens = None

    if max_seq_len is not None:
        # Reserve enough space for a meaningful response.
        min_response_tokens = min(64, max_seq_len - 1)

        max_prompt_tokens = (
            max_seq_len - min_response_tokens
        )

        # Preserve the most recent conversation context.
        if len(prompt_input_ids) > max_prompt_tokens:
            logger.warning(
                "Truncating long preference prompt | "
                "id={} | original_tokens={} | retained_tokens={}",
                record.id,
                len(prompt_input_ids),
                max_prompt_tokens,
            )

            prompt_input_ids = prompt_input_ids[-max_prompt_tokens:]

        remaining_tokens = max_seq_len - len(prompt_input_ids)

        if remaining_tokens < 2:
            raise ValueError(
                "Insufficient token budget for preference response."
            )


    chosen_input_ids = _encode_response(
        response=record.chosen,
        tokenizer=hf_tokenizer,
        max_tokens=remaining_tokens,
    )

    rejected_input_ids = _encode_response(
        response=record.rejected,
        tokenizer=hf_tokenizer,
        max_tokens=remaining_tokens,
    )

    result = {
        "id": record.id,
        "prompt_input_ids": prompt_input_ids,
        "chosen_input_ids": chosen_input_ids,
        "rejected_input_ids": rejected_input_ids,
        "metadata": record.metadata.copy(),
    }

    logger.debug(
        "Preference preprocessing completed | id={} | "
        "prompt_tokens={} | chosen_tokens={} | rejected_tokens={}",
        record.id,
        len(prompt_input_ids),
        len(chosen_input_ids),
        len(rejected_input_ids),
    )

    return result


def preprocess_preference_records(
    records: list[PreferenceRecord],
    tokenizer: Any,
    max_seq_len: int | None = None,
) -> list[dict[str, Any]]:
    """Preprocess a collection of preference records.

    Args:
        records: Preference records.
        tokenizer: HFTokenizer wrapper or native HF tokenizer.
        max_seq_len: Optional maximum combined sequence length.

    Returns:
        List of tokenized preference examples.

    Raises:
        TypeError: If records is not a list.
        ValueError: If the collection is empty or an example fails.
    """

    if not isinstance(records, list):
        raise TypeError("records must be a list.")

    if not records:
        raise ValueError(
            "Preference records cannot be empty."
        )

    processed_records = []

    for index, record in enumerate(records):
        try:
            processed = preprocess_preference_record(
                record=record,
                tokenizer=tokenizer,
                max_seq_len=max_seq_len,
            )

            processed_records.append(processed)

        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Failed to preprocess preference record "
                f"at index {index}: {error}"
            ) from error

    logger.success(
        "Preference preprocessing completed | examples={}",
        len(processed_records),
    )

    return processed_records
