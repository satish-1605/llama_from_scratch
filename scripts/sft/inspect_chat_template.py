
"""Inspect TinyLlama native chat template and tokenization behavior."""

from loguru import logger

from src.tokenizer.hf_tokenizer import HFTokenizer


TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def main() -> None:
    """Inspect chat template, serialization, and tokenization outputs."""

    tokenizer = HFTokenizer(TOKENIZER_NAME)
    hf_tokenizer = tokenizer.tokenizer

    logger.info("=" * 70)
    logger.info("TOKENIZER INFORMATION")
    logger.info("=" * 70)

    logger.info("Tokenizer: {}", TOKENIZER_NAME)
    logger.info("Vocabulary size: {}", tokenizer.vocab_size)

    logger.info(
        "BOS: {} | ID: {}",
        tokenizer.bos_token,
        tokenizer.bos_token_id,
    )

    logger.info(
        "EOS: {} | ID: {}",
        tokenizer.eos_token,
        tokenizer.eos_token_id,
    )

    logger.info("Native chat template:")
    logger.info("\n{}", hf_tokenizer.chat_template)

    messages = [
        {
            "role": "user",
            "content": "What is Python?",
        },
        {
            "role": "assistant",
            "content": "Python is a programming language.",
        },
    ]

    logger.info("=" * 70)
    logger.info("CHAT TEMPLATE SERIALIZATION")
    logger.info("=" * 70)

    formatted_text = hf_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    logger.info("Formatted text:\n{}", formatted_text)
    logger.info("Formatted text type: {}", type(formatted_text))
    logger.info("Formatted text length: {}", len(formatted_text))

    logger.info("=" * 70)
    logger.info("APPLY CHAT TEMPLATE - TOKENIZE TRUE")
    logger.info("=" * 70)

    tokenized_output = hf_tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    logger.info("Output type: {}", type(tokenized_output))
    logger.info("Output representation: {}", repr(tokenized_output)[:1500])

    logger.info(
        "Output length: {}",
        len(tokenized_output),
    )

    if len(tokenized_output) > 0:

        logger.info(
            "First element type: {}",
            type(tokenized_output[0]),
        )

        logger.info(
            "First element representation: {}",
            repr(tokenized_output[0])[:1000],
        )

        # Inspect nested Encoding objects, if returned.
        if hasattr(tokenized_output[0], "ids"):
            logger.info(
                "Nested encoding token IDs: {}",
                tokenized_output[0].ids[:30],
            )

            logger.info(
                "Nested encoding token count: {}",
                len(tokenized_output[0].ids),
            )

    logger.info("=" * 70)
    logger.info("DIRECT TOKENIZER ENCODING")
    logger.info("=" * 70)

    direct_token_ids = hf_tokenizer.encode(
        formatted_text,
        add_special_tokens=False,
    )

    logger.info("Direct encoding type: {}", type(direct_token_ids))
    logger.info("Direct token count: {}", len(direct_token_ids))
    logger.info("First 30 token IDs: {}", direct_token_ids[:30])

    logger.info(
        "Decoded direct tokens:\n{}",
        hf_tokenizer.decode(
            direct_token_ids,
            skip_special_tokens=False,
        ),
    )

    logger.info("=" * 70)
    logger.info("GENERATION PROMPT INSPECTION")
    logger.info("=" * 70)

    generation_text = hf_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    logger.info("Generation prompt:\n{}", generation_text)

    logger.info(
        "Generation prompt ends with assistant marker: {}",
        generation_text.rstrip().endswith("<|assistant|>"),
    )

    logger.success("Chat template inspection completed.")


if __name__ == "__main__":
    main()
