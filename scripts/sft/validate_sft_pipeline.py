
"""Validate the complete SFT dataset and chat template pipeline."""

from loguru import logger

from configs.sft_config import SFTDataConfig
from src.data.sft_data import load_processed_sft_dataset
from src.data.chat_template import (
    format_chat,
    tokenize_chat,
)
from src.tokenizer.hf_tokenizer import HFTokenizer


TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def main() -> None:
    """Run end-to-end SFT data pipeline validation."""

    logger.info("Starting SFT pipeline validation.")

    config = SFTDataConfig()

    train_dataset, val_dataset = load_processed_sft_dataset(config)

    tokenizer = HFTokenizer(TOKENIZER_NAME)

    logger.info(
        "Loaded datasets | train={} | validation={}",
        len(train_dataset),
        len(val_dataset),
    )

    for split_name, dataset in (
        ("train", train_dataset),
        ("validation", val_dataset),
    ):

        for index in range(min(10, len(dataset))):

            messages = dataset[index]["messages"]

            formatted_text = format_chat(
                messages=messages,
                tokenizer=tokenizer,
            )

            token_ids = tokenize_chat(
                messages=messages,
                tokenizer=tokenizer,
            )

            assert len(token_ids) > 0
            assert all(isinstance(x, int) for x in token_ids)

            decoded_text = tokenizer.decode(
                token_ids,
                skip_special_tokens=False,
            )

            assert decoded_text == formatted_text

            logger.info(
                "{} example {} | messages={} | tokens={}",
                split_name,
                index,
                len(messages),
                len(token_ids),
            )

    logger.success(
        "End-to-end validation passed."
    )


if __name__ == "__main__":
    main()
