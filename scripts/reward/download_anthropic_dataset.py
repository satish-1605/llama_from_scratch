
"""Download and inspect official Anthropic HH-RLHF subsets."""

from datasets import load_dataset
from loguru import logger


DATASET_NAME = "Anthropic/hh-rlhf"

SUBSETS = [
    "helpful-base",
    "harmless-base",
]


def main() -> None:
    """Download and inspect helpfulness and harmlessness datasets."""

    for subset in SUBSETS:
        logger.info("Loading Anthropic subset: {}", subset)

        dataset = load_dataset(
            DATASET_NAME,
            data_dir=subset,
        )

        logger.info("Subset: {}", subset)
        logger.info("Available splits: {}", list(dataset.keys()))

        for split_name, split_data in dataset.items():
            logger.info(
                "Split={} | Examples={}",
                split_name,
                len(split_data),
            )

            if len(split_data) > 0:
                sample = split_data[0]

                logger.info(
                    "Available columns: {}",
                    list(sample.keys()),
                )

                logger.info(
                    "Chosen sample:\n{}",
                    sample["chosen"][:500],
                )

                logger.info(
                    "Rejected sample:\n{}",
                    sample["rejected"][:500],
                )


if __name__ == "__main__":
    main()
