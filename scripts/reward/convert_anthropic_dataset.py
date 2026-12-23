
"""Convert Anthropic HH-RLHF into project-compatible preference JSONL."""

import json
from pathlib import Path

from datasets import load_dataset
from loguru import logger


DATASET_NAME = "Anthropic/hh-rlhf"

SUBSETS = ("helpful-base", "harmless-base")

OUTPUT_DIR = Path("artifacts/preference/raw")
OUTPUT_PATH = OUTPUT_DIR / "preference_raw.jsonl"


def extract_preference_pair(
    chosen: str,
    rejected: str,
) -> tuple[str, str, str] | None:
    """Extract the shared conversation prompt and two responses."""

    if not isinstance(chosen, str) or not isinstance(rejected, str):
        return None

    if not chosen.strip() or not rejected.strip():
        return None

    if chosen == rejected:
        return None

    # Identify the longest character-level common prefix.
    common_length = 0

    for left, right in zip(chosen, rejected):
        if left != right:
            break
        common_length += 1

    common_prefix = chosen[:common_length]

    # Anthropic conversations use explicit speaker boundaries.
    assistant_marker = "\n\nAssistant:"
    marker_position = common_prefix.rfind(assistant_marker)

    if marker_position == -1:
        return None

    # Prompt ends immediately after the final shared Assistant marker.
    prompt_end = marker_position + len(assistant_marker)

    prompt = chosen[:marker_position].strip()

    chosen_response = chosen[prompt_end:].strip()
    rejected_response = rejected[prompt_end:].strip()

    if not prompt or not chosen_response or not rejected_response:
        return None

    # Reject malformed records without a valid assistant response.
    if chosen_response == rejected_response:
        return None

    # Avoid accidentally extracting an incomplete conversation.
    if "\n\nHuman:" in chosen_response[:20]:
        return None

    if "\n\nHuman:" in rejected_response[:20]:
        return None

    return prompt, chosen_response, rejected_response


def main() -> None:
    """Convert both Anthropic training subsets into raw JSONL."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total = 0
    skipped = 0
    seen_pairs = set()

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:

        for subset in SUBSETS:

            logger.info("Loading subset: {}", subset)

            dataset = load_dataset(
                DATASET_NAME,
                data_dir=subset,
                split="train",
            )

            logger.info(
                "Processing {} examples from {}",
                len(dataset),
                subset,
            )

            for index, example in enumerate(dataset):

                extracted = extract_preference_pair(
                    chosen=example["chosen"],
                    rejected=example["rejected"],
                )

                if extracted is None:
                    skipped += 1
                    continue

                prompt, chosen, rejected = extracted

                # Remove exact duplicate preference pairs.
                pair_key = (
                    prompt,
                    chosen,
                    rejected,
                )

                if pair_key in seen_pairs:
                    skipped += 1
                    continue

                seen_pairs.add(pair_key)

                record = {
                    "id": f"anthropic_{subset}_{index}",
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "metadata": {
                        "source": "anthropic_hh_rlhf",
                        "subset": subset,
                        "original_split": "train",
                    },
                }

                output_file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    ) + "\n"
                )

                total += 1

            logger.info(
                "Completed subset: {}",
                subset,
            )

    logger.success(
        "Conversion complete | Valid={} | Skipped={} | Output={}",
        total,
        skipped,
        OUTPUT_PATH,
    )


if __name__ == "__main__":
    main()
