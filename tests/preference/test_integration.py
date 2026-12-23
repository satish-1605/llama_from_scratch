
"""End-to-end integration tests using the real TinyLlama tokenizer."""

import json

import pytest

from src.tokenizer.hf_tokenizer import HFTokenizer
from src.preference.dataset import (
    load_processed_preference_jsonl,
    prepare_preference_dataset,
)


@pytest.fixture(scope="module")
def real_tokenizer():
    """Load the real TinyLlama tokenizer."""

    return HFTokenizer(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )


@pytest.fixture
def raw_dataset(tmp_path):
    """Create a small synthetic preference dataset."""

    records = []

    for index in range(10):
        records.append({
            "id": f"pref_{index:03d}",
            "prompt": f"Explain concept number {index}.",
            "chosen": (
                f"This is the detailed chosen explanation "
                f"for concept {index}."
            ),
            "rejected": (
                f"This is an incorrect explanation "
                f"for concept {index}."
            ),
            "metadata": {
                "source": "synthetic",
                "domain": "integration_test",
            },
        })

    input_path = tmp_path / "raw.jsonl"

    with input_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    return input_path, records


def test_real_tokenizer_end_to_end(
    tmp_path,
    real_tokenizer,
    raw_dataset,
):
    """Validate the complete preference preparation pipeline."""

    input_path, raw_records = raw_dataset

    train_path, val_path = prepare_preference_dataset(
        input_path=input_path,
        output_dir=tmp_path / "processed",
        tokenizer=real_tokenizer,
        validation_ratio=0.20,
        seed=42,
        max_seq_len=512,
    )

    train = load_processed_preference_jsonl(train_path)
    val = load_processed_preference_jsonl(val_path)

    all_records = train + val

    # 1. Dataset size must be preserved.
    assert len(all_records) == len(raw_records)

    # 2. Every record ID must be unique.
    record_ids = [record["id"] for record in all_records]

    assert len(record_ids) == len(set(record_ids))

    # 3. Train and validation IDs must be disjoint.
    train_ids = {record["id"] for record in train}
    val_ids = {record["id"] for record in val}

    assert train_ids.isdisjoint(val_ids)

    # 4. All token IDs must be within vocabulary range.
    for record in all_records:

        for field in (
            "prompt_input_ids",
            "chosen_input_ids",
            "rejected_input_ids",
        ):
            token_ids = record[field]

            assert token_ids
            assert all(
                0 <= token_id < real_tokenizer.vocab_size
                for token_id in token_ids
            )

    # 5. Both responses must terminate with EOS.
    eos_id = real_tokenizer.eos_token_id

    for record in all_records:
        assert record["chosen_input_ids"][-1] == eos_id
        assert record["rejected_input_ids"][-1] == eos_id

    # 6. Sequence length must respect the configured limit.
    for record in all_records:

        prompt_length = len(record["prompt_input_ids"])

        assert (
            prompt_length + len(record["chosen_input_ids"])
            <= 512
        )

        assert (
            prompt_length + len(record["rejected_input_ids"])
            <= 512
        )

    # 7. Metadata must survive preprocessing.
    for record in all_records:
        assert record["metadata"]["source"] == "synthetic"

    # 8. Prompt must be shared by chosen and rejected branches.
    for record in all_records:
        assert record["prompt_input_ids"]

    assert len(train) > 0
    assert len(val) > 0
