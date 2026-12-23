
"""Compare pretrained, best SFT, and final SFT checkpoints."""

import json
from pathlib import Path

import torch
from loguru import logger
from torch.utils.data import DataLoader

from configs.model_config import ModelConfig
from configs.sft_config import SFTDataConfig
from scripts.sft.sft_train import (
    build_sft_datasets,
    create_sft_collator,
)
from src.evaluation.sft_checkpoint_comparison import (
    compare_checkpoints,
)
from src.tokenizer.hf_tokenizer import HFTokenizer


TOKENIZER_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

CHECKPOINTS = {
    "baseline": Path(
        "artifacts/checkpoints/base_model/best.pt"
    ),
    "best_sft": Path(
        "artifacts/checkpoints/sft/best.pt"
    ),
    "final_sft": Path(
        "artifacts/checkpoints/sft/latest.pt"
    ),
}

OUTPUT_DIR = Path("artifacts/evaluation/sft")
BATCH_SIZE = 4


def save_json(data: dict, output_path: Path) -> None:
    """Save evaluation results as formatted JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("Evaluation results saved: {}", output_path)


def main() -> None:
    """Run quantitative comparison for all configured checkpoints."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("Task 27 evaluation device: {}", device)

    missing_checkpoints = [
        str(path)
        for path in CHECKPOINTS.values()
        if not path.is_file()
    ]

    if missing_checkpoints:
        raise FileNotFoundError(
            "The following checkpoints are missing:\n"
            + "\n".join(missing_checkpoints)
        )

    model_config = ModelConfig()

    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=model_config.vocab_size,
    )

    data_config = SFTDataConfig()

    _, val_dataset = build_sft_datasets(
        data_config=data_config,
        tokenizer=tokenizer,
        max_seq_len=model_config.max_seq_len,
    )

    pad_token_id = tokenizer.tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=create_sft_collator(
            pad_token_id=pad_token_id
        ),
    )

    logger.info(
        "Validation dataset ready | Examples={} | Batches={}",
        len(val_dataset),
        len(val_loader),
    )

    results = compare_checkpoints(
        checkpoints=CHECKPOINTS,
        val_loader=val_loader,
        device=device,
        model_config=model_config,
    )

    save_json(
        results,
        OUTPUT_DIR / "generation_comparison.json",
    )

    for checkpoint_name, metrics in results.items():
        save_json(
            metrics,
            OUTPUT_DIR / f"{checkpoint_name}_metrics.json",
        )

    logger.success(
        "Task 27 checkpoint comparison completed | "
        "Checkpoints={} | Output={}",
        len(results),
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()
