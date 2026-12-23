
import json
from pathlib import Path
from datasets import Dataset

# Update this path to your actual Arrow file
arrow_path = Path(
    "artifacts/processed/sft/train/data-00000-of-00001.arrow"
)

dataset = Dataset.from_file(str(arrow_path))

print("Dataset size:", len(dataset))
print("Columns:", dataset.column_names)

# Inspect first 30 examples
output_path = Path("artifacts/evaluation/sft_dataset_sample.jsonl")
output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("w", encoding="utf-8") as file:
    for index in range(min(30, len(dataset))):
        example = dataset[index]

        print(f"\nExample {index + 1}:")
        print(json.dumps(example, indent=2, ensure_ascii=False))

        file.write(
            json.dumps(example, ensure_ascii=False) + "\n"
        )

print("\nExport completed:", output_path)
