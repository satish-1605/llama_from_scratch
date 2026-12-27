from src.evaluation.dataset import (
    load_benchmark_dataset,
    load_language_modeling_dataset,
    load_preference_dataset,
)

base_path = "artifacts/evaluation/datasets"

benchmark = load_benchmark_dataset(
    f"{base_path}/benchmark.jsonl"
)

lm_data = load_language_modeling_dataset(
    f"{base_path}/language_modeling.jsonl"
)

preference = load_preference_dataset(
    f"{base_path}/preference_test.jsonl"
)

print(f"Benchmark samples: {len(benchmark)}")
print(f"Language modeling samples: {len(lm_data)}")
print(f"Preference samples: {len(preference)}")