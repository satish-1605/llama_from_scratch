
"""Configuration for fair LLM model evaluation."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvaluationConfig:
    """Shared configuration for Base vs fine-tuned model evaluation."""

    # Model checkpoints
    base_checkpoint: Path = field(
        default_factory=lambda: Path(
            "artifacts/checkpoints/base_model/best.pt"
        )
    )

    lora_adapter_dir: Path = field(
        default_factory=lambda: Path(
            "artifacts/chekpoint/lora"
        )
    )

    # Evaluation dataset
    benchmark_dataset: Path = field(
        default_factory=lambda: Path(
            "artifacts/evaluation/datasets/benchmark.jsonl"
        )
    )

    # Evaluation output
    output_dir: Path = field(
        default_factory=lambda: Path(
            "artifacts/evaluation/results/base_vs_lora"
        )
    )

    # Generation configuration
    max_new_tokens: int = 100
    do_sample: bool = False
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None

    # Reproducibility
    seed: int = 42

    # Execution configuration
    device: str | None = None
    attention_backend: str = "sdpa"
    batch_size: int = 1

    def __post_init__(self) -> None:
        """Validate evaluation configuration."""
        if not isinstance(self.do_sample, bool):
            raise TypeError("do_sample must be a boolean.")

        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer.")

        if not isinstance(self.max_new_tokens, int):
            raise TypeError("max_new_tokens must be an integer.")

        if self.max_new_tokens <= 0:
            raise ValueError(
                "max_new_tokens must be positive."
            )

        if self.temperature <= 0:
            raise ValueError(
                "temperature must be positive."
            )

        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive.")

        if (
            self.top_p is not None
            and not 0.0 < self.top_p <= 1.0
        ):
            raise ValueError("top_p must be in (0, 1].")

        if self.seed < 0:
            raise ValueError("seed cannot be negative.")

        if self.batch_size != 1:
            raise ValueError(
                "Current evaluation implementation requires "
                "batch_size=1 for per-sample generation."
            )

        if self.attention_backend not in (
            "sdpa",
            "triton_flash",
        ):
            raise ValueError(
                "Unsupported attention backend."
            )

        if self.do_sample:
            raise ValueError(
                "This evaluation uses greedy decoding. "
                "do_sample must be False."
            )
