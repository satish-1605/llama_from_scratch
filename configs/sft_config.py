
"""Configuration for supervised fine-tuning data preparation."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SFTDataConfig:
    """Configuration for loading and preparing SFT datasets.

    Attributes:
        dataset_name: Hugging Face dataset identifier.
        train_split: Name of the training split.
        validation_split: Name of the validation split, if available.
        validation_ratio: Fraction of training data used for validation
            when a separate validation split is unavailable.
        random_seed: Seed used for reproducible shuffling and splitting.
        max_train_samples: Optional maximum number of training examples.
        max_val_samples: Optional maximum number of validation examples.
        output_dir: Directory where processed SFT datasets are stored.
    """

    dataset_name: str | None = None

    train_split: str = "train"
    validation_split: str = "validation"

    validation_ratio: float = 0.10
    random_seed: int = 42

    max_train_samples: int | None = None
    max_val_samples: int | None = None

    output_dir: Path = Path("artifacts/processed/sft")

    def __post_init__(self) -> None:
        """Validate the SFT data configuration."""

        if not 0.0 < self.validation_ratio < 1.0:
            raise ValueError(
                "validation_ratio must be between 0 and 1."
            )

        if self.max_train_samples is not None:
            if self.max_train_samples <= 0:
                raise ValueError(
                    "max_train_samples must be positive."
                )

        if self.max_val_samples is not None:
            if self.max_val_samples <= 0:
                raise ValueError(
                    "max_val_samples must be positive."
                )

        if not self.train_split:
            raise ValueError("train_split cannot be empty.")

        if not self.validation_split:
            raise ValueError("validation_split cannot be empty.")

    @property
    def train_output_dir(self) -> Path:
        """Return the directory for processed training data."""

        return self.output_dir / "train"

    @property
    def val_output_dir(self) -> Path:
        """Return the directory for processed validation data."""

        return self.output_dir / "val"
