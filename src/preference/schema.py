"""Canonical schema for preference dataset records."""

from dataclasses import dataclass, field
from typing import Any

@dataclass
class PreferenceRecord:
    """Represent one chosen-versus-rejected preference example.

    Attributes:
        id: Unique identifier for the preference example.
        prompt: User prompt shared by both responses.
        chosen: Preferred assistant response.
        rejected: Less-preferred assistant response.
        metadata: Optional dataset provenance and annotation information.
    """

    id :str
    prompt : str
    chosen : str
    rejected : str
    metadata : dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the preference record after initialization."""

        required_fields = {
            "id": self.id,
            "prompt" : self.prompt,
            "chosen" : self.chosen,
            "rejected": self.rejected
        }
        for field_name, value in required_fields.items():
            if not isinstance(value, str):
                    raise TypeError(
                        f"'{field_name}' must be a string."
                    )

            if not value.strip():
                raise ValueError(
                    f"'{field_name}' cannot be empty."
                )

        if not isinstance(self.metadata, dict):
            raise TypeError(
                "'metadata' must be a dictionary."
            )

        if not all(
            isinstance(key, str)
            for key in self.metadata
        ):
            raise TypeError(
                "All metadata keys must be strings."
            )

    @classmethod
    def from_dict(
         cls, record: dict[str, Any]
    )-> "PreferenceRecord":
        """Create a preference record from a dictionary.

        Args:
            record: Dictionary containing preference fields.

        Returns:
            Validated PreferenceRecord instance.

        Raises:
            TypeError: If the input is not a dictionary.
            ValueError: If required fields are missing.
        """

        if not isinstance(record, dict):
            raise TypeError(
                "Preference record must be a dictionary."
            )

        required_fields = {
            "id",
            "prompt",
            "chosen",
            "rejected",
        }

        missing_fields = required_fields - set(record.keys())

        if missing_fields:
            raise ValueError(
                f"Missing required preference fields: "
                f"{sorted(missing_fields)}"
            )

        return cls(
            id=record["id"],
            prompt=record["prompt"],
            chosen=record["chosen"],
            rejected=record["rejected"],
            metadata=record.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the preference record into a JSON-compatible dictionary.

        Returns:
            Dictionary containing all preference fields.
        """

        return {
            "id": self.id,
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "metadata": self.metadata.copy(),
        }         