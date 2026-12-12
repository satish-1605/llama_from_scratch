
"""Autoregressive generation package."""

from src.generation.decoding import (
    apply_temperature,
    apply_top_k,
    apply_top_p,
    sample_next_token,
)

from src.generation.generate import generate

from src.generation.metrics import benchmark_generation

__all__ = [
    "apply_temperature",
    "apply_top_k",
    "apply_top_p",
    "sample_next_token",
    "generate",
    "benchmark_generation",
]
