
import torch
import torch.nn as nn

from src.generation.metrics import benchmark_generation


class DummyLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.max_seq_len = 16
        self.dummy_parameter = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape

        logits = torch.zeros(
            batch_size,
            seq_len,
            10,
            device=input_ids.device,
        )

        logits[..., 3] = 10.0

        return logits


def test_benchmark_returns_output_and_metrics():
    model = DummyLanguageModel()

    input_ids = torch.tensor([[1, 2]])

    result = benchmark_generation(
        model=model,
        input_ids=input_ids,
        max_new_tokens=3,
    )

    assert "output_ids" in result
    assert "metrics" in result

    assert result["output_ids"].shape == (1, 5)

    metrics = result["metrics"]

    assert metrics["elapsed_seconds"] >= 0
    assert metrics["generated_tokens_per_sequence"] == 3
    assert metrics["total_generated_tokens"] == 3
    assert metrics["tokens_per_second"] > 0
    assert metrics["average_token_latency_ms"] >= 0
