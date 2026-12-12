
import pytest
import torch
import torch.nn as nn

from src.generation.generate import generate


class DummyLanguageModel(nn.Module):
    """
    Small deterministic model for generation unit tests.

    It always predicts the same next token.
    """

    def __init__(
        self,
        vocab_size=10,
        max_seq_len=16,
        predicted_token=3,
    ):
        super().__init__()

        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.predicted_token = predicted_token

        self.dummy_parameter = nn.Parameter(
            torch.zeros(1)
        )

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape

        logits = torch.zeros(
            batch_size,
            seq_len,
            self.vocab_size,
            device=input_ids.device,
        )

        logits[..., self.predicted_token] = 10.0

        return logits


class EOSLanguageModel(nn.Module):
    """
    Model that predicts EOS immediately.
    """

    def __init__(
        self,
        vocab_size=10,
        max_seq_len=16,
        eos_token_id=2,
    ):
        super().__init__()

        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id

        self.dummy_parameter = nn.Parameter(
            torch.zeros(1)
        )

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape

        logits = torch.zeros(
            batch_size,
            seq_len,
            self.vocab_size,
            device=input_ids.device,
        )

        logits[..., self.eos_token_id] = 10.0

        return logits


def test_greedy_generation():
    model = DummyLanguageModel(predicted_token=3)

    input_ids = torch.tensor([[1, 2]])

    output = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=3,
        do_sample=False,
    )

    expected = torch.tensor([[1, 2, 3, 3, 3]])

    assert torch.equal(output, expected)


def test_generation_output_shape():
    model = DummyLanguageModel()

    input_ids = torch.tensor([[1, 2], [3, 4]])

    output = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=4,
    )

    assert output.shape == (2, 6)


def test_generation_stops_on_eos():
    model = EOSLanguageModel(eos_token_id=2)

    input_ids = torch.tensor([[1, 4]])

    output = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=5,
        eos_token_id=2,
    )

    assert output.shape == (1, 3)
    assert output[0, -1].item() == 2


def test_generation_restores_training_mode():
    model = DummyLanguageModel()
    model.train()

    input_ids = torch.tensor([[1, 2]])

    generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=2,
    )

    assert model.training is True


def test_generation_keeps_eval_mode_if_originally_eval():
    model = DummyLanguageModel()
    model.eval()

    input_ids = torch.tensor([[1, 2]])

    generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=2,
    )

    assert model.training is False


def test_generation_rejects_context_overflow():
    model = DummyLanguageModel(max_seq_len=5)

    input_ids = torch.tensor([[1, 2, 3]])

    with pytest.raises(ValueError):
        generate(
            model=model,
            input_ids=input_ids,
            max_new_tokens=3,
        )


def test_generation_rejects_invalid_input_shape():
    model = DummyLanguageModel()

    input_ids = torch.tensor([1, 2, 3])

    with pytest.raises(ValueError):
        generate(
            model=model,
            input_ids=input_ids,
            max_new_tokens=2,
        )


def test_zero_new_tokens_returns_prompt():
    model = DummyLanguageModel()

    input_ids = torch.tensor([[1, 2, 3]])

    output = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=0,
    )

    assert torch.equal(output, input_ids)


def test_finished_batch_sequences_are_padded():
    class MixedEOSModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.max_seq_len = 10
            self.dummy_parameter = nn.Parameter(torch.zeros(1))

        def forward(self, input_ids):
            batch_size, seq_len = input_ids.shape

            logits = torch.zeros(
                batch_size,
                seq_len,
                10,
                device=input_ids.device,
            )

            # Sequence 0 predicts EOS; sequence 1 predicts token 4.
            logits[0, :, 2] = 10.0
            logits[1, :, 4] = 10.0

            return logits

    model = MixedEOSModel()

    input_ids = torch.tensor([[1], [1]])

    output = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=3,
        eos_token_id=2,
        pad_token_id=0,
    )

    assert output[0].tolist() == [1, 2, 0, 0]
    assert output[1].tolist() == [1, 4, 4, 4]
