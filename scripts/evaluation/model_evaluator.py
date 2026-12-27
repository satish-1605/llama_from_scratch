
"""Shared generation evaluation runner for LLM comparisons."""

from typing import Callable

import torch
from loguru import logger

from configs.evaluation_config import EvaluationConfig
from configs.model_config import ModelConfig
from src.evaluation.schema import EvaluationSample


def evaluate_model(
    model: torch.nn.Module,
    model_config: ModelConfig,
    samples: list[EvaluationSample],
    tokenizer,
    config: EvaluationConfig,
    generation_fn: Callable,
) -> list[dict]:
    """Evaluate model generation on a benchmark dataset.

    Args:
        model: Base or fine-tuned model.
        model_config: Architecture configuration.
        samples: Validated benchmark samples.
        tokenizer: Hugging Face tokenizer wrapper.
        config: Shared evaluation configuration.
        generation_fn: Existing benchmark_generation function.

    Returns:
        Per-sample generated responses and metrics.
    """

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a PyTorch module.")

    if not isinstance(model_config, ModelConfig):
        raise TypeError("model_config must be a ModelConfig.")

    if not samples:
        raise ValueError("Evaluation samples cannot be empty.")

    if not callable(generation_fn):
        raise TypeError("generation_fn must be callable.")

    model.eval()
    device = next(model.parameters()).device

    results = []

    logger.info(
        "Starting evaluation | Samples={} | Device={} | "
        "Max New Tokens={}",
        len(samples),
        device,
        config.max_new_tokens,
    )

    with torch.inference_mode():

        for index, sample in enumerate(samples, start=1):

            prompt_ids = tokenizer.encode(
                sample.prompt,
                add_special_tokens=False,
            )

            if not prompt_ids:
                raise ValueError(
                    f"Empty tokenized prompt: {sample.sample_id}"
                )

            prompt_length = len(prompt_ids)

            if (
                prompt_length + config.max_new_tokens
                > model_config.max_seq_len
            ):
                raise ValueError(
                    f"Context limit exceeded for {sample.sample_id}. "
                    f"Prompt={prompt_length}, "
                    f"Generation={config.max_new_tokens}, "
                    f"Context={model_config.max_seq_len}."
                )

            input_ids = torch.tensor(
                [prompt_ids],
                dtype=torch.long,
                device=device,
            )

            generation_result = generation_fn(
                model=model,
                input_ids=input_ids,
                max_new_tokens=config.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,
                seed=config.seed,
            )

            output_ids = generation_result["output_ids"]

            if (
                not isinstance(output_ids, torch.Tensor)
                or output_ids.ndim != 2
                or output_ids.shape[0] != 1
                or output_ids.shape[-1] < prompt_length
            ):
                raise RuntimeError(
                    f"Invalid generation output for {sample.sample_id}."
                )

            generated_ids = output_ids[0, prompt_length:]

            generated_text = tokenizer.decode(
                generated_ids.tolist(),
                skip_special_tokens=True,
            )

            results.append({
                "sample_id": sample.sample_id,
                "category": sample.category.value,
                "metric": sample.metric.value,
                "prompt": sample.prompt,
                "reference": sample.reference,
                "generated_text": generated_text,
                "prompt_tokens": prompt_length,
                "generated_tokens": generated_ids.numel(),
                "metrics": generation_result["metrics"],
            })

            logger.info(
                "Evaluation progress {}/{} | ID={} | "
                "Generated Tokens={}",
                index,
                len(samples),
                sample.sample_id,
                generated_ids.numel(),
            )

    logger.success(
        "Evaluation completed | Total Samples={}",
        len(results),
    )

    return results
