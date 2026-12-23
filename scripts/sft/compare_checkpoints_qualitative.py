"""Compare pretrained and SFT models using instruction prompts."""

import json
from pathlib import Path

import torch
from loguru import logger

from configs.model_config import ModelConfig
from src.models.llama import Llamma
from src.tokenizer.hf_tokenizer import HFTokenizer
from src.data.chat_template import format_chat_for_generation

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

OUTPUT_PATH = Path(
    "artifacts/evaluation/sft/generation_comparison.json"
)

MAX_NEW_TOKENS = 100

EVALUATION_PROMPTS = [
    "Explain what machine learning is in simple terms.",
    "What are the main differences between Python lists and tuples?",
    "Give me three practical ways to improve productivity while working.",
    "Write a Python function to check whether a number is prime.",
    "Explain why regular exercise is important for health.",
]


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> Llamma:
    """Initialize a model and load its checkpoint weights."""

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = Llamma(config=ModelConfig())

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"model_state_dict missing in {checkpoint_path}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    logger.success(
        "Model loaded | Checkpoint={} | Step={}",
        checkpoint_path,
        checkpoint.get("global_step", "unknown"),
    )

    return model


@torch.inference_mode()
def generate_response(
    model: Llamma,
    tokenizer: HFTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> str:
    """Generate a response using greedy decoding and KV caching."""

    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    formatted_prompt = format_chat_for_generation(
        messages=messages,
        tokenizer=tokenizer,
    )

    prompt_ids = tokenizer.encode(
        formatted_prompt,
        add_special_tokens=False,
    )

    if not prompt_ids:
        raise ValueError("Prompt tokenization produced no tokens.")

    if len(prompt_ids) >= model.max_seq_len:
        raise ValueError(
            f"Prompt length {len(prompt_ids)} must be smaller "
            f"than model context length {model.max_seq_len}."
        )

    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )

    generated_ids = []

    logits, past_key_values = model(
        input_ids,
        use_cache=True,
    )

    for _ in range(max_new_tokens):

        next_token = torch.argmax(
            logits[:, -1, :],
            dim=-1,
        )

        token_id = next_token.item()
        generated_ids.append(token_id)

        if token_id == tokenizer.eos_token_id:
            break

        if len(prompt_ids) + len(generated_ids) >= model.max_seq_len:
            break

        logits, past_key_values = model(
            next_token.unsqueeze(1),
            past_key_values=past_key_values,
            use_cache=True,
        )

    return tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()



def main() -> None:
    """Run generation comparison for pretrained and SFT checkpoints."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("Evaluation device: {}", device)

    tokenizer = HFTokenizer(
        model_name=TOKENIZER_NAME,
        expected_vocab_size=32000,
    )

    # Load all three checkpoints.
    models = {
        name: load_model(path, device)
        for name, path in CHECKPOINTS.items()
    }

    results = []

    # Evaluate every prompt against every checkpoint.
    for index, prompt in enumerate(EVALUATION_PROMPTS, start=1):

        logger.info(
            "Evaluating prompt {}/{}",
            index,
            len(EVALUATION_PROMPTS),
        )

        result = {
            "prompt": prompt,
            "responses": {},
        }

        for model_name, model in models.items():

            response = generate_response(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                device=device,
            )

            result["responses"][model_name] = response

            logger.info(
                "{} response: {}",
                model_name,
                response,
            )

        results.append(result)

    # Save generation comparison results.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.success(
        "Generation comparison completed | "
        "Prompts={} | Checkpoints={} | Output={}",
        len(results),
        len(models),
        OUTPUT_PATH,
    )

    # Release model memory.
    del models

    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
