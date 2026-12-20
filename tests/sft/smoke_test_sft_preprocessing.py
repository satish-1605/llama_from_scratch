from src.tokenizer.hf_tokenizer import HFTokenizer
from src.data.sft_preprocessing import (
    preprocess_sft_example, 
    IGNORE_INDEX,
)
from src.data.chat_template import format_chat

def main():
    tokenizer = HFTokenizer(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )

    messages = [
        {
            "role": "user",
            "content": "What is Python?",
        },
        {
            "role": "assistant",
            "content": "Python is a programming language.",
        },
    ]

    formatted_text = format_chat(
        messages=messages,
        tokenizer=tokenizer,
    )

    print("\nFormatted chat:")
    print(repr(formatted_text))

    encoded = tokenizer.tokenizer.encode(
        formatted_text,
        add_special_tokens=False,
    )

    print("\nActual token sequence:")

    for i, token_id in enumerate(encoded):
        token = tokenizer.tokenizer.convert_ids_to_tokens(token_id)

        print(
            f"Position: {i:02d} | "
            f"ID: {token_id:6d} | "
            f"Token: {token}"
        )

    result = preprocess_sft_example(
        messages=messages,
        tokenizer=tokenizer,
    )

    input_ids = result["input_ids"]
    labels = result["labels"]

    print("\nInput IDs:")
    print(input_ids)

    print("\nLabels:")
    print(labels)

    print("\nSupervised tokens:")
    supervised_ids = [
        token_id
        for token_id, label in zip(input_ids, labels)
        if label != IGNORE_INDEX
    ]

    print(tokenizer.decode(supervised_ids))

    print("\nIgnored token count:",
          labels.count(IGNORE_INDEX))

    print("Supervised token count:",
          len(supervised_ids))


if __name__ == "__main__":
    main()