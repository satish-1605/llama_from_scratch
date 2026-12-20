from src.tokenizer.hf_tokenizer import HFTokenizer
from src.data.chat_template import (
    format_chat,
    tokenize_chat,
)

tokenizer = HFTokenizer(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
)

messages = [
    {"role": "user", "content": "What is Python?"},
    {
        "role": "assistant",
        "content": "Python is a programming language.",
    },
]

formatted = format_chat(messages, tokenizer)
token_ids = tokenize_chat(messages, tokenizer)

direct_ids = tokenizer.encode(
    formatted,
    add_special_tokens=False,
)

assert token_ids == direct_ids

print("Formatted conversation:")
print(formatted)

print("Token count:", len(token_ids))
print("Token IDs:", token_ids)
print("Integration test passed!")