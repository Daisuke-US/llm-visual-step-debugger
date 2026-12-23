"""Builds a small byte-level BPE tokenizer with the same pieces as SmolLM2's (Digits + ByteLevel pre-tokenizers,
<|endoftext|> as special token 0) and writes it with expected ids to tests/data/tiny-tokenizer.json.
The TypeScript tokenizer (src/engine/bpe.ts) must give the same ids: npm test checks it without any download.

Usage: pip install tokenizers && python scripts/tokenizer_fixture.py
"""
import json, os
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

CASES = [
    "The cat sat on the mat. It was",
    "Once upon a time, there was a",
    "In 2024, 1,234 people paid $56.78 each.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
    "  two spaces, tabs\there, and a newline\n\nend",
    "Unicode: café, naïve, 日本語のテキスト, emoji 🙂, ½ ²",
    "<|endoftext|>Hello again<|endoftext|>",
    "I'm sure they'll say we've done it'S fine",
    "zebra quixotic jumps 999 lazy foxes!!",
]
corpus = CASES[:-1] * 20 + [
    "The quick brown fox jumps over the lazy dog. " * 10,
    "Hello world, this is a test of the tokenizer with numbers 0123456789 and symbols !@#$%^&*().",
    "the theater, their thesis; there they then thought.",
]

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)])
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(corpus, trainer)

out = os.path.join(os.path.dirname(__file__), "..", "tests", "data", "tiny-tokenizer.json")
data = json.loads(tok.to_str())
data["test_cases"] = [{"text": t, "ids": tok.encode(t).ids} for t in CASES]
with open(out, "w") as f:
    json.dump(data, f, ensure_ascii=False)
print("wrote", out, "vocab", tok.get_vocab_size())
