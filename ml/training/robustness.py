"""How the served model copes with messages typed the way people really type them.

Scores the official test file as it is, with one and two typos per message, and in all capitals
with and without the rule the API applies. Writes results/robustness.json.

    uv run python -m ml.training.robustness
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from backend.app.core.model_loader import get_model
from backend.app.services.inference import as_written

ROOT = Path(__file__).resolve().parents[2]
TEST_FILE = ROOT / "ml" / "data" / "processed" / "test.parquet"
OUTPUT = ROOT / "results" / "robustness.json"


def typo(word: str, rng: random.Random) -> str:
    """Swap, drop or double one letter, leaving the first and last alone."""
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 2)
    kind = rng.choice(("swap", "drop", "double"))
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if kind == "drop":
        return word[:i] + word[i + 1 :]
    return word[: i + 1] + word[i] + word[i + 1 :]


def with_typos(text: str, count: int, rng: random.Random) -> str:
    words = text.split()
    long_enough = [i for i, word in enumerate(words) if len(word) >= 4]
    for i in rng.sample(long_enough, min(count, len(long_enough))):
        words[i] = typo(words[i], rng)
    return " ".join(words)


def accuracy(model_data: dict, texts: list[str], labels: np.ndarray) -> float:
    session, tokenizer = model_data["session"], model_data["tokenizer"]
    wanted = {i.name for i in session.get_inputs()}
    right = 0
    for text, label in zip(texts, labels, strict=True):
        inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=512)
        feed = {k: v.astype(np.int64) for k, v in inputs.items() if k in wanted}
        right += int(np.argmax(session.run(None, feed)[0][0]) == label)
    return round(right / len(texts), 4)


def main() -> None:
    frame = pd.read_parquet(TEST_FILE)
    texts, labels = frame["text"].tolist(), frame["label"].to_numpy()
    model_data = get_model()
    rng = random.Random(42)  # noqa: S311  the same typos on every run
    cases = {
        "as_written": texts,
        "one_typo": [with_typos(t, 1, rng) for t in texts],
        "two_typos": [with_typos(t, 2, rng) for t in texts],
        "all_capitals_unchanged": [t.upper() for t in texts],
        "all_capitals_as_served": [as_written(t.upper()) for t in texts],
    }
    results = {"test_rows": len(texts), "accuracy": {}}
    for name, messages in cases.items():
        results["accuracy"][name] = accuracy(model_data, messages, labels)
        logger.info(f"{name}: {results['accuracy'][name]:.4f}")
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
