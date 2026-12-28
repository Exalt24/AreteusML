"""How the served model copes with messages typed the way people really type them.

Scores the official test file as it is, with one and two typos per message, and in all capitals
with and without the rule the API applies, and says what marking unsure answers for review catches.
Writes results/robustness.json.

    uv run python -m ml.training.robustness
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from backend.app.api.routes.predict import CONFIDENCE_THRESHOLD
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


def answers(model_data: dict, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The intent the model picks for each message, and how sure it is."""
    session, tokenizer = model_data["session"], model_data["tokenizer"]
    wanted = {i.name for i in session.get_inputs()}
    picked, sure = [], []
    for text in texts:
        inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=512)
        feed = {k: v.astype(np.int64) for k, v in inputs.items() if k in wanted}
        logits = session.run(None, feed)[0][0]
        shares = np.exp(logits - logits.max())
        picked.append(int(np.argmax(logits)))
        sure.append(float(shares.max() / shares.sum()))
    return np.array(picked), np.array(sure)


def review_line(picked: np.ndarray, sure: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """What marking every answer under the threshold does: how many are marked and what is left."""
    marked, wrong = sure < threshold, picked != labels
    return {
        "threshold": threshold,
        "share_marked": round(float(marked.mean()), 4),
        "accuracy_unmarked": round(float((~wrong)[~marked].mean()), 4),
        "errors_marked": round(float(marked[wrong].mean()), 4),
    }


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
        picked, sure = answers(model_data, messages)
        results["accuracy"][name] = round(float((picked == labels).mean()), 4)
        if name == "as_written":
            results["review_line"] = review_line(picked, sure, labels, CONFIDENCE_THRESHOLD)
        logger.info(f"{name}: {results['accuracy'][name]:.4f}")
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
