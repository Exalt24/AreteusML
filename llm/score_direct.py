"""Score a model on the test rows by calling the server's generator in this process, in batches, with no HTTP.

    python -m llm.score_direct --base Qwen/Qwen2.5-1.5B-Instruct --adapter out/dpo-control \
        --name dpo-control-supervised-only --out docs/llm/results-dpo-control-supervised-only.json
    python -m llm.score_direct --base Qwen/Qwen2.5-0.5B-Instruct --limit 400 --repetition-penalty 1.0 \
        --name base-0.5b --out out/penalty-off.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sklearn.metrics import f1_score

from llm.data import messages, splits
from llm.serve import load_generator
from ml.training.labels import LABEL_NAMES


def score(generate_batch, texts: list[str], gold: list[int], batch_size: int = 16) -> dict:
    """Accuracy, macro F1 and the answers that are not an intent name, counted as wrong."""
    index = {n: i for i, n in enumerate(LABEL_NAMES)}
    pred: list[int] = []
    for start in range(0, len(texts), batch_size):
        batch = [messages(t) for t in texts[start : start + batch_size]]
        pred += [index.get(answer, -1) for answer, _ in generate_batch(batch, 24)]
    return {
        "rows": len(gold),
        "accuracy": round(sum(p == g for p, g in zip(pred, gold, strict=True)) / len(gold), 4),
        "f1_macro": round(
            float(f1_score(gold, pred, average="macro", labels=list(range(len(LABEL_NAMES))), zero_division=0)), 4
        ),
        "not_an_intent_name": sum(p == -1 for p in pred),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="score a seeded sample of this many test rows")
    ap.add_argument("--repetition-penalty", type=float, default=None, help="replaces the model's own setting")
    a = ap.parse_args()

    _, _, test_df = splits()
    if a.limit:
        test_df = test_df.sample(a.limit, random_state=42)
    generate_batch = load_generator(a.base, a.adapter, repetition_penalty=a.repetition_penalty)
    started = time.perf_counter()
    result = score(generate_batch, list(test_df["text"]), [int(y) for y in test_df["label"]])
    out = {
        "model": a.name,
        **result,
        "wall_seconds": round(time.perf_counter() - started, 1),
        "batch_size": 16,
        **({"repetition_penalty": a.repetition_penalty} if a.repetition_penalty is not None else {}),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
