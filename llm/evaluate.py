"""Score a served model on the Banking77 test split through an OpenAI-compatible chat endpoint (vLLM serves one, and so does `llm/serve.py` on Windows).

Same test rows as the ModernBERT run (stratified 70/15/15, seed 42). The model answers with one intent name; an answer that is not one of the 77 names counts as wrong and is counted
separately, so a model that rambles is visible and not silently dropped. Requests go out from a thread pool so the server batches them, and the wall time gives a requests per second figure.

    python -m llm.evaluate --url http://127.0.0.1:8000 --model banking --out docs/llm/results-finetuned.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sklearn.metrics import f1_score

from llm.data import messages, splits
from ml.training.labels import LABEL_NAMES


def shot_turns(n: int) -> list[dict]:
    """`n` worked examples as user and assistant turns, one per intent, from training rows (never test or validation rows)."""
    train_df, _, _ = splits()
    rows = train_df.groupby("label").sample(1, random_state=42).sample(n, random_state=42)
    return [m for t, y in zip(rows["text"], rows["label"], strict=True) for m in messages(t, int(y))[1:]]


def first_intent_in(answer: str) -> int:
    """Index of the intent name that appears first in a reply (the longest one when several start at the same place), or -1."""
    hits = [(answer.find(n), -len(n), i) for i, n in enumerate(LABEL_NAMES) if n in answer]
    return min(hits)[2] if hits else -1


def ask(url: str, model: str, text: str, shots: list[dict] | None = None) -> tuple[str, float, int]:
    msgs = messages(text)
    if shots:
        msgs = msgs[:1] + shots + msgs[1:]
    body = json.dumps({"model": model, "messages": msgs, "temperature": 0, "max_tokens": 24}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.load(r)
    return out["choices"][0]["message"]["content"].strip(), time.perf_counter() - t0, out["usage"]["completion_tokens"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--shots", type=int, default=0, help="worked examples put before each question (few-shot)")
    ap.add_argument(
        "--lenient", action="store_true", help="also score the first intent name found anywhere in the reply"
    )
    a = ap.parse_args()

    _, _, test_df = splits()
    if a.limit:
        test_df = test_df.sample(a.limit, random_state=42)
    texts, gold = list(test_df["text"]), [int(y) for y in test_df["label"]]
    shots = shot_turns(a.shots) if a.shots else None
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.workers) as pool:
        results = list(pool.map(lambda t: ask(a.url, a.model, t, shots), texts))
    wall = time.perf_counter() - t0

    index = {n: i for i, n in enumerate(LABEL_NAMES)}
    pred = [index.get(r[0], -1) for r in results]
    invalid = sum(p == -1 for p in pred)
    lat = sorted(r[1] for r in results)
    out = {
        "model": a.model,
        "rows": len(gold),
        "accuracy": round(sum(p == g for p, g in zip(pred, gold, strict=True)) / len(gold), 4),
        "f1_macro": round(
            f1_score(gold, pred, average="macro", labels=list(range(len(LABEL_NAMES))), zero_division=0), 4
        ),
        "not_an_intent_name": invalid,
        "wall_seconds": round(wall, 1),
        "requests_per_second": round(len(gold) / wall, 2),
        "completion_tokens_per_second": round(sum(r[2] for r in results) / wall, 1),
        "latency_p50_s": round(statistics.median(lat), 3),
        "latency_p95_s": round(lat[int(0.95 * (len(lat) - 1))], 3),
        "workers": a.workers,
        "shots": a.shots,
        **(
            {
                "accuracy_lenient": round(
                    sum(first_intent_in(r[0]) == g for r, g in zip(results, gold, strict=True)) / len(gold), 4
                )
            }
            if a.lenient
            else {}
        ),
        "examples_wrong": [
            {"text": t, "gold": LABEL_NAMES[g], "answer": r[0]}
            for t, g, p, r in zip(texts, gold, pred, results, strict=True)
            if p != g
        ][:8],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "examples_wrong"}), flush=True)


if __name__ == "__main__":
    main()
