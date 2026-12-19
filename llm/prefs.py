"""Build a preference set from a model's own mistakes on Banking77 training rows.

For each sampled training row the model answers once with greedy decoding. When the answer is not the gold intent name,
the row becomes a pair: chosen is the gold name, rejected is what the model said (an answer that is not an intent name
is kept as it came out, cut at the token limit). Rows the 1,000-row QLoRA run trained on are left out, and the test and
validation rows are never touched.

    python -m llm.prefs --base Qwen/Qwen2.5-1.5B-Instruct --out out/prefs-base.jsonl --rows 4000
    python -m llm.prefs --base out/merged --out out/prefs-tuned.jsonl --rows 4000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm.data import splits
from ml.training.labels import LABEL_NAMES


def held_out_rows(train_df, sft_rows: int = 1000, seed: int = 42):
    """Training rows that the QLoRA run (the `--limit 1000` sample, seed 42) did not use."""
    used = train_df.sample(sft_rows, random_state=seed).index
    return train_df.drop(index=used)


def pairs_from_answers(texts: list[str], gold: list[int], answers: list[str]) -> list[dict]:
    """One pair per wrong answer: chosen is the gold intent name, rejected is the wrong answer as given."""
    return [
        {"text": t, "chosen": LABEL_NAMES[g], "rejected": a}
        for t, g, a in zip(texts, gold, answers, strict=True)
        if a.strip() != LABEL_NAMES[g]
    ]


def main() -> None:
    from llm.serve import load_generator

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    train_df, _, _ = splits()
    pool = held_out_rows(train_df).sample(a.rows, random_state=7)
    texts, gold = list(pool["text"]), [int(y) for y in pool["label"]]
    from llm.data import messages

    gen = load_generator(a.base, a.adapter)
    answers: list[str] = []
    for i in range(0, len(texts), a.batch):
        outs = gen([messages(t) for t in texts[i : i + a.batch]], 24)
        answers += [o[0] for o in outs]
        print(f"{len(answers)}/{len(texts)}", flush=True)
    pairs = pairs_from_answers(texts, gold, answers)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(json.dumps(p) for p in pairs) + "\n")
    print(
        json.dumps(
            {
                "rows_asked": len(texts),
                "wrong": len(pairs),
                "accuracy_on_these_rows": round(1 - len(pairs) / len(texts), 4),
            }
        )
    )


if __name__ == "__main__":
    main()
