"""Synthetic training data for the 77 Banking77 intents, written by a larger teacher model served by Ollama.

By default the teacher sees only the intent name (turned into words) and a style hint, never a real Banking77 row, so a
student trained on the output has seen no real training text. `--examples` changes that: the teacher is shown the given
real training rows of each intent as samples of how customers write, and a reply that copies one is dropped. Each call asks
for 10 customer messages as JSON; styles rotate through short and casual, detailed, and typo-ridden. Duplicates are
dropped. `--score-teacher` also measures the teacher itself on a stratified sample of the real test rows, zero shot with the
same prompt the students get.

    python -m llm.synth --model qwen3:14b --per-style 10 --styles 3 --out out/synth.jsonl
    python -m llm.synth --model qwen3:14b --examples out/gap/real-few.jsonl --out out/synth-seeded.jsonl
    python -m llm.synth --model qwen3:14b --score-teacher 300 --out out/synth-teacher-score.json
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

from ml.training.labels import LABEL_NAMES

STYLES = [
    "short and casual, like a chat message typed on a phone",
    "two or three sentences with concrete details such as amounts, dates, or what happened",
    "written fast with a few typos and no punctuation, the way an annoyed customer types",
]


def chat(model: str, messages: list[dict], fmt=None, temperature: float = 0.8, num_predict: int = 900) -> str:
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    if fmt:
        body["format"] = fmt
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["message"]["content"]


def prompt_for(intent: str, style: str, n: int, examples: tuple[str, ...] = ()) -> list[dict]:
    words = intent.replace("_", " ")
    shown = ""
    if examples:
        quoted = "\n".join(f"- {e}" for e in examples)
        shown = f"Real messages from customers about this topic, to show how they write. Do not copy them:\n{quoted}\n"
    return [
        {
            "role": "user",
            "content": (
                f"A customer of a retail bank writes to support. The topic of their message is: {words}.\n"
                f"{shown}"
                f"Write {n} different messages from {n} different customers about this topic, each {style}. "
                "Vary the wording and the situation. Do not mention the topic name itself. "
                'Answer with JSON only: {"messages": ["...", "..."]}'
            ),
        }
    ]


SCHEMA = {
    "type": "object",
    "properties": {"messages": {"type": "array", "items": {"type": "string"}}},
    "required": ["messages"],
}


def parse_messages(raw: str) -> list[str]:
    """The messages from one teacher reply; a reply that is not the requested JSON gives an empty list."""
    try:
        items = json.loads(raw)["messages"]
    except (ValueError, KeyError, TypeError):
        return []
    return [m.strip() for m in items if isinstance(m, str) and 8 <= len(m.strip()) <= 400]


def examples_by_intent(path: Path) -> dict[str, tuple[str, ...]]:
    """The rows of a training file grouped by label, to show the teacher."""
    grouped: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            grouped.setdefault(row["label"], []).append(row["text"])
    return {label: tuple(texts) for label, texts in grouped.items()}


def generate(model: str, per_style: int, styles: int, out: Path, examples: dict | None = None) -> None:
    rows, t0 = [], time.time()
    seen = {text.strip().lower() for texts in (examples or {}).values() for text in texts}  # a copy is not a new row
    for k, intent in enumerate(LABEL_NAMES):
        shown = (examples or {}).get(intent, ())
        for style in STYLES[:styles]:
            for text in parse_messages(chat(model, prompt_for(intent, style, per_style, shown), SCHEMA)):
                key = text.lower()
                if key not in seen:
                    seen.add(key)
                    rows.append({"text": text, "label": intent})
        print(f"{k + 1}/{len(LABEL_NAMES)} intents, {len(rows)} rows, {round(time.time() - t0)} s", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def score_teacher(model: str, n: int, out: Path) -> None:
    from llm.data import messages, splits

    _, _, test_df = splits()
    sample = test_df.sample(n, random_state=42)
    index = {x: i for i, x in enumerate(LABEL_NAMES)}
    right = invalid = 0
    t0 = time.time()
    for text, y in zip(sample["text"], sample["label"], strict=True):
        ans = chat(model, messages(text), temperature=0.0, num_predict=24).strip()
        invalid += ans not in index
        right += index.get(ans, -1) == int(y)
    res = {
        "teacher": model,
        "rows": n,
        "accuracy": round(right / n, 4),
        "not_an_intent_name": invalid,
        "seconds": round(time.time() - t0),
    }
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--per-style", type=int, default=10)
    ap.add_argument("--styles", type=int, default=3)
    ap.add_argument("--score-teacher", type=int, default=0)
    ap.add_argument("--examples", help="a training file whose rows are shown to the teacher, grouped by label")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.score_teacher:
        score_teacher(a.model, a.score_teacher, Path(a.out))
    else:
        examples = examples_by_intent(Path(a.examples)) if a.examples else None
        generate(a.model, a.per_style, a.styles, Path(a.out), examples)


if __name__ == "__main__":
    main()
