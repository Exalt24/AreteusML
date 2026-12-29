"""How likely each model is to stop right after the correct intent name.

The prompt and the right label are given, and the probability of the end token at the next position is read off. It
measures the stopping habit on its own, apart from whether the model picks the right label. Rows are a seeded sample of
the validation split.

    python -m llm.end_token --base Qwen/Qwen2.5-1.5B-Instruct --model base= \
        --model plain=out/penalty/dpo-plain --rows 500 --out docs/llm/results-end-token.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm.data import messages, splits
from llm.train_dpo import answer_logprob, encode_pair, pad_batch
from ml.training.labels import LABEL_NAMES

END = "<|im_end|>"


def stop_probability(model, ids, att, end_id: int) -> torch.Tensor:
    """For left padded rows that close with the end token: its probability, and whether it is the model's first choice."""
    x, a = ids[:, :-1], att[:, :-1]
    pos = (a.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=x, attention_mask=a, position_ids=pos, logits_to_keep=1).logits[:, -1].float()
    p = logits.softmax(-1)
    return torch.stack([p[:, end_id], (p.argmax(-1) == end_id).float()], dim=1)


def measure(model, tok, rows: list[tuple[str, str]], batch_size: int = 16, device: str = "cuda") -> dict:
    end_id = tok.convert_tokens_to_ids(END)
    seen = []
    for start in range(0, len(rows), batch_size):
        seqs = [encode_pair(tok, text, gold) for text, gold in rows[start : start + batch_size]]
        ids, att, _ = pad_batch(seqs, tok.pad_token_id, device)
        if not bool((ids[:, -1] == end_id).all()):
            raise ValueError("a row was cut before its end token")
        with torch.no_grad():
            seen.append(stop_probability(model, ids, att, end_id).cpu())
    table = torch.cat(seen)
    return {
        "rows": len(rows),
        "mean_probability_of_stopping": round(float(table[:, 0].mean()), 4),
        "median_probability_of_stopping": round(float(table[:, 0].median()), 4),
        "share_where_stopping_is_the_first_choice": round(float(table[:, 1].mean()), 4),
    }


def best_name(model, seqs: list[tuple[list[int], int]], pad: int, device: str, batch_size: int = 16):
    """The log probability of every candidate answer for one prompt (no end token), and which one scores highest."""
    scores = []
    for start in range(0, len(seqs), batch_size):
        ids, att, mask = pad_batch(seqs[start : start + batch_size], pad, device)
        with torch.no_grad():
            scores.append(answer_logprob(model, ids, att, mask).cpu())
    table = torch.cat(scores)
    return int(table.argmax()), table


def rank(model, tok, rows: list[tuple[str, str]], device: str = "cuda") -> dict:
    """Accuracy with no free generation: score all the intent names and take the likeliest one.

    A summed log probability favours short names, so read it as a comparison between models and not on its own.
    """
    hits, right = 0, []
    for text, gold in rows:
        prompt = tok.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        seqs = [(p_ids + tok(n, add_special_tokens=False)["input_ids"], len(p_ids)) for n in LABEL_NAMES]
        best, scores = best_name(model, seqs, tok.pad_token_id, device)
        hits += LABEL_NAMES[best] == gold
        right.append(float(scores[LABEL_NAMES.index(gold)]))
    return {
        "name_ranking_rows": len(rows),
        "accuracy_when_every_name_is_scored": round(hits / len(rows), 4),
        "mean_log_probability_of_the_right_name": round(sum(right) / len(right), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument(
        "--model", action="append", required=True, help="name=adapter folder; nothing after = for no adapter"
    )
    ap.add_argument("--rows", type=int, default=500)
    ap.add_argument(
        "--rank-rows", type=int, default=0, help="also score all 77 names on this many of those rows (slow)"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base)
    _, val_df, _ = splits()
    sample = val_df.sample(a.rows, random_state=42)
    rows = [(t, LABEL_NAMES[int(y)]) for t, y in zip(sample["text"], sample["label"], strict=True)]
    result = {}
    for spec in a.model:
        name, _, adapter = spec.partition("=")
        model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": 0})
        if adapter:
            model = PeftModel.from_pretrained(model, adapter)
        result[name] = measure(model.eval(), tok, rows)
        if a.rank_rows:
            result[name] |= rank(model, tok, rows[: a.rank_rows])
        print(name, json.dumps(result[name]), flush=True)
        del model
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
