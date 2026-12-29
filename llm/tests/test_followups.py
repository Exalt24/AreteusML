"""The end token test for DPO and the writer that is shown examples. No model download, no GPU."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from llm import penalty, synth
from llm.end_token import best_name, stop_probability
from llm.train_dpo import answer_logprob, pad_batch

VOCAB = 8
END = 7


class Fixed:
    """A stand-in model: every position gives the same distribution, with `end_logit` on the end token."""

    def __init__(self, end_logit: float = 0.0):
        self.end_logit = end_logit

    def __call__(self, input_ids, attention_mask, position_ids, logits_to_keep):
        logits = torch.zeros(input_ids.shape[0], logits_to_keep, VOCAB)
        logits[..., END] = self.end_logit
        return SimpleNamespace(logits=logits)


def batch():
    # two rows: a prompt of 3 tokens, then answers of 3 and 2 tokens, each closed by the end token
    return pad_batch([([1, 2, 3, 4, 5, END], 3), ([1, 2, 3, 4, END], 3)], pad=0, device="cpu")


def test_skipping_the_end_token_drops_exactly_one_term_and_keeps_the_first_answer_token():
    ids, att, mask = batch()
    each = -math.log(VOCAB)
    assert answer_logprob(Fixed(), ids, att, mask).tolist() == pytest_close([3 * each, 2 * each])
    assert answer_logprob(Fixed(), ids, att, mask, skip_end=True).tolist() == pytest_close([2 * each, 1 * each])


def test_the_stop_probability_is_read_at_the_end_token_position():
    ids, att, _ = batch()
    low = stop_probability(Fixed(-20.0), ids, att, END)
    high = stop_probability(Fixed(20.0), ids, att, END)
    assert float(low[:, 0].max()) < 1e-6 and low[:, 1].tolist() == [0.0, 0.0]
    assert float(high[:, 0].min()) > 0.999 and high[:, 1].tolist() == [1.0, 1.0]


class Likes:
    """A stand-in model that always prefers one token."""

    def __init__(self, token: int):
        self.token = token

    def __call__(self, input_ids, attention_mask, position_ids, logits_to_keep):
        logits = torch.zeros(input_ids.shape[0], logits_to_keep, VOCAB)
        logits[..., self.token] = 5.0
        return SimpleNamespace(logits=logits)


def test_name_ranking_picks_the_likeliest_answer_across_batches():
    seqs = [([1, 2, 3, 4], 3), ([1, 2, 3, 6], 3), ([1, 2, 3, 5], 3)]
    best, scores = best_name(Likes(5), seqs, pad=0, device="cpu", batch_size=2)
    assert best == 2 and len(scores) == 3
    assert float(scores[2]) > float(scores[0])


def test_examples_reach_the_writer_and_a_copy_of_one_is_dropped(tmp_path, monkeypatch):
    path = tmp_path / "few.jsonl"
    path.write_text(json.dumps({"text": "Where is my new card?", "label": "card_arrival"}) + "\n", encoding="utf-8")
    examples = synth.examples_by_intent(path)
    prompts = []

    def fake_chat(model, messages, fmt=None):
        prompts.append(messages[0]["content"])
        return json.dumps({"messages": ["where is my new card?", "My card never showed up at the flat"]})

    monkeypatch.setattr(synth, "chat", fake_chat)
    monkeypatch.setattr(synth, "LABEL_NAMES", ["card_arrival"])
    synth.generate("m", 2, 1, tmp_path / "out.jsonl", examples)
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in rows] == ["My card never showed up at the flat"]
    assert "- Where is my new card?" in prompts[0]


def test_without_examples_the_prompt_is_unchanged():
    assert "Real messages" not in synth.prompt_for("card_arrival", "short", 10)[0]["content"]


def test_a_rebuilt_tuned_adapter_uses_the_published_runs_rows_and_steps():
    step = penalty.TRAIN["tuned"][0]
    args = dict(zip(step[1::2], step[2::2], strict=True))
    published = json.loads(Path("docs/llm/train_log.json").read_text(encoding="utf-8"))
    rows, per_step = int(args["--limit"]), int(args["--bs"]) * int(args["--accum"])
    assert (rows, rows // per_step) == (published["rows"], published["steps"])


def pytest_close(values):
    import pytest

    return pytest.approx(values, rel=1e-5)
