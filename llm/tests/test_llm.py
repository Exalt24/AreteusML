"""Tests for the LLM fine-tune, serve and eval code. None of them download a model or touch a GPU."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from llm.data import SYSTEM, messages
from llm.serve import make_app
from ml.training.labels import LABEL_NAMES


class FakeTok:
    """Chat template as plain text and one id per character, enough to check where the loss mask starts."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}" for m in msgs)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_messages_hold_all_77_intent_names_and_the_label_only_when_given():
    assert len(LABEL_NAMES) == 77
    assert all(name in SYSTEM for name in LABEL_NAMES)
    assert [m["role"] for m in messages("hello")] == ["system", "user"]
    full = messages("hello", 3)
    assert full[-1] == {"role": "assistant", "content": LABEL_NAMES[3]}


def test_encode_masks_the_prompt_and_keeps_the_answer_tokens():
    pytest.importorskip("peft")
    from llm.train_qlora import encode

    row = encode(FakeTok(), "lost my card", 5, max_len=100_000)
    assert len(row["input_ids"]) == len(row["labels"])
    answer = [t for t, lab in zip(row["input_ids"], row["labels"], strict=True) if lab != -100]
    assert "".join(map(chr, answer)).endswith(LABEL_NAMES[5])
    assert row["labels"][0] == -100 and row["labels"][len(SYSTEM)] == -100


def test_encode_truncates_to_max_len():
    pytest.importorskip("peft")
    from llm.train_qlora import encode

    row = encode(FakeTok(), "x" * 50, 0, max_len=20)
    assert len(row["input_ids"]) == 20 and len(row["labels"]) == 20


def test_batches_pad_with_the_pad_id_and_ignore_index():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from llm.train_qlora import batches

    rows = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4], "labels": [4]}]
    ids, lab, att = next(batches(rows, 2, pad=0))
    assert ids.tolist() == [[1, 2, 3], [4, 0, 0]]
    assert lab.tolist() == [[-100, 2, 3], [4, -100, -100]]
    assert att.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert isinstance(ids, torch.Tensor)


def fake_generate(batch, max_tokens):
    return [(f"echo:{m[-1]['content']}", 3) for m in batch]


def test_server_answers_in_the_openai_shape():
    with TestClient(make_app(fake_generate, "fake")) as c:
        r = c.post("/v1/chat/completions", json={"model": "m", "messages": messages("lost my card")})
        assert r.status_code == 200
        body = r.json()
        assert body["choices"][0]["message"]["content"] == "echo:lost my card"
        assert body["usage"]["completion_tokens"] == 3
        assert c.get("/health").json()["status"] == "ok"


def test_server_batches_requests_that_arrive_together_and_keeps_each_answer_with_its_caller():
    import concurrent.futures as cf

    sizes = []

    def gen(batch, max_tokens):
        sizes.append(len(batch))
        return [(m[-1]["content"], 1) for m in batch]

    with TestClient(make_app(gen, "fake", max_batch=8)) as c:

        def call(i):
            r = c.post("/v1/chat/completions", json={"messages": messages(f"q{i}")})
            return i, r.json()["choices"][0]["message"]["content"]

        with cf.ThreadPoolExecutor(16) as pool:
            got = list(pool.map(call, range(32)))
    assert all(text == f"q{i}" for i, text in got)
    assert max(sizes) > 1 and max(sizes) <= 8


def test_a_failing_batch_returns_an_error_and_the_server_keeps_working():
    state = {"n": 0}

    def gen(batch, max_tokens):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("boom")
        return [("ok", 1) for _ in batch]

    with TestClient(make_app(gen, "fake"), raise_server_exceptions=False) as c:
        first = c.post("/v1/chat/completions", json={"messages": messages("a")})
        second = c.post("/v1/chat/completions", json={"messages": messages("b")})
    assert first.status_code == 500
    assert second.status_code == 200 and second.json()["choices"][0]["message"]["content"] == "ok"
