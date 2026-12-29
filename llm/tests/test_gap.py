"""Tests for the synthetic to real gap runs. No model download, no GPU."""

from __future__ import annotations

import math
from collections import Counter

import pandas as pd

from llm.gap import ACCUM, BATCH, RUNS, agreeing, epochs_for, frame_rows, real_few, stratified
from ml.training.labels import LABEL_NAMES


def synthetic(per_label: dict[str, int]) -> list[dict]:
    return [{"text": f"{label} {i}", "label": label} for label, n in per_label.items() for i in range(n)]


def test_stratified_takes_the_asked_number_and_keeps_each_labels_share():
    rows = synthetic({"a": 40, "b": 20, "c": 20})
    picked = stratified(rows, 40)
    assert len(picked) == 40 and len({r["text"] for r in picked}) == 40
    assert Counter(r["label"] for r in picked) == {"a": 20, "b": 10, "c": 10}
    assert stratified(rows, 40) == picked


def test_real_few_takes_the_same_number_for_every_label_from_the_frame_given():
    frame = pd.DataFrame({"text": [f"t{i}" for i in range(30)], "label": [i % 3 for i in range(30)]})
    rows = real_few(frame, 2)
    assert Counter(r["label"] for r in rows) == {LABEL_NAMES[i]: 2 for i in range(3)}
    assert {r["text"] for r in rows} <= set(frame["text"])


def test_frame_rows_name_the_intent():
    frame = pd.DataFrame({"text": ["x"], "label": [5]})
    assert frame_rows(frame) == [{"text": "x", "label": LABEL_NAMES[5]}]


def test_only_rows_the_teacher_labels_the_same_way_are_kept():
    rows = synthetic({"card_arrival": 3})
    assert agreeing(rows, ["card_arrival\n", "card_linking", "I think card_arrival"]) == rows[:1]


def test_few_rows_get_the_same_number_of_steps_as_the_control():
    for n in (1, 7, 154, 999, 1000, 2302):
        assert math.ceil(n * epochs_for(n, 125) / (BATCH * ACCUM)) == 125


def test_every_run_has_a_plain_description():
    assert len(RUNS) == 9 and all(RUNS.values())
