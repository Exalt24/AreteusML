"""The penalty on and off table: every row can be scored, and the report shows only complete pairs. No model, no GPU."""

from __future__ import annotations

import json

from llm import penalty
from llm.gap import RUNS


def test_every_adapter_row_has_a_way_to_exist():
    for name, _, _, adapter in penalty.ROWS:
        if adapter is None:
            continue
        if name in penalty.TRAIN:
            assert any(str(adapter) in step for step in penalty.TRAIN[name]), name
        else:
            assert adapter == penalty.GAP / name and name in RUNS, name


def test_every_gap_run_is_in_the_table():
    assert set(RUNS) <= {name for name, *_ in penalty.ROWS}


def test_row_names_are_unique():
    names = [name for name, *_ in penalty.ROWS]
    assert len(names) == len(set(names))


def test_run_keeps_each_score_under_its_own_row_and_side(tmp_path, monkeypatch):
    """The scorer writes one file per side; the summary must hold what each of those files said."""

    def fake_scorer(args: list[str]) -> None:
        accuracy = 0.25 if "--repetition-penalty" in args else 0.75
        out = args[args.index("--out") + 1]
        result = {"accuracy": accuracy, "f1_macro": accuracy, "not_an_intent_name": 1}
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f)

    monkeypatch.setattr(penalty, "ROWS", [("small", "0.5B, no training", penalty.SMALL, None)])
    monkeypatch.setattr(penalty, "TRAIN", {})
    monkeypatch.setattr(penalty, "WORK", tmp_path)
    monkeypatch.setattr(penalty, "OUT", tmp_path / "full.json")
    monkeypatch.setattr(penalty, "module", fake_scorer)
    penalty.run()
    row = penalty.saved()["small"]
    assert (row["with"]["accuracy"], row["without"]["accuracy"]) == (0.75, 0.25)


def test_report_skips_a_row_scored_on_one_side_only(tmp_path, monkeypatch):
    side = {"accuracy": 0.5, "f1_macro": 0.4, "not_an_intent_name": 7}
    out = tmp_path / "full.json"
    out.write_text(
        json.dumps({"a": {"what": "both sides", "with": side, "without": side}, "b": {"what": "half", "with": side}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(penalty, "OUT", out)
    table = penalty.report()
    assert "| both sides | 50.0% | 50.0% | 7 and 7 |" in table
    assert "half" not in table
