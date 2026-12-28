"""The model card takes its figures from the files training writes."""

import json

from ml.training import model_card


def test_card_shows_the_saved_figures(tmp_path, monkeypatch):
    (tmp_path / "modernbert").mkdir()
    (tmp_path / "baseline").mkdir()
    (tmp_path / "modernbert" / "test_metrics.json").write_text(json.dumps({"accuracy": 0.5123}))
    (tmp_path / "baseline" / "baseline_metrics.json").write_text(
        json.dumps({"TF-IDF + SVM": {"accuracy": 0.25, "f1_macro": 0.26, "latency_ms": 1.0}})
    )
    monkeypatch.setattr(model_card, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(model_card, "DATA_DIR", tmp_path / "none")
    monkeypatch.setattr(model_card, "BENCHMARK_FILE", tmp_path / "none.json")
    scores = {"as_written": 0.91, "one_typo": 0.71, "two_typos": 0.61}
    scores |= {"all_capitals_unchanged": 0.31, "all_capitals_as_served": 0.81}
    (tmp_path / "robustness.json").write_text(json.dumps({"accuracy": scores}))
    monkeypatch.setattr(model_card, "ROBUSTNESS_FILE", tmp_path / "robustness.json")

    model_card.main()

    card = (tmp_path / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert card.startswith("# Model Card")  # the template is dedented as one block
    assert "0.5123" in card
    assert "| TF-IDF + SVM | 0.2500 | 0.2600 |" in card
    assert "13,083" not in card
    assert "71.0% with one" in card and "which scores 81.0%" in card
