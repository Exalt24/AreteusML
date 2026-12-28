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

    model_card.main()

    card = (tmp_path / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "0.5123" in card
    assert "| TF-IDF + SVM | 0.2500 | 0.2600 |" in card
    assert "13,083" not in card
