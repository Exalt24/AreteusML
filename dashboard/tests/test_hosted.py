"""The one-process demo: the dashboard with the model inside it and no API."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
ROW = {
    "label": 11,
    "label_name": "card_arrival",
    "confidence": 0.97,
    "latency_ms": 8.0,
    "low_confidence": False,
    "alternatives": [],
    "prediction_id": "a" * 32,
}


@pytest.fixture
def hosted(monkeypatch):
    """The demo with a stand-in for the model, so no file is downloaded."""
    import sys

    sys.path.insert(0, str(Path(APP).parent))
    import local_model

    monkeypatch.setenv("IN_PROCESS_MODEL", "1")
    monkeypatch.setattr(local_model, "classify", lambda messages: [{**ROW, "text": m} for m in messages])
    monkeypatch.setattr(local_model, "explain", lambda message: {"words": [], "words_left_out": 0})
    return local_model


def press(at, label):
    next(b for b in at.button if b.label == label).click().run()


def test_predicts_without_an_api(hosted):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area[0].input("where is my card")
    press(at, "Predict")

    assert not at.exception and not at.error
    assert any(m.value == "Card arrival" for m in at.metric)
    assert "not stored" in " ".join(c.value for c in at.sidebar.caption)


def test_a_model_that_cannot_be_loaded_is_said_plainly(hosted, monkeypatch):
    def broken(messages):
        raise OSError("no network")

    monkeypatch.setattr(hosted, "classify", broken)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area[0].input("where is my card")
    press(at, "Predict")

    assert not at.exception
    assert "could not be loaded" in at.error[0].value


def test_a_correction_is_kept_for_the_visit_only(hosted):
    at = AppTest.from_file(APP, default_timeout=30)
    at.query_params["page"] = "Feedback"
    at.run()
    at.text_input[0].input("a" * 32)
    at.selectbox[0].set_value((11, "card_arrival"))
    press(at, "Submit Feedback")

    assert not at.exception
    assert "does not store it" in at.success[0].value
