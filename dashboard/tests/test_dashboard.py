"""The dashboard's helpers and every page, driven through Streamlit's own test runner with the API faked."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import app

APP = str(Path(__file__).resolve().parents[1] / "app.py")
CSS = (Path(__file__).resolve().parents[1] / "css" / "custom.css").read_text(encoding="utf-8")


@pytest.fixture
def no_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    return tmp_path


def run(page: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["page"] = page
    at.run()
    assert not at.exception, at.exception
    return at


def words(elements) -> str:
    return " ".join(str(e.value) for e in elements)


def reply(payload: dict, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload, request=httpx.Request("POST", "http://api"))


def prediction(confidence: float = 0.93, label: str = "card_arrival", pid: str = "abc123") -> dict:
    return {
        "label": 11,
        "label_name": label,
        "confidence": confidence,
        "latency_ms": 9.5,
        "low_confidence": confidence < 0.5,
        "prediction_id": pid,
    }


def test_messages_are_split_and_checked():
    assert app.split_messages("one\n\n two \n", one_per_line=True) == ["one", "two"]
    assert app.split_messages("one\ntwo", one_per_line=False) == ["one\ntwo"]
    assert app.check_messages([]) is not None
    assert "limit is 100" in app.check_messages(["x"] * 101)
    assert "Message 2" in app.check_messages(["ok", "x" * (app.MAX_CHARS + 1)])
    assert app.check_messages(["ok"]) is None


def test_files_are_read_or_refused_with_the_way_forward():
    assert app.messages_from_file("a.txt", b"one\ntwo\n") == ["one", "two"]
    assert app.messages_from_file("a.csv", b"text,n\nhello,1\n,2\n") == ["hello"]
    assert app.messages_from_file("a.CSV", "\ufeffmessage\nhi there\n".encode()) == ["hi there"]
    with pytest.raises(ValueError, match="Save it as UTF-8"):
        app.messages_from_file("a.txt", b"\xff\xfe\x00\x81")
    with pytest.raises(ValueError, match="template"):
        app.messages_from_file("a.csv", b"")


def test_the_page_limits_match_the_server():
    from pydantic import ValidationError

    from backend.app.api.routes.feedback import FeedbackRequest
    from backend.app.api.routes.predict import PredictBatchRequest, PredictRequest

    PredictRequest(text="x" * app.MAX_CHARS)
    with pytest.raises(ValidationError):
        PredictRequest(text="x" * (app.MAX_CHARS + 1))
    with pytest.raises(ValidationError):
        PredictBatchRequest(texts=["x"] * (app.MAX_MESSAGES + 1))
    with pytest.raises(ValidationError):
        FeedbackRequest(prediction_id="a", correct_label=1, comment="x" * (app.MAX_COMMENT + 1))


def test_errors_are_plain_sentences():
    request = httpx.Request("POST", "http://api")
    for status, word in ((429, "Wait a minute"), (422, "did not accept"), (404, "API_URL"), (500, "Try again")):
        exc = httpx.HTTPStatusError("x", request=request, response=httpx.Response(status, request=request))
        assert word in app.plain_error(exc)
    assert "longer than a minute" in app.plain_error(httpx.ReadTimeout("x"))
    assert "Start the backend" in app.plain_error(httpx.ConnectError("x"))


def test_confidence_is_said_in_words_and_named():
    assert [app.confidence_word(v) for v in (0.9, 0.6, 0.2)] == ["high", "medium", "low"]
    assert 'aria-label="Confidence 20.0 percent, low"' in app.confidence_bar_html(0.2)


def test_the_least_sure_rows_come_first():
    rows = [prediction(0.9) | {"text": "a"}, prediction(0.2) | {"text": "b"}]
    table = app.results_table(rows)
    assert list(table["message"]) == ["b", "a"]
    assert list(table["needs review"]) == ["yes", "no"]


def test_the_style_has_a_focus_ring_tokens_and_a_phone_layout():
    assert ":focus-visible" in CSS and "@media" in CSS and "--accent" in CSS


@pytest.mark.parametrize("page", ["Overview", "Model Comparison", "Explainability"])
def test_report_pages_with_nothing_say_what_to_run(no_reports, monkeypatch, page):
    monkeypatch.setattr(app, "EXPLAINABILITY_DIR", no_reports)
    at = run(page)
    if page != "Explainability":
        assert "To add this, run the command below" in words(at.info)
        assert any("ml.training" in c.value for c in at.code)


def test_overview_filters_the_weakest_first_table(no_reports):
    folder = no_reports / "modernbert"
    folder.mkdir()
    (folder / "test_per_class_report.csv").write_text(
        ",precision,recall,f1-score\ncard_arrival,0.9,0.9,0.9\nexchange_rate,0.5,0.5,0.5\n", encoding="utf-8"
    )
    at = run("Overview")
    assert list(at.dataframe[0].value["class"]) == ["exchange_rate", "card_arrival"]
    at.text_input(key="per_class_filter").input("card").run()
    assert list(at.dataframe[0].value["class"]) == ["card_arrival"]
    at.text_input(key="per_class_filter").input("zzz").run()
    assert "No intent matches" in words(at.info)


def test_a_damaged_report_is_one_sentence_not_a_traceback(no_reports):
    folder = no_reports / "modernbert"
    folder.mkdir()
    (folder / "test_metrics.json").write_text("{broken", encoding="utf-8")
    at = run("Overview")
    assert "test_metrics.json is damaged" in words(at.error)


def test_an_example_is_classified_and_the_id_reaches_feedback(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply(prediction()))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0, "top_corrected_classes": []}))
    at = run("Inference")
    at.button(key="sample_Exchange rate").click().run()
    assert at.text_area(key="message_box").value == app.SAMPLE_MESSAGES["Exchange rate"]
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception
    assert any(c.value == "abc123" for c in at.code)
    at.sidebar.radio[0].set_value("Feedback").run()
    assert at.text_input(key="feedback_id_box").value == "abc123"
    assert "No corrections yet" in words(at.info)
    at.sidebar.radio[0].set_value("Inference").run()
    assert at.text_area(key="message_box").value == app.SAMPLE_MESSAGES["Exchange rate"]


def test_many_lines_go_as_one_batch_with_review_first(monkeypatch):
    seen = {}

    def post(url, **kw):
        seen["url"], seen["texts"] = url, kw["json"]["texts"]
        return reply({"predictions": [prediction(0.9, pid="1"), prediction(0.1, pid="2")]})

    monkeypatch.setattr(httpx, "post", post)
    at = run("Inference")
    at.checkbox(key="one_per_line").check().run()
    at.text_area(key="message_box").input("first\nsecond").run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert seen["url"].endswith("/predict/batch") and seen["texts"] == ["first", "second"]
    assert "1 to review" in words(at.markdown)
    assert list(at.dataframe[0].value["message"]) == ["second", "first"]


def test_a_failed_prediction_keeps_the_text_and_says_why(monkeypatch):
    def post(url, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", post)
    at = run("Inference")
    at.text_area(key="message_box").input("where is my card").run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert "Start the backend" in words(at.error)
    assert at.text_area(key="message_box").value == "where is my card"
    assert "Press Predict to try again" in words(at.caption)


def test_nothing_typed_is_refused_before_any_request(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: pytest.fail("no request expected"))
    at = run("Inference")
    next(b for b in at.button if b.label == "Predict").click().run()
    assert "type or paste a message" in words(at.warning)


def test_a_correction_is_saved_and_answered_on_screen(monkeypatch):
    sent = {}

    def post(url, **kw):
        sent.update(kw["json"])
        return reply({"status": "recorded", "feedback_id": "fb1"})

    stats = {"total_corrections": 3, "top_corrected_classes": [{"label": "card_arrival", "count": 3}]}
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply(stats))
    at = run("Feedback")
    next(b for b in at.button if b.label == "Submit Feedback").click().run()
    assert "prediction ID first" in words(at.warning)
    at.text_input(key="feedback_id_box").input("abc123").run()
    next(b for b in at.button if b.label == "Submit Feedback").click().run()
    assert sent["prediction_id"] == "abc123"
    assert "fb1" in words(at.success)


def test_statistics_offer_another_try_when_the_api_is_off(monkeypatch):
    def get(url, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", get)
    at = run("Feedback")
    assert "Start the backend" in words(at.info)
    assert any(b.label == "Try again" for b in at.button)


def test_the_published_comparison_figures_are_on_screen(no_reports):
    at = run("Model Comparison")
    assert [m.label for m in at.metric][-1] == "ModernBERT (ONNX INT8)"
    assert at.metric[-1].value == "91.3% acc"


def test_the_page_is_kept_in_the_address():
    at = run("Model Comparison")
    assert at.header[0].value == "Model Comparison"
    at.sidebar.radio[0].set_value("Overview").run()
    assert at.query_params["page"] in ("Overview", ["Overview"])


def test_a_csv_without_a_text_column_never_loses_or_guesses_a_column():
    assert app.messages_from_file("a.csv", b"where is my card\nchange my pin\n") == [
        "where is my card",
        "change my pin",
    ]
    assert app.messages_from_file("a.csv", b"Text,id\nhello,7\n") == ["hello"]
    with pytest.raises(ValueError, match="Rename the message column"):
        app.messages_from_file("a.csv", b"id,body\n7,hello\n")


def test_a_new_prediction_replaces_the_id_on_the_feedback_page(monkeypatch):
    ids = iter(["first-id", "second-id"])
    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply(prediction(pid=next(ids))))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0, "top_corrected_classes": []}))
    at = run("Inference")
    for message, expected in (("one", "first-id"), ("two", "second-id")):
        at.sidebar.radio[0].set_value("Inference").run()
        at.text_area(key="message_box").input(message).run()
        next(b for b in at.button if b.label == "Predict").click().run()
        at.sidebar.radio[0].set_value("Feedback").run()
        assert at.text_input(key="feedback_id_box").value == expected


def test_a_failed_run_labels_the_older_result(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply(prediction()))
    at = run("Inference")
    at.text_area(key="message_box").input("one").run()
    next(b for b in at.button if b.label == "Predict").click().run()

    def down(url, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", down)
    next(b for b in at.button if b.label == "Predict").click().run()
    assert "from your last successful run" in words(at.caption)


def test_the_same_correction_is_not_recorded_twice(monkeypatch):
    calls = []

    def post(url, **kw):
        calls.append(kw["json"])
        return reply({"status": "recorded", "feedback_id": "fb1"})

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 1, "top_corrected_classes": []}))
    at = run("Feedback")
    at.text_input(key="feedback_id_box").input("abc123").run()
    for _ in range(2):
        next(b for b in at.button if b.label == "Submit Feedback").click().run()
    assert len(calls) == 1
    assert "already saved" in words(at.info)
