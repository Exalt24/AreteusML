"""The dashboard's helpers and every page, driven through Streamlit's own test runner with the API faked."""

from __future__ import annotations

import contextlib
import json
import random
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import answers
import httpx
import intake
import options
import page_scripts
import pytest
import shared
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.runtime.scriptrunner_utils.script_requests import RerunData
from streamlit.testing.v1 import AppTest

from dashboard import app
from ml.training.labels import LABEL_NAMES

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


PID = "0123456789abcdef0123456789abcdef"
INTENT = (11, LABEL_NAMES[11])


def prediction(confidence: float = 0.93, label: str = "card_arrival", pid: str = PID) -> dict:
    return {
        "label": 11,
        "label_name": label,
        "confidence": confidence,
        "latency_ms": 9.5,
        "low_confidence": confidence < 0.8,
        "prediction_id": pid,
    }


def test_messages_are_split_and_checked():
    assert intake.split_messages("one\n\n two \n", one_per_line=True) == ["one", "two"]
    assert intake.split_messages("one\ntwo", one_per_line=False) == ["one\ntwo"]
    assert intake.check_messages([]) is not None
    assert "limit is 100" in intake.check_messages(["x"] * 101)
    assert "Message 2" in intake.check_messages(["ok", "x" * (options.MAX_CHARS + 1)])
    assert intake.check_messages(["ok"]) is None


def test_files_are_read_or_refused_with_the_way_forward():
    assert intake.messages_from_file("a.txt", b"one\ntwo\n") == ["one", "two"]
    assert intake.messages_from_file("a.csv", b"text,n\nhello,1\n,2\n") == ["hello"]
    assert intake.messages_from_file("a.CSV", "\ufeffmessage\nhi there\n".encode()) == ["hi there"]
    with pytest.raises(ValueError, match="Save it as UTF-8"):
        intake.messages_from_file("a.txt", b"\xff\xfe\x00\x81")
    with pytest.raises(ValueError, match="template"):
        intake.messages_from_file("a.csv", b"")


def test_the_page_limits_match_the_server():
    from pydantic import ValidationError

    from backend.app.api.routes.feedback import FeedbackRequest
    from backend.app.api.routes.predict import PredictBatchRequest, PredictRequest

    PredictRequest(text="x" * options.MAX_CHARS)
    with pytest.raises(ValidationError):
        PredictRequest(text="x" * (options.MAX_CHARS + 1))
    with pytest.raises(ValidationError):
        PredictBatchRequest(texts=["x"] * (options.MAX_MESSAGES + 1))
    with pytest.raises(ValidationError):
        FeedbackRequest(prediction_id="a", correct_label=1, comment="x" * (options.MAX_COMMENT + 1))


def test_errors_are_plain_sentences():
    request = httpx.Request("POST", "http://api")
    for status, word in ((429, "Wait a minute"), (422, "did not accept"), (404, "API_URL"), (500, "Try again")):
        exc = httpx.HTTPStatusError("x", request=request, response=httpx.Response(status, request=request))
        assert word in shared.plain_error(exc)
    assert "longer than a minute" in shared.plain_error(httpx.ReadTimeout("x"))
    assert "Start the backend" in shared.plain_error(httpx.ConnectError("x"))


def test_confidence_is_said_in_words_and_named():
    assert [shared.confidence_word(v) for v in (0.9, 0.6, 0.2)] == ["high", "medium", "low"]
    assert 'aria-label="Confidence 20.0 percent, low"' in shared.confidence_bar_html(0.2)


def test_the_least_sure_rows_come_first():
    rows = [prediction(0.9) | {"text": "a"}, prediction(0.2) | {"text": "b"}]
    table = answers.results_table(rows)
    assert list(table["message"]) == ["b", "a"]
    assert list(table["needs review"]) == ["yes", "no"]


def test_the_style_has_a_focus_ring_tokens_and_a_phone_layout():
    assert ":focus-visible" in CSS and "@media" in CSS and "--accent" in CSS


@pytest.mark.parametrize("page", ["Overview", "Model Comparison", "Explainability"])
def test_report_pages_with_nothing_say_what_to_run(no_reports, monkeypatch, page):
    monkeypatch.setattr(options, "explainability_dir", lambda *_: no_reports)
    at = run(page)
    if page != "Explainability":
        assert "To add this, run these in the project folder" in words(at.info)
        # A fresh checkout has no data, so the data step comes first in the same block.
        assert any(
            c.value.startswith("uv run python -m ml.data.load_data") and "ml.training" in c.value for c in at.code
        )


def test_overview_filters_the_weakest_first_table(no_reports):
    folder = no_reports / "modernbert"
    folder.mkdir()
    (folder / "test_per_class_report.csv").write_text(
        ",precision,recall,f1-score\ncard_arrival,0.9,0.9,0.9\nexchange_rate,0.5,0.5,0.5\n", encoding="utf-8"
    )
    at = run("Overview")
    assert list(at.dataframe[-1].value["class"]) == ["Exchange rate", "Card arrival"]  # words, not labels
    for typed in ("card", "card arrival", "card_arrival"):
        at.text_input(key="per_class_filter").input(typed).run()
        assert list(at.dataframe[-1].value["class"]) == ["Card arrival"], typed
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
    assert at.text_area(key="message_box").value == options.SAMPLE_MESSAGES["Exchange rate"]
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception
    assert any(c.value == PID for c in at.code)
    at.sidebar.radio[0].set_value("Feedback").run()
    assert at.text_input(key="feedback_id_box").value == PID
    assert "No corrections yet" in words(at.info)
    at.sidebar.radio[0].set_value("Inference").run()
    assert at.text_area(key="message_box").value == options.SAMPLE_MESSAGES["Exchange rate"]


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
    # A phone is only wide enough for two columns, so these two lead.
    assert list(at.dataframe[0].proto.column_order)[:2] == ["intent", "message"]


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
    at.text_input(key="feedback_id_box").input(PID).run()
    at.selectbox(key="correct_label_box").set_value(INTENT).run()
    next(b for b in at.button if b.label == "Submit Feedback").click().run()
    assert sent["prediction_id"] == PID
    assert "fb1" in words(at.success)


def test_statistics_offer_another_try_when_the_api_is_off(monkeypatch):
    def get(url, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", get)
    at = run("Feedback")
    assert "Start the backend" in words(at.info)
    assert any(b.label == "Try again" for b in at.button)


def test_the_committed_reports_are_on_screen(monkeypatch):
    results = Path(__file__).resolve().parents[2] / "results"
    monkeypatch.setenv("ARTIFACTS_DIR", str(results))
    baselines = json.loads((results / "baseline" / "baseline_metrics.json").read_text())
    at = run("Model Comparison")
    shown = {m.label: m.value for m in at.metric}
    served = json.loads((results / "benchmark_results.json").read_text())["onnx_int8_test"]
    assert shown["ModernBERT INT8"] == f"{served['accuracy'] * 100:.1f}%"
    for name, saved in baselines.items():
        assert shown[name] == f"{saved['accuracy'] * 100:.1f}%"


def test_your_own_reports_replace_the_published_ones(tmp_path):
    own, published = tmp_path / "own", tmp_path / "published"
    assert options.reports(own, published, "done.json") == published
    own.mkdir()
    (own / "done.json").write_text("{}")
    assert options.reports(own, published, "done.json") == own


def test_the_page_is_kept_in_the_address():
    at = run("Model Comparison")
    assert at.header[0].value == "Model Comparison"
    at.sidebar.radio[0].set_value("Overview").run()
    assert at.query_params["page"] in ("Overview", ["Overview"])


def test_a_csv_without_a_text_column_never_loses_or_guesses_a_column():
    assert intake.messages_from_file("a.csv", b"where is my card\nchange my pin\n") == [
        "where is my card",
        "change my pin",
    ]
    assert intake.messages_from_file("a.csv", b"Text,id\nhello,7\n") == ["hello"]
    with pytest.raises(ValueError, match="Rename the message column"):
        intake.messages_from_file("a.csv", b"id,body\n7,hello\n")


def test_a_new_prediction_replaces_the_id_on_the_feedback_page(monkeypatch):
    ids = iter(["1" * 32, "2" * 32])

    def post(url, **kw):
        # The words behind an answer are a second request and take no new ID.
        return reply({"words": []}) if url.endswith("/explain") else reply(prediction(pid=next(ids)))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0, "top_corrected_classes": []}))
    at = run("Inference")
    for message, expected in (("one", "1" * 32), ("two", "2" * 32)):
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
    at.text_input(key="feedback_id_box").input(PID).run()
    at.selectbox(key="correct_label_box").set_value(INTENT).run()
    for _ in range(2):
        next(b for b in at.button if b.label == "Submit Feedback").click().run()
    assert len(calls) == 1
    assert "already saved" in words(at.info)


def click(at: AppTest, label: str) -> None:
    next(b for b in at.button if b.label == label).click().run()


def test_no_correction_is_sent_until_an_intent_is_chosen_and_the_id_looks_real(monkeypatch):
    calls = []
    monkeypatch.setattr(httpx, "post", lambda url, **kw: calls.append(kw) or reply({"feedback_id": "f"}))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0}))
    at = run("Feedback")
    at.text_input(key="feedback_id_box").input(PID).run()
    click(at, "Submit Feedback")
    assert "Choose the correct intent" in words(at.warning)
    at.text_input(key="feedback_id_box").input("half-an-id").run()
    click(at, "Submit Feedback")
    assert "not a prediction ID" in words(at.warning)
    assert calls == []


def test_the_chosen_intent_and_comment_survive_a_visit_to_another_page(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0}))
    at = run("Feedback")
    at.text_input(key="feedback_id_box").input(PID).run()
    at.selectbox(key="correct_label_box").set_value(INTENT).run()
    at.text_area(key="comment_box").input("should be this").run()
    at.sidebar.radio[0].set_value("Overview").run()
    at.sidebar.radio[0].set_value("Feedback").run()
    assert at.selectbox(key="correct_label_box").value[0] == 11
    assert at.text_area(key="comment_box").value == "should be this"


def test_a_result_can_be_sent_straight_to_the_feedback_page(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply(prediction()))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0}))
    at = run("Inference")
    at.text_area(key="message_box").input("where is my card").run()
    click(at, "Predict")
    assert "where is my card" in words(at.text)
    assert "Card arrival" in words(at.toast)
    click(at, "Wrong intent? Correct it")
    assert at.text_input(key="feedback_id_box").value == PID
    assert "where is my card" in words(at.text)


def test_a_csv_with_unquoted_commas_or_semicolons_is_refused_not_cut():
    with pytest.raises(ValueError, match="comma outside quotes"):
        intake.messages_from_file("a.csv", b"text\nHi, my card is lost\nwhere is my refund\n")
    with pytest.raises(ValueError, match="semicolons or tabs"):
        intake.messages_from_file("a.csv", b"id;text\n7;where is my card\n")


@pytest.mark.parametrize("payload", [[1, 2], {"predictions": [prediction()]}, {"detail": "nothing here"}])
def test_an_unexpected_reply_is_a_sentence_and_never_a_partial_result(monkeypatch, payload):
    def post(url, **kw):
        return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(ValueError):
        answers.classify(["one", "two", "three"])
    assert "something unexpected" in shared.plain_error(ValueError())


def test_reports_of_the_wrong_shape_are_named_and_never_crash(no_reports, monkeypatch):
    folder = no_reports / "modernbert"
    folder.mkdir()
    for text in ('{"accuracy": null, "f1_macro": 0.9}', "[1, 2]", '{"test_accuracy": 0.9}'):
        (folder / "test_metrics.json").write_text(text, encoding="utf-8")
        assert "does not hold the expected scores" in words(run("Overview").error)


@pytest.mark.parametrize(
    "file, text",
    [
        ("baseline/baseline_metrics.json", '{"TF-IDF + SVM": {"accuracy": null, "f1_macro": 0.7}}'),
        ("baseline/baseline_metrics.json", '{"TF-IDF + SVM": {"accuracy": 0.9, "f1_macro": "high"}}'),
        ("benchmark_results.json", '{"onnx_int8_test": {"accuracy": null}, "onnx_int8_ms": "fast"}'),
    ],
)
def test_a_score_that_is_not_a_number_never_crashes_the_comparison(no_reports, file, text):
    good = {"accuracy": 0.9, "f1_macro": 0.9}
    for name in ("modernbert", "baseline"):
        (no_reports / name).mkdir()
    (no_reports / "modernbert" / "test_metrics.json").write_text(json.dumps(good), encoding="utf-8")
    (no_reports / file).write_text(text, encoding="utf-8")
    at = run("Model Comparison")
    assert ("ModernBERT", "90.0%") in [(m.label, m.value) for m in at.metric]
    if file.startswith("baseline"):
        assert "does not hold the expected scores" in words(at.error)


@pytest.mark.parametrize(
    "page, picture",
    [
        ("Overview", "modernbert/test_confusion_matrix.png"),
        ("Model Comparison", "modernbert/test_confusion_matrix.png"),
        ("Explainability", "explainability/shap_summary.png"),
    ],
)
def test_a_picture_that_is_not_one_is_named_and_never_crashes(no_reports, monkeypatch, page, picture):
    monkeypatch.setattr(options, "explainability_dir", lambda *_: no_reports / "explainability")
    path = no_reports / picture
    path.parent.mkdir()
    path.write_bytes(b"not a picture")
    if path.parent.name == "modernbert":
        (path.parent / "test_metrics.json").write_text('{"accuracy": 0.9, "f1_macro": 0.9}', encoding="utf-8")
    assert f"{path.name} is damaged" in words(run(page).error)


RESULTS = Path(__file__).resolve().parents[2] / "results"
PAGES_OF = {"explainability": ["Explainability"]}  # every other report is read by these two
REPORT_PAGES = ["Overview", "Model Comparison"]


def every_value(data: object, value: object) -> object:
    """The same report with each figure and word swapped for one value."""
    if isinstance(data, dict):
        return {key: every_value(item, value) for key, item in data.items()}
    if isinstance(data, list):
        return [every_value(item, value) for item in data]
    return value


def every_list(data: object, items: list) -> object:
    """The same report with what each list holds swapped out."""
    if isinstance(data, dict):
        return {key: every_list(item, items) for key, item in data.items()}
    return items if isinstance(data, list) else data


def damaged(path: Path) -> dict[str, bytes]:
    """The ways a saved report of this kind goes wrong."""
    if path.suffix == ".png":
        return {"not a picture": b"not a picture", "empty": b""}
    if path.suffix == ".csv":
        return {"binary": b"\xff\xfe\x00", "empty": b"", "other columns": b"a,b\n1,x\n"}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "cut short": b"{",
        "another shape": b"[1]",
        "nulls": json.dumps(every_value(data, None)).encode(),
        "words": json.dumps(every_value(data, "x")).encode(),
        "other items": json.dumps(every_list(data, [1])).encode(),
    }


# built from the published reports, so a new report file is covered without being listed here
DAMAGE = [
    pytest.param(path.relative_to(RESULTS).as_posix(), form, id=f"{path.relative_to(RESULTS).as_posix()} {form}")
    for path in sorted(RESULTS.rglob("*"))
    if path.suffix in {".json", ".csv", ".png"}
    if not path.name.startswith("attention_sample_")
    or path.name in {"attention_sample_0.png", "attention_samples.json"}
    for form in damaged(path)
]


@pytest.mark.parametrize("name, form", DAMAGE)
def test_no_damaged_report_crashes_a_page(tmp_path, monkeypatch, name, form):
    shutil.copytree(RESULTS, tmp_path, dirs_exist_ok=True)
    (tmp_path / name).write_bytes(damaged(RESULTS / name)[form])
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setattr(options, "explainability_dir", lambda *_: tmp_path / "explainability")
    monkeypatch.setattr(shared, "PUBLISHED", tmp_path)
    for page in PAGES_OF.get(name.split("/")[0], REPORT_PAGES):
        run(page)


def test_only_models_with_saved_scores_get_a_card(no_reports):
    folder = no_reports / "baseline"
    folder.mkdir()
    (folder / "baseline_metrics.json").write_text(
        json.dumps({"TF-IDF + SVM": {"accuracy": 0.875, "f1_macro": 0.7, "latency_ms": 0.42}}), encoding="utf-8"
    )
    at = run("Model Comparison")
    assert [(m.label, m.value) for m in at.metric] == [("TF-IDF + SVM", "87.5%")]
    assert "Macro F1 70.0%, 0.4 ms a message" in words(at.caption)


def test_the_words_behind_an_answer_are_shown(monkeypatch):
    def post(url, **kw):
        if url.endswith("/predict/explain"):
            words_ = [{"word": "my", "weight": 0.001}, {"word": "card", "weight": 0.62}, {"word": "is", "weight": 0.01}]
            return reply({"words": words_})
        runners_up = [
            {"label_name": "card_arrival", "confidence": 0.93},
            {"label_name": "lost_card", "confidence": 0.04},
            {"label_name": "exchange_rate", "confidence": 0.00001},
        ]
        return reply({**prediction(), "alternatives": runners_up})

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0, "top_corrected_classes": []}))
    at = run("Inference")
    at.text_area[0].set_value("my card").run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert "Next most likely: Lost card (4.0%)" in words(at.caption)
    assert "Exchange rate" not in words(at.caption)
    assert "card (62 points), is (1 point)" in words(at.text)
    assert "my (" not in words(at.text)


def test_words_cut_off_by_a_click_are_worked_out_on_the_next_run(monkeypatch):
    asked = []

    def post(url, **kw):
        if url.endswith("/predict/explain"):
            asked.append(kw["json"]["text"])
            return reply({"words": [{"word": "card", "weight": 0.5}]})
        return reply(prediction())

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0, "top_corrected_classes": []}))
    at = run("Inference")
    at.text_area[0].set_value("my card").run()
    next(b for b in at.button if b.label == "Predict").click().run()
    at.run()
    assert len(asked) == 1  # worked out once, then kept

    at.session_state["words"] = None  # what a run stopped part way leaves behind
    at.run()
    assert len(asked) == 1  # the stopped run finished its work, so it is used and not done again
    assert "card (50 points)" in words(at.text)

    at.session_state["words"] = None
    at.session_state["words_job"] = {"lock": threading.Lock()}  # stopped before it had anything
    at.run()
    assert len(asked) == 2
    assert "card (50 points)" in words(at.text)


def test_coming_back_sets_the_page_up_before_the_slow_words(monkeypatch):
    set_up = []

    def post(url, **kw):
        if url.endswith("/predict/explain"):
            set_up.append(st.session_state.get("turn_shown"))
            return reply({"words": []})
        return reply(prediction())

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0, "top_corrected_classes": []}))
    at = run("Inference")
    at.text_area[0].set_value("my card").run()
    next(b for b in at.button if b.label == "Predict").click().run()

    at.session_state["words"] = None  # left while the words were pending
    at.session_state["words_job"] = {"lock": threading.Lock()}
    at.session_state["page_turns"] = 7  # and came back through the menu
    at.run()
    assert set_up[-1] == 7  # the arrival had already been handled when the words were asked for


@pytest.mark.parametrize("seed", range(8))
def test_any_order_of_predicting_leaving_and_stopping_keeps_words_with_their_answer(monkeypatch, seed):
    """Invariants over random visits: the words on screen belong to the answer on screen, and they are asked for
    once, unless the run that was asking stopped with nothing saved."""
    chance = random.Random(seed)  # noqa: S311 - a repeatable order of steps, not a secret
    asked, limited = [], {"now": False}

    def post(url, **kw):
        text = kw["json"]["text"]
        if url.endswith("/predict/explain"):
            asked.append(text)
            if limited["now"]:
                return reply({"detail": "slow down"}, status=429)
            return reply({"words": [{"word": text, "weight": 0.5}]})
        return reply({**prediction(pid=uuid.uuid5(uuid.NAMESPACE_OID, text).hex), "text": text})

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0, "top_corrected_classes": []}))
    at = run("Inference")
    current, refused = None, False
    for step in range(12):
        move = chance.choice(["predict", "predict_limited", "rerun", "stopped_empty", "stopped_saved", "leave"])
        move = "predict" if current is None else move
        before, expected = len(asked), 0
        if move.startswith("predict"):
            limited["now"] = refused = move == "predict_limited"
            current, expected = f"word{step}", 1
            at.text_area[0].set_value(current).run()
            next(b for b in at.button if b.label == "Predict").click().run()
        elif move == "stopped_empty":
            limited["now"] = refused = False
            at.session_state["words"] = None
            at.session_state["words_job"] = {"lock": threading.Lock()}
            at.run()
            expected = 1
        elif move == "stopped_saved":
            at.session_state["words"] = None
            at.run()
        elif move == "leave":
            at.session_state["page"] = "Overview"
            at.run()
            at.session_state["page"] = "Inference"
            at.run()
        else:
            at.run()

        assert not at.exception, (seed, step, move, at.exception)
        assert asked[before:] == [current] * expected, (seed, step, move)
        if refused:
            assert "Too many word explanations" in words(at.caption), (seed, step, move)
        else:
            assert f"{current} (50 points)" in words(at.text), (seed, step, move)


def test_the_wait_takes_over_the_slot_so_the_last_answers_words_are_gone(monkeypatch):
    """A new container keeps what the slot held until it is written over, so the spinner must replace it first."""
    calls = []

    class Slot:
        def __enter__(self):
            calls.append("slot")

        def __exit__(self, *exc):
            return False

        def container(self):
            calls.append("container")
            return contextlib.nullcontext()

    monkeypatch.setattr(app.st, "session_state", {"words": None, "results": [{"text": "my card"}]})
    monkeypatch.setattr(app.st, "spinner", lambda *a, **kw: calls.append("spinner") or contextlib.nullcontext())
    monkeypatch.setattr(answers, "words_behind", lambda message: calls.append("asked") or ([], 0))
    monkeypatch.setattr(answers, "show_words", lambda words, left_out=0: calls.append("shown"))
    monkeypatch.setattr(app.st, "empty", lambda: calls.append("blank"))

    answers.fill_words(Slot())

    # The blanks clear what another page left below, which Streamlit would otherwise keep until the run ends
    assert calls == ["blank"] * answers.LEFTOVER_SLOTS + ["slot", "spinner", "asked", "container", "shown"]


def test_a_loss_logged_as_two_batches_is_said_under_the_chart():
    at = run("Overview")
    assert "sum of two batches" in words(at.caption)


def test_an_answer_still_shows_when_the_words_cannot_be_had(monkeypatch):
    def post(url, **kw):
        if url.endswith("/predict/explain"):
            return reply({"detail": "slow down"}, status=429)
        return reply(prediction())

    monkeypatch.setattr(httpx, "post", post)
    at = run("Inference")
    at.text_area[0].set_value("my card").run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert at.metric[0].value == "Card arrival"
    assert not at.error


def test_each_page_change_is_counted_once_so_the_browser_step_runs_once(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0}))
    at = run("Overview")
    assert "page_turns" not in at.session_state
    at.sidebar.radio[0].set_value("Feedback").run()
    at.run()
    assert at.session_state["page_turns"] == 1
    assert at.session_state["turn_shown"] == 1


def test_downloads_and_odd_files_read_cleanly():
    assert intake.messages_from_file("a.csv", b"Customer message\nwhere is my card\n") == ["where is my card"]
    assert intake.messages_from_file("a.csv", b"text\nNone\nN/A\n7\n") == ["None", "N/A", "7"]
    with contextlib.ExitStack() as stack:
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        (folder / "baseline").mkdir()
        (folder / "baseline" / "baseline_metrics.json").write_text(
            json.dumps({"TF-IDF + SVM": {"accuracy": 0.5, "f1_macro": 0.5}}), encoding="utf-8"
        )
        stack.enter_context(pytest.MonkeyPatch.context()).setenv("ARTIFACTS_DIR", str(folder))
        at = run("Model Comparison")
        assert at.download_button


def test_a_second_batch_starts_with_nothing_ticked(monkeypatch):
    def post(url, **kw):
        return reply({"predictions": [prediction(pid=str(n) * 32) for n in range(len(kw["json"]["texts"]))]})

    monkeypatch.setattr(httpx, "post", post)
    at = run("Inference")
    at.checkbox(key="one_per_line").check().run()
    for text, runs in (("a\nb\nc", 1), ("a\nb", 2)):
        at.text_area(key="message_box").input(text).run()
        click(at, "Predict")
        assert at.session_state["run_number"] == runs
        assert not at.exception


def test_a_half_written_correction_survives_pasting_the_id_and_coming_back(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0}))
    at = run("Feedback")
    at.selectbox(key="correct_label_box").set_value(INTENT).run()
    at.text_input(key="feedback_id_box").input(PID).run()
    assert at.selectbox(key="correct_label_box").value == INTENT
    at.text_input(key="feedback_id_box").input("f" * 32).run()
    assert at.selectbox(key="correct_label_box").value is None


def test_the_model_answer_is_not_saved_as_a_correction_and_a_saved_one_leads_back(monkeypatch):
    calls = []

    def post(url, **kw):
        if url.endswith("/feedback"):
            calls.append(kw["json"])
            return reply({"feedback_id": "f1"})
        return reply(prediction())

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0}))
    at = run("Inference")
    at.text_area(key="message_box").input("where is my card").run()
    click(at, "Predict")
    click(at, "Wrong intent? Correct it")
    at.selectbox(key="correct_label_box").set_value(INTENT).run()
    click(at, "Submit Feedback")
    assert "already said" in words(at.warning)
    at.selectbox(key="correct_label_box").set_value((0, LABEL_NAMES[0])).run()
    click(at, "Submit Feedback")
    assert len(calls) == 1
    click(at, "Back to results")
    assert at.session_state["page"] == "Inference"


def test_an_example_never_replaces_typed_text():
    at = run("Inference")
    at.text_area(key="message_box").input("my own words").run()
    click(at, "Card not arrived")
    assert at.text_area(key="message_box").value == "my own words"
    assert "Press Clear" in words(at.info)


def test_clear_empties_the_box_so_an_example_goes_in():
    at = run("Inference")
    at.text_area(key="message_box").input("my own words").run()
    click(at, "Clear")
    assert at.text_area(key="message_box").value == ""
    click(at, "Card not arrived")
    assert at.text_area(key="message_box").value == options.SAMPLE_MESSAGES["Card not arrived"]


def test_a_correction_is_recorded_before_a_second_click_can_stop_the_run(monkeypatch):
    class Stopped(contextlib.AbstractContextManager):
        def __init__(self, *args, **kwargs):
            pass

        def __exit__(self, *exc):
            if exc[0] is None:
                raise RuntimeError("the second click arrived")

    monkeypatch.setattr(httpx, "post", lambda url, **kw: reply({"feedback_id": "f1"}))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0}))
    at = run("Feedback")
    at.text_input(key="feedback_id_box").input(PID).run()
    at.selectbox(key="correct_label_box").set_value(INTENT).run()
    monkeypatch.setattr(st, "spinner", Stopped)
    click(at, "Submit Feedback")
    assert len(at.session_state["saved"]) == 1


def test_the_arrival_script_keeps_its_names_to_itself():
    script = page_scripts.ARRIVE.format(turn=1, to_results="false")
    body = [line for line in script.splitlines()[1:-1] if not line.startswith("//")]
    assert body[0] == "{" and body[-1] == "}"


def test_the_template_comes_back_through_the_upload():
    data = options.TEMPLATE_CSV.encode("utf-8-sig")
    assert intake.messages_from_file("messages_template.csv", data) == [
        "My card has not arrived yet",
        "How do I change my PIN?",
    ]


def test_the_results_show_which_intent_each_row_was_corrected_to(monkeypatch):
    def post(url, **kw):
        return reply({"feedback_id": "f1"} if url.endswith("/feedback") else prediction())

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0}))
    at = run("Inference")
    at.text_area(key="message_box").input("where is my card").run()
    click(at, "Predict")
    click(at, "Wrong intent? Correct it")
    at.selectbox(key="correct_label_box").set_value((0, LABEL_NAMES[0])).run()
    click(at, "Submit Feedback")
    assert at.session_state["corrected_to"] == {PID: LABEL_NAMES[0]}
    table = answers.results_table([{"text": "where is my card", **prediction()}], {PID: LABEL_NAMES[0]})
    assert table.iloc[0]["corrected to"] == LABEL_NAMES[0]


def explainability_from(directory):
    from pathlib import Path

    import options
    import page_explainability

    options.explainability_dir = lambda *_: Path(directory)
    page_explainability.page_explainability()


def test_intents_keyed_by_number_are_listed_by_name(tmp_path, monkeypatch):
    monkeypatch.setattr(options, "explainability_dir", options.explainability_dir)  # put back after the test
    (tmp_path / "top_features_per_class.json").write_text('{"11": [{"feature": "card", "importance": 0.5}]}')
    at = AppTest.from_function(explainability_from, args=(str(tmp_path),), default_timeout=60).run()
    assert not at.exception, at.exception
    name = LABEL_NAMES[11]
    assert at.selectbox[0].options == [shared.readable(name)]


def test_a_missing_model_says_how_to_get_one():
    request = httpx.Request("POST", "http://localhost:8000/predict")
    error = httpx.HTTPStatusError("503", request=request, response=httpx.Response(503, request=request))
    said = shared.plain_error(error)
    assert (
        "no model" in said
        and "download_model.py" in said
        and "ml.data.load_data" in said
        and "ml.training.train" in said
    )


def test_downloaded_text_cannot_run_as_a_spreadsheet_formula():
    for text in ("=HYPERLINK(1)", "@MyBank where is my card", "+44-7000", "- my card"):
        assert intake.spreadsheet_safe(text) == "'" + text
    assert intake.spreadsheet_safe("where is my card") == "where is my card"
    assert intake.spreadsheet_safe(-0.5) == -0.5


def test_a_signed_number_comes_back_as_it_went_in():
    for number in ("-45.00", "-1200", "+639171234567", "+63 917 123 4563", "-1,200.50"):
        assert intake.spreadsheet_safe(number) == number
    for formula in ("-1+1", "-2*3", "+1)", "-1\n=2"):
        assert intake.spreadsheet_safe(formula) == "'" + formula


def test_a_lone_carriage_return_cannot_start_a_new_cell():
    assert intake.spreadsheet_safe("hello\r=1+1") == "hello\n=1+1"
    assert intake.spreadsheet_safe("a\r\nb") == "a\nb"
    assert intake.spreadsheet_safe("\r=1+1") == "'\n=1+1"


def test_a_file_column_never_takes_the_name_of_another():
    data = b"text,intent,file intent\nfirst,x,y\n"
    _, others = intake.read_upload("a.csv", data)
    rows = [{**prediction(confidence=0.9), "text": "first"}]

    complete = intake.with_file_columns(answers.results_table(rows), others)

    assert len(set(complete.columns)) == len(complete.columns)
    assert list(complete.columns[-2:]) == ["file intent", "file file intent"]


def test_a_csv_gets_its_other_columns_back_beside_the_right_answers():
    data = b"ticket,text,intent\n7,first,x\n8,,y\n9,=second,z\n"
    messages, others = intake.read_upload("a.csv", data)
    assert messages == ["first", "=second"]
    rows = [{**prediction(confidence=0.9), "text": "first"}, {**prediction(confidence=0.2), "text": "=second"}]

    complete = intake.with_file_columns(answers.results_table(rows), others)

    assert list(complete["message"]) == ["=second", "first"]  # least sure first
    assert list(complete["ticket"]) == ["9", "7"]
    assert list(complete["file intent"]) == ["z", "x"]


def test_a_refused_run_is_also_said_in_a_toast():
    at = run("Inference")
    next(b for b in at.button if b.label == "Predict").click().run()
    assert at.warning and at.toast[0].value == at.warning[0].value


def test_a_reply_to_feedback_is_also_said_in_a_toast():
    at = run("Feedback")
    next(b for b in at.button if b.label == "Submit Feedback").click().run()

    assert at.warning and at.toast[0].value == at.warning[0].value


def test_a_certain_answer_never_reads_as_a_flat_hundred():
    assert ">99.9% (high)" in shared.confidence_bar_html(0.99999).replace("&gt;", ">")
    row = {"label": 11, "label_name": "card_arrival", "confidence": 0.99999, "text": "x", "prediction_id": "a" * 32}
    assert list(answers.results_table([row])["confidence %"]) == [99.9]


def test_a_refused_explanation_says_why(monkeypatch):
    request = httpx.Request("POST", "http://localhost:8000/predict/explain")
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(429, request=request))
    state = {}
    monkeypatch.setattr(app.st, "session_state", state)

    assert answers.words_behind("twice") == ([], 0)
    assert state["words_busy"] is True


def place_of_clear(at) -> int:
    def holds(node) -> bool:
        if getattr(node, "type", "") == "button" and node.label == "Clear":
            return True
        return any(holds(child) for child in getattr(node, "children", {}).values())

    return next(i for i, node in sorted(at.main.children.items()) if holds(node))


def test_a_note_never_moves_the_clear_button_from_under_the_focus():
    at = run("Inference")
    place = place_of_clear(at)

    at.text_area(key="message_box").set_value("first line\nsecond line").run()
    assert "read as one message" in words(at.caption) and place_of_clear(at) == place

    at.button(key="sample_Exchange rate").click().run()
    assert "Press Clear" in words(at.info) and place_of_clear(at) == place


def test_back_picks_the_page_the_address_names_without_adding_history():
    script = page_scripts.MENU_FOCUS
    assert "addEventListener('popstate'" in script
    at = run("Inference")
    assert any("popstate" in str(node.proto) for node in at.sidebar if node.type == "html")


BACK_HARNESS = """
const script = process.argv[1];
const code = script.slice(script.indexOf('let returned'), script.lastIndexOf('}\\n</script>'));
const log = [];
const history = { pushState: (s, t, url) => log.push(url) };
const heard = {};
const window = { addEventListener: (name, fn) => { heard[name] = fn; } };
const location = { href: 'http://app/?page=Overview', search: '?page=Overview' };
const item = (name, checked) => ({ textContent: name, click() {}, querySelector: () => ({ checked }) });
const document = { querySelectorAll: () => [item('Overview', false), item('Feedback', true)] };
new Function('history', 'window', 'location', 'document', code)(history, window, location, document);
for (const step of process.argv.slice(2)) {
  const [kind, value] = step.split(':');
  if (kind === 'back') heard.popstate();
  else if (kind === 'write') history.pushState(null, '', value);
  else heard[kind]({ isTrusted: value !== 'scripted' });
}
console.log(JSON.stringify(log));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page script")
@pytest.mark.parametrize(
    "steps, written",
    [
        (["write:a"], ["a"]),
        (["back", "write:a", "back", "write:b", "write:c"], []),  # quick presses: late writes add nothing
        (["back", "pointerdown", "write:a"], ["a"]),
        (["back", "keydown", "write:a"], ["a"]),
        (["back", "click", "write:a"], ["a"]),  # a screen reader may send nothing but the click
        (["back", "click:scripted", "write:a"], []),
        (["keydown", "back", "write:a"], []),  # Alt and Left arrive before the page hears of it
    ],
)
def test_after_back_nothing_joins_history_until_the_visitor_acts(steps, written):
    command = ["node", "-e", BACK_HARNESS, "--", page_scripts.MENU_FOCUS, *steps]
    ran = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)  # noqa: S603
    assert json.loads(ran.stdout) == written


@pytest.mark.parametrize(
    "in_process, arrived_with, address",
    [
        (False, {}, {"page": "Overview"}),
        (False, {"page": "Inference"}, {"page": "Overview"}),
        (True, {}, {}),
        (True, {"page": "Inference"}, {}),  # a shared link's page goes once another is opened
        (True, {"page": "Overview"}, {"page": "Overview"}),
    ],
)
def test_only_the_two_process_dashboard_writes_the_page_into_the_address(
    monkeypatch, in_process, arrived_with, address
):
    page = SimpleNamespace(query_params=dict(arrived_with), session_state={"page": "Overview"})
    monkeypatch.setattr(shared, "st", page)
    monkeypatch.setenv("IN_PROCESS_MODEL", "1" if in_process else "0")
    shared.remember_page()
    assert page.query_params == address


@pytest.mark.parametrize(
    "text, count",
    [("Message Text\nmy card is lost\n", 1), ("customer_message\nmy card is lost\n", 1), ("my card is lost\n", 1)],
)
def test_a_heading_is_never_classified(text, count):
    assert len(intake.read_upload("a.csv", text.encode())[0]) == count


@pytest.mark.parametrize(
    "name, data, says",
    [
        ("a.csv", b"Ticket;Description;Status\n1;card lost;open\n2;pin forgot;open\n", "semicolons"),
        ("a.csv", b"Ref;Notes\n1;card lost\n", "semicolons"),
        ("a.csv", b"", "empty"),
        ("a.xlsx", b"PK", "Excel"),
        ("a.txt", b"x" * (2 * 1024 * 1024 + 1), "over 2 MB"),
    ],
)
def test_a_file_that_cannot_be_used_says_why(name, data, says):
    with pytest.raises(ValueError, match=says):
        intake.read_upload(name, data)


def test_clear_takes_the_answer_off_the_screen(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(500, request=httpx.Request("POST", url)))
    at = run("Inference")
    at.session_state["results"] = [{"label_name": "card_arrival", "confidence": 0.9, "prediction_id": PID, "text": "x"}]
    at.run()
    assert any(m.label == "Intent" for m in at.metric)
    click(at, "Clear")
    assert not any(m.label == "Intent" for m in at.metric)


def test_a_phone_gets_columns_that_fit_intent_and_message_on_one_screen():
    from dashboard.answers import result_widths

    phone = result_widths("Mozilla/5.0 (Linux; Android 14) Chrome/126 Mobile Safari/537.36")
    desktop = result_widths("Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126 Safari/537.36")
    # The narrowest phone the page is checked at is 360px: its table is about 330px, less 35 for the tick box.
    assert phone["intent"]["width"] + phone["message"]["width"] <= 295
    assert desktop["intent"]["width"] == 255 and desktop["message"]["width"] == "medium"


def test_a_csv_saved_by_excel_in_the_windows_encoding_is_read():
    saved = "text\nI was charged \u00a325\nWhy can\u2019t I see my card\n".encode("cp1252")
    assert intake.messages_from_file("a.csv", saved) == ["I was charged \u00a325", "Why can\u2019t I see my card"]
    for junk in (b"text\n\x01\x02\xa3", "text\ncaf\u00e9\n".encode("utf-16")):
        with pytest.raises(ValueError, match="Save it as UTF-8"):
            intake.messages_from_file("a.csv", junk)


@pytest.mark.parametrize("one_process", [True, False])
def test_only_the_one_process_demo_records_its_own_page_entries(monkeypatch, one_process):
    from dashboard import page_scripts

    written = []
    monkeypatch.setattr(page_scripts, "in_process", lambda: one_process)
    monkeypatch.setattr(page_scripts.st, "session_state", {"page": "Monitoring", "page_turns": 2})
    monkeypatch.setattr(page_scripts.st, "html", lambda body, **kw: written.append(body))
    page_scripts.arrive_on_new_page()
    own = [body for body in written if "areteusPage" in body]
    assert len(own) == (1 if one_process else 0)
    assert not own or 'history.pushState({areteusPage: "Monitoring"}' in own[0]


def test_the_hosting_page_is_not_told_about_a_back_press(tmp_path):
    """The script itself is run, against stand-ins for the two windows."""
    import shutil
    import subprocess

    from dashboard import page_scripts

    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    assert page_scripts.HOLD_BACK in page_scripts.MENU_FOCUS
    script = tmp_path / "hold.js"
    script.write_text(
        "const sent = [];\n"
        "const window = { parent: { postMessage: (m) => sent.push(m.type) }, event: undefined };\n"
        "const history = { state: { areteusPage: 'Overview' } };\n"
        + page_scripts.HOLD_BACK
        + "const say = (type, during) => { window.event = during; window.parent.postMessage({ type }); };\n"
        "say('SET_QUERY_PARAM', { type: 'popstate' });\n"
        "say('SET_PAGE_TITLE', { type: 'popstate' });\n"
        "say('SET_QUERY_PARAM', { type: 'click' });\n"
        "say('SET_QUERY_PARAM', undefined);\n"
        "console.log(sent.join(','));\n",
        encoding="utf-8",
    )
    run = subprocess.run([node, str(script)], capture_output=True, encoding="utf-8", check=True, timeout=60)  # noqa: S603
    assert run.stdout.strip() == "SET_PAGE_TITLE,SET_QUERY_PARAM,SET_QUERY_PARAM"


def test_a_csv_with_far_too_many_columns_is_refused_before_it_is_parsed():
    wide = b"text" + b"," * 100_000 + b"\nhi" + b"," * 100_000 + b"\n"
    began = time.monotonic()
    with pytest.raises(ValueError, match="over 200 columns"):
        intake.read_upload("a.csv", wide)
    with pytest.raises(ValueError, match="over 200 columns"):
        intake.read_upload("a.csv", b"text\nhi" + b"," * 100_000 + b"\n")
    assert time.monotonic() - began < 2
    assert intake.messages_from_file("a.csv", b"text" + b",c" * 199 + b"\nhi" + b"," * 199 + b"\n") == ["hi"]


@pytest.mark.parametrize(
    "data",
    [
        b"id;message\n1;card lost\n2;Hi, where is my PIN\n",
        b"id;message\n1;Hi, where is my PIN\n",
        b"nr;tekst\n1;card lost\n2;Hi, where is my PIN\n",
        b"nr\ttekst\n1\tHi, where is my PIN\n",
    ],
)
def test_a_semicolon_or_tab_file_with_commas_in_its_messages_is_named_as_that(data):
    with pytest.raises(ValueError, match="split by semicolons or tabs"):
        intake.read_upload("a.csv", data)


def test_the_model_advice_names_the_file_the_model_is_loaded_from(monkeypatch):
    monkeypatch.setattr(shared, "in_process", lambda: True)
    assert "ml/models/onnx/int8/model.onnx" in shared.plain_error(OSError("damaged"))


def test_neither_config_shows_a_visitor_paths_from_the_server():
    root = Path(__file__).resolve().parents[2]
    for config in ("dashboard/.streamlit/config.toml", "hosted/.streamlit/config.toml"):
        assert 'showErrorDetails = "type"' in (root / config).read_text(encoding="utf-8"), config


def test_a_pressed_example_brings_predict_into_view_once():
    at = run("Inference")
    assert "show_predict" not in at.session_state
    at.button(key="sample_Exchange rate").click().run()
    assert at.session_state["example_presses"] == 1
    assert "show_predict" not in at.session_state  # used up by this run, so typing does not scroll again
    assert "scrollIntoView" in page_scripts.SHOW_PREDICT.format(run=1)


def test_a_file_that_is_no_longer_in_the_box_is_named_not_answered_with_type_a_message():
    at = run("Inference")
    at.session_state["file_name"] = "batch.csv"
    next(b for b in at.button if b.label == "Predict").click().run()
    assert "batch.csv" in words(at.warning)
    assert "no longer in the file box" in words(at.warning)
    next(b for b in at.button if b.label == "Clear").click().run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert "Please type or paste a message first" in words(at.warning)


def test_the_drift_report_is_sent_only_when_its_tab_is_open():
    source = (Path(__file__).resolve().parents[1] / "page_explainability.py").read_text(encoding="utf-8")
    assert "if drift.open:" in source
    assert not any(e.proto.url or e.proto.srcdoc for e in run("Explainability").get("iframe"))
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["page"] = "Explainability"
    at.session_state["explain_tab"] = "Drift report"
    at.run()
    assert not at.exception
    assert "Download the report" in [b.proto.label for b in at.get("download_button")]


def test_the_per_intent_table_can_be_sorted_without_pressing_a_column():
    at = run("Overview")
    box = at.selectbox(key="per_class_sort")
    assert box.value == "Lowest F1 first"
    assert at.dataframe[-1].value["f1-score"].is_monotonic_increasing
    box.select("Highest F1 first").run()
    assert at.dataframe[-1].value["f1-score"].is_monotonic_decreasing
    at.selectbox(key="per_class_sort").select("Intent name, A to Z").run()
    assert at.dataframe[-1].value.iloc[:, 0].str.lower().is_monotonic_increasing
    assert not at.exception


def test_every_picture_can_be_downloaded_to_zoom():
    for page in ("Overview", "Model Comparison", "Explainability"):
        at = run(page)
        labels = [b.proto.label for b in at.get("download_button")]
        assert "Download the picture" in labels, page


def test_the_phone_fixes_are_in_the_page():
    dashboard = Path(__file__).resolve().parents[1]
    css = (dashboard / "css" / "custom.css").read_text(encoding="utf-8")
    assert "display: none !important;" in css.split("button kbd,")[1].split("}")[0]
    assert ".modebar-btn path" in css
    assert "input:checked" in page_scripts.KEEP_FOCUS  # a tap on the open page puts the menu away
    report = (dashboard / "page_explainability.py").read_text(encoding="utf-8")
    assert ".draglayer *" in report and "max-width:calc(100vw - 82px)" in report


def test_a_dropped_file_is_said_once_before_the_text_left_in_the_box_is_used():
    at = run("Inference")
    at.text_area(key="message_box").input("draft in box").run()
    at.session_state["file_name"] = "list.csv"
    next(b for b in at.button if b.label == "Predict").click().run()
    assert "list.csv" in words(at.warning)
    assert "press Predict again to classify the message box" in words(at.warning)
    next(b for b in at.button if b.label == "Predict").click().run()
    assert "list.csv" not in words(at.warning)


def test_the_file_named_is_the_one_last_added_and_taking_it_out_forgets_it(monkeypatch):
    import page_inference

    state = {"upload_0": SimpleNamespace(name="february.csv")}
    monkeypatch.setattr(page_inference.st, "session_state", state)
    page_inference.note_file("upload_0")
    assert state["file_name"] == "february.csv"
    state["upload_0"] = None
    page_inference.note_file("upload_0")
    assert state["file_name"] is None


def test_arrow_keys_on_the_tabs_get_their_focus_back():
    from page_scripts import KEEP_FOCUS

    assert """[role="tab"][aria-selected="true"]""" in KEEP_FOCUS
    assert "pointerdown" in KEEP_FOCUS


@pytest.mark.parametrize("here", [True, False])
def test_picking_the_models_own_intent_takes_back_a_wrong_correction(monkeypatch, here):
    sent = []
    monkeypatch.setenv("IN_PROCESS_MODEL", "1" if here else "0")
    monkeypatch.setattr(httpx, "post", lambda url, **kw: (sent.append(kw["json"]), reply({"feedback_id": "f"}))[1])
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0}))
    right, wrong = (0, LABEL_NAMES[0]), (1, LABEL_NAMES[1])
    at = run("Feedback")
    at.session_state["results"] = [{"prediction_id": PID, "label": right[0], "label_name": right[1], "text": "a"}]
    at.session_state["issued"] = {PID}
    at.text_input(key="feedback_id_box").input(PID).run()
    at.selectbox(key="correct_label_box").set_value(wrong).run()
    click(at, "Submit Feedback")
    assert at.session_state["corrected_to"] == {PID: wrong[1]}
    at.selectbox(key="correct_label_box").set_value(right).run()
    click(at, "Submit Feedback")
    assert not at.exception, at.exception
    assert at.session_state["corrected_to"] == {}
    assert "nothing to correct" not in words(at.warning)
    assert "Back to results" in [b.label for b in at.button]
    assert len(sent) == (0 if here else 2)


def test_an_older_answers_correction_can_be_taken_back(monkeypatch):
    monkeypatch.setenv("IN_PROCESS_MODEL", "1")
    at = run("Feedback")
    at.session_state["issued"] = {PID}
    at.session_state["model_said"] = {PID: LABEL_NAMES[0]}  # asked for earlier, no longer among the results
    at.text_input(key="feedback_id_box").input(PID).run()
    at.selectbox(key="correct_label_box").set_value((1, LABEL_NAMES[1])).run()
    click(at, "Submit Feedback")
    at.selectbox(key="correct_label_box").set_value((0, LABEL_NAMES[0])).run()
    click(at, "Submit Feedback")
    assert not at.exception, at.exception
    assert at.session_state["corrected_to"] == {}


@pytest.mark.parametrize(
    ("order", "beside_the_name"),
    [("Lowest precision first", "precision"), ("Lowest recall first", "recall"), ("Intent name, A to Z", "f1-score")],
)
def test_the_column_sorted_by_sits_beside_the_name(order, beside_the_name):
    at = run("Overview")
    at.selectbox(key="per_class_sort").set_value(order).run()
    assert not at.exception, at.exception
    orders = [list(table.proto.column_order) for table in at.dataframe]
    per_intent = next(columns for columns in orders if "recall" in columns)
    assert per_intent[1] == beside_the_name
    assert sorted(per_intent[1:]) == ["f1-score", "precision", "recall", "support"]


def test_a_rows_correction_is_said_and_only_when_there_is_one(monkeypatch):
    said = []
    monkeypatch.setattr(answers.st, "session_state", {"corrected_to": {PID: LABEL_NAMES[0]}})
    monkeypatch.setattr(answers.st, "caption", said.append)
    answers.show_correction(PID)
    answers.show_correction("f" * 32)
    assert said == [f"You corrected this to: {answers.readable(LABEL_NAMES[0])}."]


def test_each_choice_of_order_starts_a_new_table():
    at = run("Overview")
    for turn, order in enumerate(("Lowest recall first", "Intent name, A to Z"), 1):
        at.selectbox(key="per_class_sort").set_value(order).run()
        assert not at.exception, at.exception
        assert at.session_state["sorts"] == turn


def test_a_correction_whose_reply_was_lost_can_be_taken_back(monkeypatch):
    sent = []

    def post(url, **kw):
        sent.append(kw["json"]["correct_label"])
        if len(sent) == 1:
            raise httpx.ReadTimeout("saved, but the reply never came")
        return reply({"feedback_id": "f"})

    monkeypatch.setenv("IN_PROCESS_MODEL", "0")
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 0}))
    at = run("Feedback")
    at.session_state["model_said"] = {PID: LABEL_NAMES[0]}
    at.text_input(key="feedback_id_box").input(PID).run()
    at.selectbox(key="correct_label_box").set_value((1, LABEL_NAMES[1])).run()
    click(at, "Submit Feedback")
    at.selectbox(key="correct_label_box").set_value((0, LABEL_NAMES[0])).run()
    click(at, "Submit Feedback")
    assert not at.exception, at.exception
    assert sent == [1, 0]
    assert "nothing to correct" not in words(at.warning)


def test_an_earlier_choice_is_sent_again_after_a_lost_reply(monkeypatch):
    sent = []

    def post(url, **kw):
        sent.append(kw["json"]["correct_label"])
        if len(sent) == 2:
            raise httpx.ReadTimeout("saved, but the reply never came")
        return reply({"feedback_id": "f"})

    monkeypatch.setenv("IN_PROCESS_MODEL", "0")
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 1}))
    at = run("Feedback")
    at.text_input(key="feedback_id_box").input(PID).run()
    for label in (1, 2, 1):
        at.selectbox(key="correct_label_box").set_value((label, LABEL_NAMES[label])).run()
        click(at, "Submit Feedback")
    assert not at.exception, at.exception
    assert sent == [1, 2, 1]
    click(at, "Submit Feedback")  # answered now, so the same choice is not sent twice
    assert sent == [1, 2, 1]


def click_during(post):
    """Another click arriving while `post` waits: Streamlit stops the run as the spinner closes."""

    def waiting(url, **kw):
        ctx = get_script_run_ctx()
        ctx.script_requests.request_rerun(
            RerunData(query_string=ctx.query_string, page_script_hash=ctx.page_script_hash)
        )
        return post(url, **kw)

    return waiting


@pytest.mark.parametrize("lost", [False, True])
def test_a_click_during_the_send_does_not_hide_what_was_saved(monkeypatch, lost):
    sent = []

    def post(url, **kw):
        sent.append(kw["json"]["correct_label"])
        if lost and len(sent) == 1:
            raise httpx.ReadTimeout("saved, but the reply never came")
        return reply({"feedback_id": "f"})

    monkeypatch.setenv("IN_PROCESS_MODEL", "0")
    monkeypatch.setattr(httpx, "post", click_during(post))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: reply({"total_corrections": 1}))
    at = run("Feedback")
    at.session_state["model_said"] = {PID: LABEL_NAMES[0]}
    at.text_input(key="feedback_id_box").input(PID).run()
    at.selectbox(key="correct_label_box").set_value((1, LABEL_NAMES[1])).run()
    click(at, "Submit Feedback")
    monkeypatch.setattr(httpx, "post", post)
    at.selectbox(key="correct_label_box").set_value((0, LABEL_NAMES[0])).run()
    click(at, "Submit Feedback")
    assert not at.exception, at.exception
    assert sent == [1, 0]
    assert "nothing to correct" not in words(at.warning)
