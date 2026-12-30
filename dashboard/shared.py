"""Loading the saved reports and the small pieces several pages show."""

from __future__ import annotations

import html
import importlib.util
import json
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st
from intake import spreadsheet_safe
from loguru import logger
from options import METRIC_KEYS, PROJECT_ROOT, PUBLISHED, TRAIN, artifacts_dir, baseline_dir, in_process, modernbert_dir


def load_json(path: Path) -> dict | list | None:
    """Load a JSON file. None if it is missing; a plain message and None if it cannot be read."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.error(f"Unreadable report file {path}: {exc}")
        st.error(f"{path.name} is damaged and could not be read. Delete it and run the step that made it again.")
        return None


def load_csv(path: Path) -> pd.DataFrame | None:
    """Load a CSV file. None if it is missing; a plain message and None if it cannot be read."""
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.error(f"Unreadable report file {path}: {exc}")
        st.error(f"{path.name} is damaged and could not be read. Delete it and run the step that made it again.")
        return None


def load_metrics() -> dict | None:
    """ModernBERT's saved test scores, or None with a plain message when the file holds something else."""
    path = modernbert_dir() / "test_metrics.json"
    data = load_json(path)
    if data is None:
        return None
    if isinstance(data, dict) and holds_scores(data):
        return data
    st.error(f"{path.name} does not hold the expected scores. Run the step that made it again.")
    return None


def holds_scores(entry: object) -> bool:
    """Accuracy and macro F1, and every score that is there is a number."""
    if not isinstance(entry, dict) or not {"accuracy", "f1_macro"} <= entry.keys():
        return False
    return all(isinstance(entry.get(key, 0), int | float) for key in METRIC_KEYS)


def number(value: object) -> float | None:
    return value if isinstance(value, int | float) else None


def show_image(path: Path | str, **kwargs) -> None:
    """A saved picture, or a plain message when the file is not one."""
    try:
        st.image(str(path), **kwargs)
        # Full screen is barely wider than a phone's page, so the picture itself can be taken away and zoomed.
        picture = Path(path)
        st.download_button(
            "Download the picture", picture.read_bytes(), picture.name, "image/png", key=f"picture_{picture}"
        )
    except OSError as exc:  # Pillow raises a kind of OSError for a file it cannot read as a picture
        logger.error(f"Unreadable picture {path}: {exc}")
        st.error(f"{Path(path).name} is damaged and could not be shown. Delete it and run the step that made it again.")


def robustness() -> dict:
    """What ml.training.robustness measured on the served model. Empty when the file does not say."""
    data = load_json(PUBLISHED / "robustness.json")
    if not isinstance(data, dict):
        return {}
    accuracy, line = data.get("accuracy"), data.get("review_line")
    if not isinstance(accuracy, dict) or not isinstance(line, dict):
        return {}
    measured = [accuracy.get(key) for key in ("as_written", "one_typo", "two_typos", "all_capitals_as_served")]
    measured += [line.get(key) for key in ("threshold", "share_marked", "accuracy_unmarked", "errors_marked")]
    return data if all(number(value) is not None for value in measured) else {}


def show_limits() -> None:
    """Where the served model is weaker than its headline score."""
    measured = robustness()
    if not measured:
        return
    st.subheader("Limits of the Served Model", anchor=False)
    cases = {
        "As written": "as_written",
        "One typo": "one_typo",
        "Two typos": "two_typos",
        "All capitals": "all_capitals_as_served",
    }
    for column, (title, key) in zip(st.columns(len(cases)), cases.items(), strict=True):
        with column:
            st.metric(title, f"{measured['accuracy'][key] * 100:.1f}%")
    line = measured["review_line"]
    st.caption(
        f"Answers under {line['threshold']:.0%} sure are marked for review. On the test set that marks "
        f"{line['share_marked']:.1%} of messages and catches {line['errors_marked']:.0%} of the mistakes. "
        f"The unmarked ones are {line['accuracy_unmarked']:.1%} right."
    )


def show_confused_pairs() -> None:
    """The mix ups behind the confusion matrix, which is too small to read cell by cell."""
    saved = robustness().get("confused_pairs")
    shown = {"true", "predicted", "count", "example"}
    pairs = [p for p in saved if isinstance(p, dict) and shown <= p.keys()] if isinstance(saved, list) else []
    if not pairs:
        return
    st.caption("The most common mix ups of the served model, each with one real test message.")
    st.table(
        [
            {
                "true intent": readable(p["true"]),
                "taken for": readable(p["predicted"]),
                "times": p["count"],
                "example": p["example"],
            }
            for p in pairs
        ],
        hide_index=True,
        alt="The commonest wrong answers: the true intent, the intent it was taken for, how often, and an example",
    )


def notebook_state(what: str) -> None:
    """For the two files only the training notebook writes."""
    st.info(
        f"No {what} yet. These come from notebooks/kaggle_train.py: run it with make train-notebook or on Kaggle, copy "
        "test_metrics.json, training_history.csv, test_confusion_matrix.png and test_per_class_report.csv "
        "into artifacts/modernbert, then reload the page."
    )


def empty_state(what: str, command: str) -> None:
    """Say what is missing from the screen and the one command that fills it."""
    st.info(
        f"No {what} yet. To add this, run these in the project folder, in order, skipping any already done, "
        "then reload the page."
    )
    st.code(command, language="bash")


def confidence_word(confidence: float) -> str:
    """The word shown beside the colour, so colour is never the only signal."""
    if confidence >= 0.8:
        return "high"
    if confidence >= 0.5:
        return "medium"
    return "low"


def confidence_bar_html(confidence: float) -> str:
    """Return HTML for a styled confidence bar."""
    pct = confidence * 100
    word = confidence_word(confidence)
    shown = percent(confidence)  # the same text as the figure above the bar
    spoken = shown.replace("%", " percent").replace(">", "over ")
    return (
        f'<div class="confidence-bar" role="img" aria-label="Confidence {spoken}, {word}">'
        f'<div class="confidence-bar-fill confidence-{word}" style="width:{pct:.1f}%"></div>'
        f'<span class="confidence-label">{html.escape(shown)} ({word})</span>'
        f"</div>"
    )


def say(show, message: str) -> None:
    """Show a reply in its place and as a toast, since its place can be off the screen."""
    show(message)
    st.toast(message, duration="long")


def download_table(df: pd.DataFrame, file_name: str, key: str) -> None:
    """Offer the table on screen as a CSV file."""
    data = df.map(spreadsheet_safe).to_csv(index=False).encode("utf-8-sig")
    st.download_button("Download as CSV", data, file_name, "text/csv", key=f"download_{key}")


def plain_error(exc: Exception) -> str:
    """A failed API call as one sentence a person can act on."""
    if in_process() and isinstance(exc, (OSError, ValueError)):  # the download or the model file
        return (
            "The model could not be loaded. Try again in a minute. Running it yourself? "
            "Delete ml/models/onnx/int8/model.onnx and it is downloaded again."
        )
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code == 429:
            return "The API is receiving too many requests. Wait a minute, then try again."
        if code == 422:
            return "The API did not accept that input. Check the message and the ID, then try again."
        if code == 404:
            return "The API does not know that address. Check that API_URL points at the AreteusML backend."
        if code == 503 and "/predict" in exc.request.url.path:
            data_step, train_step = TRAIN.split("\n")
            return (
                "The API has no model yet. In the project folder run `python3 scripts/download_model.py` "
                f"(`python` on Windows), or train your own with `{data_step}` and then `{train_step}`. Then try again."
            )
        return "The API had a problem with that request. Try again, and check its log if it keeps happening."
    if isinstance(exc, ValueError):
        return "That address answered with something unexpected. Check that API_URL points at the AreteusML backend."
    if isinstance(exc, httpx.TimeoutException):
        try:
            path = exc.request.url.path
        except RuntimeError:  # a timeout raised without its request
            path = ""
        if "/predict" in path or not path:
            return "The API took longer than a minute to answer. Try again; send a long list in parts."
        return "The API is slow and did not answer in time. Try again in a moment."
    return "Could not reach the API. Start the backend (uv run uvicorn backend.app.main:app), then try again."


def read_reply(resp: httpx.Response) -> dict:
    """The reply's JSON object. ValueError for HTML, a list or anything else."""
    body = resp.json()
    if not isinstance(body, dict):
        raise ValueError("the reply is not a JSON object")
    return body


def load_benchmarks() -> dict:
    """Latency and served model scores from the ONNX export step. Empty when it has not run."""
    data = load_json(artifacts_dir() / "benchmark_results.json")
    return data if isinstance(data, dict) else {}


def comparison_rows(baseline_names: list[str]) -> list[dict]:
    """One row per model that has saved scores. Nothing is typed in: no file, no row."""
    saved = load_json(baseline_dir() / "baseline_metrics.json")
    saved = saved if isinstance(saved, dict) else {}
    named = [name for name in baseline_names if name in saved]
    if not all(holds_scores(saved[name]) for name in named):
        st.error("baseline_metrics.json does not hold the expected scores. Run the step that made it again.")
    rows = [
        {
            "model": name,
            "accuracy": saved[name]["accuracy"],
            "f1_macro": saved[name]["f1_macro"],
            "latency_ms": number(saved[name].get("latency_ms")),
        }
        for name in named
        if holds_scores(saved[name])
    ]
    modernbert = load_metrics()
    # One model per card: the served copy's score goes with the served copy's time
    served = served_scores()
    if served:
        rows.append({"model": "ModernBERT INT8", **served, "latency_ms": number(load_benchmarks().get("onnx_int8_ms"))})
    elif modernbert:
        rows.append(
            {
                "model": "ModernBERT",
                "accuracy": modernbert["accuracy"],
                "f1_macro": modernbert["f1_macro"],
                "latency_ms": None,
            }
        )
    return rows


def latency_text(latency_ms: float | None) -> str:
    return "" if latency_ms is None else f", {latency_ms:.1f} ms a message"


def served_scores() -> dict:
    """Accuracy and macro F1 of the INT8 copy. Empty when the export step did not measure both."""
    served = load_benchmarks().get("onnx_int8_test")
    if not isinstance(served, dict):
        return {}
    keys = ("accuracy", "f1_macro")
    return {key: served[key] for key in keys} if all(number(served.get(key)) is not None for key in keys) else {}


def readable(name: str) -> str:
    """An intent name as words, so a long one wraps between words and not inside them."""
    words = str(name).replace("_", " ").rstrip("?")
    return words[:1].upper() + words[1:]


def percent(confidence: float) -> str:
    """One decimal, and never a flat 100.0% for an answer that is not certain."""
    return ">99.9%" if confidence >= 0.9995 else f"{confidence * 100:.1f}%"


def label_names() -> list[tuple[int, str]]:
    """The intent names from the training code, when it is present."""
    path = PROJECT_ROOT / "ml" / "training" / "labels.py"
    if not path.exists():
        return []
    spec = importlib.util.spec_from_file_location("labels", path)
    if spec is None or spec.loader is None:
        return []
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(enumerate(module.LABEL_NAMES))


def remember_page() -> None:
    """Keep the open page in the address, so a reload comes back to it."""
    # The one process demo runs inside a host page that adds its own history entry for every address change,
    # so Back would need several presses for each page opened. It only takes out a page that a shared link
    # put there, once another is opened: left in, a reload would jump back to it.
    if not in_process():
        st.query_params["page"] = st.session_state["page"]
    elif st.query_params.get("page", st.session_state["page"]) != st.session_state["page"]:
        del st.query_params["page"]
    st.session_state["page_turns"] = st.session_state.get("page_turns", 0) + 1
