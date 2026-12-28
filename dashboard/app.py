"""AreteusML Dashboard - Artifact-driven model analytics and live inference."""

from __future__ import annotations

import glob
import html
import importlib.util
import json
import math
import os
import re
import threading
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from loguru import logger

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = Path(__file__).parent
CSS_FILE = DASHBOARD_DIR / "css" / "custom.css"
# The address, not the name: on Windows `localhost` tries IPv6 first and loses two seconds a call.
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
IN_PROCESS = os.getenv("IN_PROCESS_MODEL") == "1"  # no API: the model runs in this process
REPO_URL = "https://github.com/Exalt24/AreteusML"
MODEL_CARD = f"{REPO_URL}/blob/main/docs/model-card.md"

# The reports of the published run are committed here, so a fresh checkout has something to show.
PUBLISHED = PROJECT_ROOT / "results"


def reports(own: Path, published: Path, marker: str) -> Path:
    """Your own run's files once you have trained, the committed ones until then."""
    return own if (own / marker).exists() else published


if "ARTIFACTS_DIR" in os.environ:
    ARTIFACTS = Path(os.environ["ARTIFACTS_DIR"])
else:
    ARTIFACTS = reports(PROJECT_ROOT / "artifacts", PUBLISHED, "modernbert/test_metrics.json")
MODERNBERT_DIR = ARTIFACTS / "modernbert"
BASELINE_DIR = ARTIFACTS / "baseline"
EXPLAINABILITY_DIR = reports(
    PROJECT_ROOT / "ml" / "explainability" / "outputs", PUBLISHED / "explainability", "shap_summary.png"
)

# The same limits the API enforces (backend/app/api/routes), so the page refuses first and says why.
MAX_CHARS = 10_000
MAX_MESSAGES = 100
MAX_COMMENT = 1_000
# First lines of a one column CSV that are a heading and not a message.
HEADINGS = ("message", "messages", "customer message", "query", "customer query", "question", "body", "utterance")
PREDICTION_ID = re.compile(r"[0-9a-f]{32}")  # the API makes every ID with uuid4().hex
METRIC_KEYS = ("accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro")

# Each block is the whole chain from a fresh checkout: the data, then the model, then the pictures.
DATA = "uv run python -m ml.data.load_data"
TRAIN = f"{DATA}\nuv run python -m ml.training.train"
TRAIN_BASELINE = f"{DATA}\nuv run python -m ml.training.train_baseline"
SHAP = f"{TRAIN_BASELINE}\nuv run python -m ml.explainability.shap_analysis"
ATTENTION = f"{TRAIN}\nuv run python -m ml.explainability.attention_viz"

SAMPLE_MESSAGES = {
    "Card not arrived": "I ordered my card two weeks ago and it still has not arrived.",
    "Exchange rate": "What exchange rate will I get if I pay in euros?",
    "Charged twice": "I was charged twice for the same coffee this morning.",
    # Not about banking, to show what an unsure answer looks like.
    "Off topic": "What's the weather like today?",
}
TEMPLATE_CSV = "text\nMy card has not arrived yet\nHow do I change my PIN?\n"

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#0D1117",
    plot_bgcolor="#1A1D23",
    font_color="#FAFAFA",
    # A finger swipe on a phone scrolls the page instead of zooming the chart.
    dragmode=False,
    xaxis_fixedrange=True,
    yaxis_fixedrange=True,
)


@st.cache_resource
def setup_logging() -> None:
    """Add the log file once per server process; Streamlit runs this script again on every click."""
    logger.add(DASHBOARD_DIR / "logs" / "dashboard.log", rotation="10 MB", retention="7 days", level="INFO")
    logger.info("Dashboard started")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_css() -> None:
    """Inject custom CSS into the Streamlit app."""
    if CSS_FILE.exists():
        st.markdown(f"<style>{CSS_FILE.read_text()}</style>", unsafe_allow_html=True)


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
    path = MODERNBERT_DIR / "test_metrics.json"
    data = load_json(path)
    if data is None:
        return None
    scored = isinstance(data, dict) and "accuracy" in data and "f1_macro" in data
    if isinstance(data, dict) and scored and all(isinstance(data.get(key, 0), int | float) for key in METRIC_KEYS):
        return data
    st.error(f"{path.name} does not hold the expected scores. Run the step that made it again.")
    return None


def robustness() -> dict:
    """What ml.training.robustness measured on the served model. Empty when the file does not say."""
    data = load_json(PUBLISHED / "robustness.json")
    if not isinstance(data, dict) or not isinstance(data.get("accuracy"), dict):
        return {}
    wanted = {"as_written", "one_typo", "two_typos", "all_capitals_as_served"}
    line = data.get("review_line")
    figures = {"threshold", "share_marked", "accuracy_unmarked", "errors_marked"}
    complete = wanted <= data["accuracy"].keys() and isinstance(line, dict) and figures <= line.keys()
    return data if complete else {}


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
    pairs = robustness().get("confused_pairs")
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
        f"No {what} yet. These come from notebooks/kaggle_train.py: run it as a Kaggle notebook, copy "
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


SIGNED_NUMBER = re.compile(r"[+-](\d+( \d+)*|\d{1,3}(,\d{3})+)(\.\d+)?")  # phone numbers have spaces


def spreadsheet_safe(value):
    """A spreadsheet runs a cell that starts like a formula, so such text gets a leading quote.

    A signed number runs nothing and is left alone, so amounts and phone numbers come back as they went in.
    """
    if not isinstance(value, str):
        return value
    if value.startswith(("=", "+", "-", "@", "\t", "\r")) and not SIGNED_NUMBER.fullmatch(value):
        value = "'" + value
    # The table's own CSV button does not quote a lone carriage return, which would start a new cell.
    return value.replace("\r\n", "\n").replace("\r", "\n")


def say(show, message: str) -> None:
    """Show a reply in its place and as a toast, since its place can be off the screen."""
    show(message)
    st.toast(message, duration="long")


def download_table(df: pd.DataFrame, file_name: str, key: str) -> None:
    """Offer the table on screen as a CSV file."""
    data = df.map(spreadsheet_safe).to_csv(index=False).encode("utf-8-sig")
    st.download_button("Download as CSV", data, file_name, "text/csv", key=f"download_{key}")


def split_messages(text: str, one_per_line: bool) -> list[str]:
    """The messages in the box: the whole text, or one per non-blank line."""
    if one_per_line:
        return [line.strip() for line in text.splitlines() if line.strip()]
    return [text.strip()] if text.strip() else []


def messages_from_file(name: str, data: bytes) -> list[str]:
    """Messages from an uploaded .txt (one per line) or .csv (a `text` column, else the first column)."""
    return read_upload(name, data)[0]


def read_upload(name: str, data: bytes) -> tuple[list[str], pd.DataFrame | None]:
    """The messages in a file, and a CSV's other columns for the same rows, so they can be given back."""
    try:
        decoded = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("That file is not plain text. Save it as UTF-8 text or CSV and add it again.") from exc
    if name.lower().endswith(".csv"):
        from io import StringIO

        try:
            frame = pd.read_csv(StringIO(decoded), dtype=str, keep_default_na=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ValueError(
                "That CSV could not be read. Start from the template, put each message that has a comma in double "
                "quotes, and add it again."
            ) from exc
        if not isinstance(frame.index, pd.RangeIndex):  # an unquoted comma shifted the columns
            raise ValueError(
                "Some lines in that CSV have a comma outside quotes. Put each message in double quotes, "
                "or add it as a .txt file."
            )
        named = {str(c).strip().lower(): c for c in frame.columns}
        others = None
        if "text" in named:
            column = named["text"]
            kept = frame[frame[column].str.strip() != ""]
            values = list(kept[column])
            others = kept.drop(columns=[column]).reset_index(drop=True)
        elif len(frame.columns) == 1:
            heading = str(frame.columns[0]).strip()
            if heading.lower() != "text" and "text" in [p.strip().lower() for p in re.split(r"[;\t]", heading)]:
                raise ValueError("That file is split by semicolons or tabs. Save it as a comma separated CSV.")
            values = list(frame.iloc[:, 0].dropna())
            if heading.lower() not in HEADINGS:
                values = [heading, *values]  # no heading row: the first line is a message too
        else:
            raise ValueError("That CSV has several columns and none is named text. Rename the message column to text.")
        return [str(v).strip() for v in values if str(v).strip()], others
    return split_messages(decoded, one_per_line=True), None


def with_file_columns(table: pd.DataFrame, others: pd.DataFrame | None) -> pd.DataFrame:
    """The results with the uploaded file's own columns beside them, matched by place in the file."""
    if others is None or len(others.columns) == 0 or len(others) != len(table):
        return table
    theirs = others.iloc[table["row"] - 1].reset_index(drop=True)
    names = list(table.columns)
    for column in theirs.columns:
        name = spreadsheet_safe(str(column))
        while name in names:  # the table refuses two columns with one name
            name = f"file {name}"
        names.append(name)
    theirs.columns = names[len(table.columns) :]
    return pd.concat([table.reset_index(drop=True), theirs], axis=1)


def check_messages(messages: list[str]) -> str | None:
    """One sentence naming the first problem and its fix, or None when every message can be sent."""
    if not messages:
        return "Please type or paste a message first, or press one of the examples."
    if len(messages) > MAX_MESSAGES:
        return (
            f"That is {len(messages)} messages and the limit is {MAX_MESSAGES} at once. "
            "Split the list and send it in parts."
        )
    for number, message in enumerate(messages, 1):
        if len(message) > MAX_CHARS:
            return f"Message {number} is over {MAX_CHARS:,} characters. Shorten it and press Predict again."
    return None


def plain_error(exc: Exception) -> str:
    """A failed API call as one sentence a person can act on."""
    if IN_PROCESS and isinstance(exc, (OSError, ValueError)):  # the download or the model file
        return "The model could not be loaded. Wait a minute, then press Predict again."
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
        return "The API took longer than a minute to answer. Try again with fewer messages."
    return "Could not reach the API. Start the backend (uv run uvicorn backend.app.main:app), then try again."


def read_reply(resp: httpx.Response) -> dict:
    """The reply's JSON object. ValueError for HTML, a list or anything else."""
    body = resp.json()
    if not isinstance(body, dict):
        raise ValueError("the reply is not a JSON object")
    return body


def classify(messages: list[str]) -> list[dict]:
    """One request for one message or for many."""
    if IN_PROCESS:
        import local_model

        return local_model.classify(messages)
    if len(messages) == 1:
        resp = httpx.post(f"{API_URL}/predict", json={"text": messages[0]}, timeout=60)
        resp.raise_for_status()
        rows: list | None = [read_reply(resp)]
    else:
        resp = httpx.post(f"{API_URL}/predict/batch", json={"texts": messages}, timeout=60)
        resp.raise_for_status()
        rows = read_reply(resp).get("predictions")
    if (
        not isinstance(rows, list)
        or len(rows) != len(messages)
        or not all(
            isinstance(row, dict) and "label" in row and isinstance(row.get("confidence"), int | float) for row in rows
        )
    ):
        raise ValueError("the reply does not hold one prediction per message")
    return [{**row, "text": message} for message, row in zip(messages, rows, strict=True)]


def results_table(rows: list[dict], corrected: dict[str, str] | None = None) -> pd.DataFrame:
    """Many predictions as a table, the ones that need a person first; `row` is the place in what was sent."""
    ordered = sorted(enumerate(rows, 1), key=lambda pair: pair[1].get("confidence", 0.0))
    return pd.DataFrame(
        [
            {
                "needs review": "yes" if r.get("low_confidence") else "no",
                "confidence %": min(round(r.get("confidence", 0.0) * 100, 1), 99.9),  # never a flat 100
                "intent": r.get("label_name", str(r.get("label", ""))),
                "message": r.get("text", ""),
                "row": number,
                "corrected to": (corrected or {}).get(r.get("prediction_id", ""), ""),
                "prediction ID": r.get("prediction_id", ""),
            }
            for number, r in ordered
        ]
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def load_benchmarks() -> dict:
    """Latency and served model scores from the ONNX export step. Empty when it has not run."""
    data = load_json(ARTIFACTS / "benchmark_results.json")
    return data if isinstance(data, dict) else {}


def comparison_rows(baseline_names: list[str]) -> list[dict]:
    """One row per model that has saved scores. Nothing is typed in: no file, no row."""
    saved = load_json(BASELINE_DIR / "baseline_metrics.json")
    saved = saved if isinstance(saved, dict) else {}
    rows = [
        {
            "model": name,
            "accuracy": saved[name]["accuracy"],
            "f1_macro": saved[name]["f1_macro"],
            "latency_ms": saved[name].get("latency_ms"),
        }
        for name in baseline_names
        if isinstance(saved.get(name), dict) and {"accuracy", "f1_macro"} <= saved[name].keys()
    ]
    modernbert = load_metrics()
    if modernbert:
        rows.append(
            {
                "model": "ModernBERT",
                "accuracy": modernbert["accuracy"],
                "f1_macro": modernbert["f1_macro"],
                "latency_ms": load_benchmarks().get("onnx_int8_ms"),
            }
        )
    return rows


def latency_text(latency_ms: float | None) -> str:
    return "" if latency_ms is None else f" | {latency_ms:.1f}ms"


def served_score() -> str:
    served = load_benchmarks().get("onnx_int8_test")
    if not isinstance(served, dict) or "accuracy" not in served:
        return ""
    return f", which scores {served['accuracy'] * 100:.1f}% on the same messages"


def page_overview() -> None:
    """Overview page - ModernBERT test metrics, training curves, confusion matrix."""
    st.header("Overview", anchor=False)
    st.caption("How the fine-tuned ModernBERT model did on the official Banking77 test set.")
    if ARTIFACTS == PUBLISHED:
        st.caption(
            "These are the figures of the published run, for the full precision model. "
            f"{'This demo runs' if IN_PROCESS else 'The API serves'} a smaller "
            "INT8 copy that scores 92.8% on the same test set. Train your own and they are replaced."
        )

    # --- Metric cards from test_metrics.json ---
    metrics = load_metrics()
    if metrics:
        cols = st.columns(5)
        card_items = [
            ("Accuracy", f"{metrics.get('accuracy', 0) * 100:.1f}%"),
            ("F1 Macro", f"{metrics.get('f1_macro', 0) * 100:.1f}%"),
            ("F1 Weighted", f"{metrics.get('f1_weighted', 0) * 100:.1f}%"),
            ("Precision", f"{metrics.get('precision_macro', 0) * 100:.1f}%"),
            ("Recall", f"{metrics.get('recall_macro', 0) * 100:.1f}%"),
        ]
        for idx, (title, content) in enumerate(card_items):
            with cols[idx]:
                st.metric(title, content)
    else:
        notebook_state("test scores")

    show_limits()
    st.divider()

    # --- Training curves from training_history.csv ---
    st.subheader("Training Curves", anchor=False)
    history = load_csv(MODERNBERT_DIR / "training_history.csv")
    if history is not None and "epoch" in history.columns:
        c1, c2 = st.columns(2)

        with c1:
            fig = go.Figure()
            if "loss" in history.columns:
                train_loss = history.dropna(subset=["loss"])
                fig.add_trace(
                    go.Scatter(
                        x=train_loss["epoch"],
                        y=train_loss["loss"],
                        mode="lines",
                        name="Train Loss",
                        line=dict(color="#4FC3F7"),
                    )
                )
            if "eval_loss" in history.columns:
                eval_loss = history.dropna(subset=["eval_loss"])
                fig.add_trace(
                    go.Scatter(
                        x=eval_loss["epoch"],
                        y=eval_loss["eval_loss"],
                        mode="lines+markers",
                        name="Eval Loss",
                        line=dict(color="#FFB74D", dash="dash"),
                    )
                )
            fig.update_layout(**PLOTLY_LAYOUT, title="Loss", height=350, xaxis_title="Epoch")
            st.plotly_chart(fig, width="stretch", alt="Line chart of training and evaluation loss by epoch")
            # A 77 way guess costs ln(77), about 4.3, so a much higher start means two batches were summed per step
            if "loss" in history.columns and not train_loss.empty and train_loss["loss"].iloc[0] > 1.5 * math.log(77):
                st.caption(
                    "This run logged the training loss as the sum of two batches, "
                    "so halve it to compare with the evaluation loss."
                )

        with c2:
            if "eval_accuracy" in history.columns:
                eval_acc = history.dropna(subset=["eval_accuracy"])
                fig = px.line(
                    eval_acc,
                    x="epoch",
                    y="eval_accuracy",
                    title="Validation accuracy",
                    labels={"epoch": "Epoch", "eval_accuracy": "Accuracy"},
                )
                fig.update_layout(**PLOTLY_LAYOUT, height=350, yaxis_tickformat=".0%")
                fig.update_traces(line_color="#81C784", mode="lines+markers")
                st.plotly_chart(fig, width="stretch", alt="Line chart of evaluation accuracy by epoch")
            else:
                notebook_state("accuracy per epoch")
        with st.expander("Numbers behind the curves"):
            epochs = history
            if "eval_accuracy" in history.columns:  # one row an epoch, without the logging steps
                wanted = ["epoch", "eval_loss", "eval_accuracy", "eval_f1_macro"]
                epochs = history.dropna(subset=["eval_accuracy"])
                epochs = epochs[[c for c in wanted if c in epochs.columns]]
            st.dataframe(
                epochs,
                width="stretch",
                hide_index=True,
                column_config={
                    "eval_loss": "validation loss",
                    "eval_accuracy": "validation accuracy",
                    "eval_f1_macro": "validation macro F1",
                },
            )
    else:
        notebook_state("training curves")

    st.divider()

    # --- Confusion matrix image ---
    st.subheader("Confusion Matrix", anchor=False)
    cm_path = MODERNBERT_DIR / "test_confusion_matrix.png"
    if cm_path.exists():
        st.image(
            str(cm_path),
            caption="Confusion matrix: true intent down, predicted intent across",
            width="stretch",
            alt="Confusion matrix of the 77 intents; the per intent scores below give the same results as numbers",
        )
    else:
        empty_state("confusion matrix", TRAIN)
    show_confused_pairs()

    st.divider()

    # --- Per-class metrics table ---
    st.subheader("Per-Class Metrics", anchor=False)
    per_class = load_csv(MODERNBERT_DIR / "test_per_class_report.csv")
    if per_class is not None:
        if per_class.columns[0] == "Unnamed: 0" or per_class.columns[0] == "":
            per_class = per_class.rename(columns={per_class.columns[0]: "class"})
        if "f1-score" in per_class.columns:
            per_class = per_class.sort_values("f1-score")
            st.caption("The weakest intents are first. Press a column name to sort another way.")
        needle = st.text_input("Find an intent", placeholder="for example card", key="per_class_filter")
        if needle.strip():
            names = per_class.iloc[:, 0].astype(str).str.replace("_", " ")
            sought = needle.strip().replace("_", " ")  # found however it is typed
            per_class = per_class[names.str.contains(sought, case=False, regex=False)]
        if per_class.empty:
            st.info("No intent matches that search. Clear the box to see all of them.")
        else:
            st.dataframe(
                # Shown as words; the download keeps the model's own labels.
                per_class.assign(**{per_class.columns[0]: per_class.iloc[:, 0].astype(str).map(readable)}),
                width="stretch",
                hide_index=True,
                height=400,
                # A phone shows the first two columns: the name, wide enough to tell intents apart, and its score.
                column_order=(per_class.columns[0], "f1-score", "precision", "recall", "support"),
                column_config={per_class.columns[0]: st.column_config.TextColumn("intent", width=270)},
            )
            download_table(per_class, "per_class_metrics.csv", "per_class")
    else:
        empty_state("per-intent scores", TRAIN)


def page_model_comparison() -> None:
    """Model comparison page - baselines vs ModernBERT from artifacts."""
    st.header("Model Comparison", anchor=False)
    st.caption(
        "Baseline models beside the fine-tuned ModernBERT. Saved report files are used when present, "
        "otherwise the figures recorded from the published run."
    )

    baselines = ["TF-IDF + SVM", "TF-IDF + LogReg", "TF-IDF + RandomForest"]
    all_models = comparison_rows(baselines)

    # --- Metric cards ---
    if not all_models:
        empty_state("scores to compare", f"{TRAIN}\nuv run python -m ml.training.train_baseline")
        return
    cols = st.columns(len(all_models))
    for idx, m in enumerate(all_models):
        with cols[idx]:
            st.metric(f"{m['model']} accuracy", f"{m['accuracy'] * 100:.1f}%")
            st.caption(f"F1: {m['f1_macro']:.3f}{latency_text(m['latency_ms'])}")
    st.caption(
        "ModernBERT accuracy and F1 are the PyTorch model's. Its time is for the INT8 ONNX export "
        f"{'this demo runs' if IN_PROCESS else 'the API serves'}{served_score()}. Times are for one message on a Ryzen 7 9800X3D, so another machine will show others."
    )

    st.divider()

    # --- Bar charts ---
    st.subheader("Visual Comparison", anchor=False)
    df = pd.DataFrame(all_models)
    colors = ["#4FC3F7", "#81C784", "#FFB74D", "#CE93D8"]

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            df,
            x="model",
            y="accuracy",
            title="Accuracy",
            color="model",
            color_discrete_sequence=colors,
            labels={"model": "", "accuracy": "Accuracy"},
        )
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, yaxis_tickformat=".0%")
        st.plotly_chart(
            fig, width="stretch", alt="Bar chart of Accuracy for each model; the figures are in the cards above"
        )

    with c2:
        fig = px.bar(
            df,
            x="model",
            y="f1_macro",
            title="F1 Macro",
            color="model",
            color_discrete_sequence=colors,
            labels={"model": "", "f1_macro": "F1 macro"},
        )
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, yaxis_tickformat=".3f")
        st.plotly_chart(
            fig, width="stretch", alt="Bar chart of F1 Macro for each model; the figures are in the cards above"
        )

    download_table(df, "model_comparison.csv", "comparison")

    st.divider()

    # --- Confusion matrices in tabs ---
    st.subheader("Confusion Matrices", anchor=False)
    tab_names = [*baselines, "ModernBERT"]
    tabs = st.tabs(tab_names)

    for i, name in enumerate(baselines):
        with tabs[i]:
            matrix = BASELINE_DIR / f"{name.replace(' ', '_')}_confusion_matrix.png"
            if matrix.exists():
                st.image(
                    str(matrix),
                    caption=f"Confusion matrix for {name}",
                    width="stretch",
                    alt=f"Confusion matrix for {name}",
                )
            else:
                empty_state(f"confusion matrix for {name}", TRAIN_BASELINE)

    with tabs[-1]:
        cm_path = MODERNBERT_DIR / "test_confusion_matrix.png"
        if cm_path.exists():
            st.image(
                str(cm_path),
                caption="Confusion matrix for ModernBERT",
                width="stretch",
                alt="Confusion matrix for ModernBERT",
            )
        else:
            empty_state("confusion matrix for ModernBERT", TRAIN)


def use_sample(message: str) -> None:
    """Put an example into the message box, unless the person's own text is in it."""
    typed = st.session_state.get("message_box", "").strip()
    if typed and typed not in SAMPLE_MESSAGES.values():
        st.session_state["sample_blocked"] = True
        return
    st.session_state["message_box"] = message


def clear_box() -> None:
    st.session_state["message_box"] = ""


def start_correction(prediction_id: str) -> None:
    """Keep a half written correction unless it was written for a different prediction."""
    pid = prediction_id.strip()
    if not PREDICTION_ID.fullmatch(pid):  # a mistyped ID is not a new one
        return
    if st.session_state.get("draft_for") not in (None, pid):
        st.session_state.pop("correct_label_box", None)
        st.session_state.pop("comment_box", None)
    st.session_state["draft_for"] = pid


def id_changed() -> None:
    start_correction(st.session_state["feedback_id_box"])


def back_to_results() -> None:
    st.session_state["page"] = "Inference"
    st.session_state["to_results"] = True
    remember_page()


def go_correct(prediction_id: str) -> None:
    """Open the Feedback page with this prediction filled in."""
    st.session_state["feedback_id_box"] = prediction_id
    start_correction(prediction_id)
    st.session_state["page"] = "Feedback"
    remember_page()


def page_inference():
    """Inference page - submit text to live API. Returns the place kept for the words behind the answer."""
    st.header("Inference", anchor=False)
    st.caption("Find out what a customer message is asking for.")
    measured = robustness()
    line = measured.get("review_line")
    unsure = f"under {line['threshold']:.0%} sure" if line else "the model is unsure about"
    st.markdown(
        f"Type or paste a message, or press an example, then press **Predict**. Answers {unsure} are marked for review."
    )
    names = label_names()
    if names:
        score = ""
        if measured:  # one caption, so Predict stays on a phone's first screen
            score = f"ModernBERT, right on {measured['accuracy']['as_written']:.1%} of its test messages "
            score += f"([model card]({MODEL_CARD})). "
        st.caption(
            f"{score}It knows {len(names)} intents from banking support, in English. "
            "A message about anything else is still given one of them."
        )
        with st.expander(f"The {len(names)} intents"):
            st.text(", ".join(name.replace("_", " ") for _, name in names))

    for column, (name, message) in zip(st.columns(len(SAMPLE_MESSAGES)), SAMPLE_MESSAGES.items(), strict=True):
        with column:
            st.button(name, on_click=use_sample, args=(message,), key=f"sample_{name}", width="stretch")

    # Each note has its own place, so the buttons below never move and keep the keyboard focus
    blocked = st.empty()
    if st.session_state.pop("sample_blocked", False):
        blocked.info("Your own text is still in the box. Press Clear to use an example.")

    one_per_line = st.checkbox(f"Each line is its own message (up to {MAX_MESSAGES})", key="one_per_line")
    text = st.text_area(
        "Message",
        height=200 if one_per_line else 100,  # a list needs more than two lines in view
        placeholder="Paste the message you want to classify...",
        key="message_box",
    )
    st.caption(f"Up to {MAX_CHARS:,} characters per message, up to {MAX_MESSAGES} messages at once.")
    as_one = st.empty()
    if not one_per_line and len(split_messages(text, one_per_line=True)) > 1:
        as_one.caption("This will be read as one message. Tick the box above to classify each line.")

    actions = st.container()  # Predict sits right under the box; the file controls follow it
    with st.expander("Or add a file"):
        uploaded = st.file_uploader(
            "A .txt with one message per line, or a .csv with a column named text (its other columns come back "
            "in the download)",
            type=["txt", "csv"],
        )
        # The mark at the start makes Excel open and save it as UTF-8, so accents and currency signs survive.
        st.download_button(
            "Download the CSV template", TEMPLATE_CSV.encode("utf-8-sig"), "messages_template.csv", "text/csv"
        )

    with actions:
        if uploaded is not None:
            st.info(f"Predict will classify {code_name(uploaded.name)}, not the box. Remove the file to use the box.")
        with st.container(horizontal=True):
            predict = st.button("Predict", type="primary", shortcut="Ctrl+Enter")
            st.button("Clear", on_click=clear_box)
        if IN_PROCESS:  # the menu that says this is closed on a phone, so the CSS shows this line only there
            with st.container(key="phone_privacy"):
                st.caption("Messages are not stored, so do not type real account details.")

    answered = False
    if predict:
        others = None
        try:
            if uploaded is not None:
                messages, others = read_upload(uploaded.name, uploaded.getvalue())
            else:
                messages = split_messages(text, one_per_line)
            problem = check_messages(messages)
            if uploaded is not None and not messages:
                problem = f"{code_name(uploaded.name)} holds no messages. Add some, or remove the file."
        except ValueError as exc:
            messages, problem = [], str(exc)

        if problem:
            st.warning(problem)
            st.toast(problem, duration="long")  # the warning can be below the screen
            if st.session_state.get("results"):
                st.caption("The result below is from your last successful run.")
        else:
            noun = "message" if len(messages) == 1 else "messages"
            try:
                with st.spinner(f"Classifying {len(messages)} {noun}...", show_time=True):
                    rows = classify(messages)  # a failed call leaves the last answer whole
                    st.session_state["words"] = None  # not worked out yet, so an old run's words never show
                    st.session_state["words_job"] = {"lock": threading.Lock()}
                    st.session_state["words_busy"] = False
                    if IN_PROCESS:  # the only IDs a correction can be attached to
                        st.session_state.setdefault("issued", set()).update(r["prediction_id"] for r in rows)
                    st.session_state["results"] = rows
                    # Everything about this run is kept before the slow word explanation, so a click
                    # during it cannot leave the last run's file columns beside the new answer.
                    st.session_state["file_columns"] = others
                    st.session_state["run_number"] = st.session_state.get("run_number", 0) + 1
                    single = len(messages) == 1
                    st.session_state["feedback_id_box"] = (
                        st.session_state["results"][0].get("prediction_id", "") if single else ""
                    )
                    start_correction(st.session_state["feedback_id_box"])
                announce(st.session_state["results"])
                answered = True
            except (httpx.HTTPError, ValueError, OSError) as exc:
                logger.error(f"Inference failed: {exc}")
                st.error(plain_error(exc))
                st.toast(plain_error(exc), duration="long")
                st.caption("Your text is still here. Press Predict to try again.")
                if st.session_state.get("results"):
                    st.caption("The result below is from your last successful run.")

    words_slot = show_results(st.session_state.get("results"))
    if answered:
        st.html(SHOW_ANSWER.format(run=st.session_state["run_number"]), unsafe_allow_javascript=True)
    return words_slot  # filled by main(), once the page is set up


LEFTOVER_SLOTS = 40  # more elements than any page holds


def fill_words(slot) -> None:
    """Work out the words last, so the answer is already on screen while they take their time.

    A click in the meantime redraws the page but the old run keeps computing, so each answer has one lock and one
    result: the new run waits for that result instead of starting the same work again beside it.
    """
    if slot is None or st.session_state.get("words") is not None:
        return
    job = st.session_state.setdefault("words_job", {"lock": threading.Lock()})
    # Streamlit drops what another page left below this one only when the run ends, and this run is about to wait
    for _ in range(LEFTOVER_SLOTS):
        st.empty()
    # The spinner takes the slot itself: inside a new container the last answer's words would stay under it, faded
    with slot, st.spinner("Finding the words that mattered...", show_time=True), job["lock"]:
        if "found" not in job:
            message = st.session_state["results"][0].get("text", "")
            st.session_state["words_busy"] = False
            # Saved before the next look at session state, which is where Streamlit stops an abandoned run
            job["found"] = words_behind(message)
    words, left_out = job["found"]
    st.session_state["words"], st.session_state["words_left_out"] = words, left_out
    with slot.container():
        show_words(words, left_out)


def code_name(name: str) -> str:
    """A file name shown as typed, so underscores in it are not read as formatting."""
    return f"`{name.replace('`', chr(39))}`"


def words_behind(message: str) -> tuple[list[dict], int]:
    """The words the answer leans on, most first, and how many were not tried.

    Empty when the API cannot say: the prediction still stands.
    """
    if IN_PROCESS:
        import local_model

        try:
            reply = local_model.explain(message)
        except (OSError, ValueError) as exc:  # the answer stands without its explanation
            logger.warning(f"Could not explain the prediction: {exc}")
            return [], 0
        return sorted(reply["words"], key=lambda w: w["weight"], reverse=True), reply["words_left_out"]
    try:
        resp = httpx.post(f"{API_URL}/predict/explain", json={"text": message}, timeout=60)
        resp.raise_for_status()
        reply = read_reply(resp)
        words = reply.get("words") or []
        return sorted(words, key=lambda w: w["weight"], reverse=True), int(reply.get("words_left_out") or 0)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) == 429:
            st.session_state["words_busy"] = True  # said under the answer, so the gap has a reason
        logger.warning(f"No word explanation: {exc}")
        return [], 0


def readable(name: str) -> str:
    """An intent name as words, so a long one wraps between words and not inside them."""
    words = str(name).replace("_", " ").rstrip("?")
    return words[:1].upper() + words[1:]


def percent(confidence: float) -> str:
    """One decimal, and never a flat 100.0% for an answer that is not certain."""
    return ">99.9%" if confidence >= 0.9995 else f"{confidence * 100:.1f}%"


def show_runners_up(alternatives: list[dict] | None) -> None:
    others = [a for a in (alternatives or [])[1:] if a["confidence"] >= 0.0005]  # below that it prints as 0.0%
    if others:
        listed = ", ".join(f"{readable(a['label_name'])} ({a['confidence'] * 100:.1f}%)" for a in others)
        st.caption(f"Next most likely: {listed}")


def show_words(words: list[dict] | None, left_out: int = 0) -> None:
    """Drop one word at a time: the points of confidence lost show how much the answer needed it."""
    if not words:
        if st.session_state.get("words_busy"):
            st.caption("Too many word explanations this minute. Press Predict again shortly to see them.")
        return
    if left_out:
        st.caption(f"Only the first {len(words)} words were tried, so a later word cannot be listed here.")
    mattered = [w for w in words if w["weight"] >= 0.005][:5]
    if not mattered:
        st.caption("No single word changes the answer much.")
        return
    st.caption("Words the answer leans on, by the points of confidence lost when each is removed:")
    lost = [(w["word"], round(w["weight"] * 100)) for w in mattered]
    st.text(", ".join(f"{word} ({points} point{'' if points == 1 else 's'})" for word, points in lost))


def announce(rows: list[dict]) -> None:
    """Say the answer in a toast, since the result can be below the screen."""
    if len(rows) == 1:
        confidence = rows[0].get("confidence", 0.0)
        name = rows[0].get("label_name") or str(rows[0].get("label"))
        st.toast(f"{readable(name)}: {percent(confidence)} sure ({confidence_word(confidence)})")
    else:
        review = sum(1 for row in rows if row.get("low_confidence"))
        st.toast(f"{len(rows)} classified, {review} to review")


def show_results(rows: list[dict] | None):
    """The last successful prediction, kept on screen across reruns.

    Returns the place kept for the words behind a single answer, or None.
    """
    if not rows:
        return None
    words_slot = None
    st.divider()
    st.subheader("Prediction", anchor=False)
    table = results_table(rows, st.session_state.get("corrected_to"))
    complete = with_file_columns(table, st.session_state.get("file_columns"))
    if len(rows) == 1:
        result = rows[0]
        confidence = result.get("confidence", 0.0)
        st.metric("Intent", readable(result.get("label_name", result.get("label", "N/A"))))
        if fixed := st.session_state.get("corrected_to", {}).get(result.get("prediction_id")):
            st.caption(f"You corrected this to: {readable(fixed)}.")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Confidence", percent(confidence))
        with c2:
            st.metric("Time taken", f"{result.get('latency_ms', 0.0):.1f}ms")
        if result.get("low_confidence"):
            st.warning("Not sure enough: a person should check this one.")
            if measured := robustness():
                scores = measured["accuracy"]
                st.caption(
                    "If this is about banking, check the spelling first: one typing mistake in each message lowers the test accuracy "
                    f"from {scores['as_written']:.1%} to {scores['one_typo']:.1%}."
                )
        st.markdown(confidence_bar_html(confidence), unsafe_allow_html=True)
        st.caption("Message")
        st.text(result.get("text", ""))
        show_runners_up(result.get("alternatives"))
        words_slot = st.empty()
        kept = st.session_state.get("words")
        # Nothing to say means no container: one would hold the last answer's words, faded, until this one's arrive
        if kept or st.session_state.get("words_busy"):
            with words_slot.container():
                show_words(kept, st.session_state.get("words_left_out", 0))
        st.caption("Prediction ID:")
        st.code(result.get("prediction_id", ""), language=None)
        st.button("Wrong intent? Correct it", on_click=go_correct, args=(result.get("prediction_id", ""),))
    else:
        review = int((table["needs review"] == "yes").sum())
        st.write(f"{len(rows)} messages classified, {review} to review. The least sure are first.")
        st.caption(
            "Tick a row to read it in full and correct its intent. On a keyboard: arrow to the row, then Shift+Space. End, Tab, Tab reaches the Correct button."
        )
        picked = st.dataframe(
            # The table has its own CSV button, so it shows the file's columns and makes formulas safe too.
            complete.assign(
                **{c: complete[c].map(lambda v: readable(v) if v else v) for c in ("intent", "corrected to")}
            ).map(spreadsheet_safe),
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"batch_table_{st.session_state.get('run_number', 0)}",
            # A phone shows the first two columns, so they are what was said and what the model made of it.
            # The rows that need review are already sorted to the top.
            column_order=(
                "intent",
                "message",
                "needs review",
                "confidence %",
                "corrected to",
                "row",
                "prediction ID",
                *complete.columns[len(table.columns) :],
            ),
            column_config={
                "intent": st.column_config.TextColumn(width=195),
                "message": st.column_config.TextColumn(width="medium"),
            },
        )
        chosen = picked.selection.rows
        if chosen:
            row = table.iloc[chosen[0]]
            st.text(row["message"])
            st.caption(
                f"The model said {readable(row['intent'])}, {percent(rows[int(row['row']) - 1].get('confidence', 0.0))} sure."
            )
            st.button("Correct this one", on_click=go_correct, args=(table.iloc[chosen[0]]["prediction ID"],))
    download_table(complete, "predictions.csv", "predictions")
    return words_slot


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


def shap_alt() -> str:
    """The chart's words, for a screen reader: a picture alone says nothing."""
    words = load_json(EXPLAINABILITY_DIR / "shap_summary_words.json")
    if not isinstance(words, list) or not words:
        return "Bar chart of the words that move predictions most"
    return f"Bar chart of the words that move predictions most, strongest first: {', '.join(map(str, words))}"


def attention_samples() -> dict:
    """The message and predicted intent behind each attention picture, when the step saved them."""
    samples = load_json(EXPLAINABILITY_DIR / "attention_samples.json")
    if not isinstance(samples, list):
        return {}
    return {s["file"]: s for s in samples if isinstance(s, dict) and {"file", "message", "intent"} <= s.keys()}


def page_explainability() -> None:
    """Explainability page - SHAP, per-class features, attention, drift."""
    st.header("Explainability", anchor=False)
    st.caption(
        "Which words carry each intent, what the network attends to, and a drift check. For one message, "
        "see the words under its result on the Inference page."
    )

    # --- SHAP summary ---
    st.subheader("SHAP Summary", anchor=False)
    st.caption("Computed on the TF-IDF baseline, not on ModernBERT: it shows which words separate the intents.")
    shap_path = EXPLAINABILITY_DIR / "shap_summary.png"
    if shap_path.exists():
        st.image(str(shap_path), caption="Words that move the predictions most", width="stretch", alt=shap_alt())
    else:
        empty_state("word importance chart", SHAP)

    st.divider()

    # --- Per-class feature importance ---
    st.subheader("Per-Class Feature Importance", anchor=False)
    st.caption(
        "The words that argue for the intent on its own test messages, strongest first, from the same TF-IDF baseline."
    )
    features = load_json(EXPLAINABILITY_DIR / "top_features_per_class.json")
    if features and not isinstance(features, dict):
        st.error("top_features_per_class.json does not hold one list per intent. Run the step that made it again.")
    elif isinstance(features, dict) and features:
        # The SHAP step keys intents by number when the data it read had no names.
        names = {str(i): name for i, name in label_names()}
        features = {names.get(key, key): value for key, value in features.items()}
        selected = st.selectbox(
            "Pick an intent (type to search)",
            sorted(features.keys(), key=lambda name: readable(name).lower()),
            format_func=readable,
        )
        if selected and selected in features:
            feat_list = features[selected]
            if isinstance(feat_list, list) and feat_list and isinstance(feat_list[0], dict):
                frame = pd.DataFrame(feat_list)
            else:
                frame = pd.DataFrame({"word": feat_list if isinstance(feat_list, list) else [feat_list]})
            st.dataframe(frame, width="stretch", hide_index=True, column_config={"feature": "word"})
            download_table(frame, "top_words.csv", "features")
    else:
        empty_state("top words per intent", SHAP)

    st.divider()

    # --- Attention heatmaps ---
    st.subheader("Attention Heatmaps", anchor=False)
    attention_files = sorted(glob.glob(str(EXPLAINABILITY_DIR / "attention_sample_*.png")))
    if attention_files:
        st.caption(
            "How much attention each word piece of a few test messages receives in ModernBERT's last layer, scaled so 1 is the highest in that message. "
            "Attention is not the same as what decides an answer."
        )
        samples = attention_samples()
        for number, fpath in enumerate(attention_files, start=1):
            sample = samples.get(Path(fpath).name)
            if sample:
                said = f'"{sample["message"]}", predicted {readable(sample["intent"])}'
                alt = f"Attention heatmap for the message {said}"
                if sample.get("most"):
                    alt += f". Most attention on: {', '.join(sample['most'])}"
                st.image(fpath, width="stretch", caption=said, alt=alt)
            else:
                st.image(fpath, width="stretch", alt=f"Attention heatmap for test message {number}")
    else:
        empty_state("attention pictures", ATTENTION)

    st.divider()

    # --- Evidently drift report ---
    st.subheader("Evidently Drift Report", anchor=False)
    report_path = PROJECT_ROOT / "artifacts" / "reports" / "evidently_report.html"
    if not report_path.exists():
        report_path = DASHBOARD_DIR / "reports" / "evidently_report.html"
    st.caption(
        "The current data in this report is simulated: test set predictions altered on purpose to show what "
        "drift looks like, not incoming messages."
    )
    if report_path.exists():
        st.download_button("Download the report", report_path.read_bytes(), "drift_report.html", "text/html")
        # The one rule lets the report's table scroll sideways, so a phone can reach the drift column.
        report = report_path.read_text(encoding="utf-8") + "<style>.MuiCardContent-root{overflow-x:auto}</style>"
        st.iframe(report, height=800, alt="Evidently drift report")
    else:
        st.info("No drift report yet. Build one with `python scripts/generate_drift_report.py`, then reload the page.")


def page_feedback() -> None:
    """Feedback page - submit corrections for predictions."""
    st.header("Feedback", anchor=False)
    st.caption(
        "Try recording which intent was right. This demo keeps it for your visit only."
        if IN_PROCESS
        else "Record which intent was right, for a person to review. The model does not retrain from corrections."
    )

    # --- Submit Feedback ---
    st.subheader("Submit Correction", anchor=False)

    prediction_id = st.text_input(
        "Prediction ID",
        placeholder="Copy it from the Inference page",
        key="feedback_id_box",
        max_chars=64,
        on_change=id_changed,
    )
    match = None
    if prediction_id.strip():
        results = st.session_state.get("results") or []
        match = next((r for r in results if r.get("prediction_id") == prediction_id.strip()), None)
        if match:
            st.caption(f"The model said {readable(match.get('label_name', match.get('label')))} for this message:")
            st.text(match.get("text", ""))
        else:
            st.caption("This ID is not from your last run, so its message cannot be shown.")

    label_options = label_names()
    if label_options:
        selected = st.selectbox(
            "Correct intent (type to search)",
            options=sorted(label_options, key=lambda x: readable(x[1]).lower()),
            index=None,
            placeholder="Choose the right intent",
            format_func=lambda x: f"{readable(x[1])} ({x[0]})",
            key="correct_label_box",
        )
        correct_label, correct_label_name = selected or (None, None)
    else:
        correct_label = st.number_input(
            "Correct intent number", min_value=0, max_value=76, value=None, key="correct_label_box"
        )
        correct_label_name = st.text_input("Intent name (optional)", max_chars=100)

    comment = st.text_area(
        f"Comment (optional, up to {MAX_COMMENT:,} characters)", height=80, max_chars=MAX_COMMENT, key="comment_box"
    )

    submit = st.button("Submit Feedback", type="primary")

    correction = (prediction_id.strip(), correct_label, comment)
    if submit and prediction_id.strip() and not PREDICTION_ID.fullmatch(prediction_id.strip()):
        say(st.warning, "That is not a prediction ID. It is 32 letters and numbers; copy it from the Inference page.")
    elif submit and prediction_id.strip() and correct_label is None:
        say(st.warning, "Choose the correct intent first.")
    elif submit and prediction_id.strip() and match and correct_label_name == match.get("label_name"):
        say(st.warning, "That is what the model already said, so there is nothing to correct.")
    elif (
        submit
        and prediction_id.strip()
        and correction in st.session_state.get("saved", set())
        # Going back to an earlier choice is a change, so only the standing one is refused.
        and st.session_state.get("corrected_to", {}).get(prediction_id.strip())
        == (correct_label_name or str(correct_label))
    ):
        say(st.info, "That correction is already saved.")
    elif (
        submit
        and prediction_id.strip()
        and IN_PROCESS
        and prediction_id.strip() not in st.session_state.get("issued", set())
    ):
        say(st.warning, "No answer from this visit has that ID. Copy it from the Inference page.")
    elif submit and prediction_id.strip() and IN_PROCESS:
        st.session_state.setdefault("saved", set()).add(correction)
        st.session_state.setdefault("corrected_to", {})[prediction_id.strip()] = correct_label_name or str(
            correct_label
        )
        say(st.success, "Correction noted for this visit. This demo does not store it.")
    elif submit and prediction_id.strip():
        saved_keys = st.session_state.setdefault("saved", set())
        chosen_intents = st.session_state.setdefault("corrected_to", {})
        try:
            with st.spinner("Saving your correction...", show_time=True):
                resp = httpx.post(
                    f"{API_URL}/feedback",
                    json={
                        "prediction_id": prediction_id.strip(),
                        "correct_label": correct_label,
                        "correct_label_name": correct_label_name or None,
                        "comment": comment or None,
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                saved = read_reply(resp)
                # Recorded here because a second click stops this run as soon as the spinner closes.
                saved_keys.add(correction)
                chosen_intents[prediction_id.strip()] = correct_label_name or str(correct_label)
            st.success(f"Correction saved. Its ID is {saved.get('feedback_id', 'not given')}.")
            st.toast("Correction saved")
        except (httpx.HTTPError, ValueError) as exc:
            logger.error(f"Feedback failed: {exc}")
            unknown = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 422
            no_such = "The API has no prediction with that ID. Copy it from a result on the Inference page."
            say(st.error, no_such if unknown else plain_error(exc))
            st.caption("What you typed is still here. Press Submit Feedback to try again.")
    elif submit:
        say(st.warning, "Please enter the prediction ID first. The Inference page shows it under each result.")

    saved_ids = {pid for pid, _, _ in st.session_state.get("saved", ())}
    if st.session_state.get("results") and prediction_id.strip() in saved_ids:
        st.button("Back to results", on_click=back_to_results)

    st.divider()

    # --- Feedback Stats ---
    st.subheader("Feedback Statistics", anchor=False)
    if IN_PROCESS:
        st.info("This demo keeps corrections for your visit only. The full app stores them through its API.")
        st.metric("Your corrections", len(st.session_state.get("corrected_to", {})))
        return

    try:
        with st.spinner("Reading the statistics...", show_time=True):
            resp = httpx.get(f"{API_URL}/feedback/stats", timeout=10)
            resp.raise_for_status()
            stats = read_reply(resp)
    except (httpx.HTTPError, ValueError) as exc:
        st.info(plain_error(exc))
        st.button("Try again", key="stats_retry")
        return

    st.metric("Total Corrections", stats.get("total_corrections", 0))

    top_classes = stats.get("top_corrected_classes", [])
    if top_classes:
        st.subheader("Intents Most Often Chosen as Correct", anchor=False)
        frame = pd.DataFrame(top_classes)
        shown = frame.copy()
        for column in shown.select_dtypes(include=["object", "string"]).columns:
            shown[column] = shown[column].map(lambda v: readable(v) if isinstance(v, str) else v)
        st.dataframe(
            shown,
            width="stretch",
            hide_index=True,
            column_config={"label": "intent number", "label_name": "intent", "count": "times chosen"},
        )
        download_table(frame, "most_corrected.csv", "corrected")
    else:
        st.info("No corrections yet. Classify a message on the Inference page, then correct it here.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# The first one is where a new visitor lands: the page with the message box.
PAGES = {
    "Inference": page_inference,
    "Overview": page_overview,
    "Model Comparison": page_model_comparison,
    "Explainability": page_explainability,
    "Feedback": page_feedback,
}

# Widgets whose value should still be there after a visit to another page.
KEPT = ("message_box", "one_per_line", "per_class_filter", "feedback_id_box", "correct_label_box", "comment_box")


def remember_page() -> None:
    """Keep the open page in the address, so a reload comes back to it."""
    # The one process demo runs inside a host page that adds its own history entry for every address change,
    # so Back would need several presses for each page opened. It leaves the address alone.
    if not IN_PROCESS:
        st.query_params["page"] = st.session_state["page"]
    st.session_state["page_turns"] = st.session_state.get("page_turns", 0) + 1


# Run after a successful Predict. The number makes each script new, so it runs again.
SHOW_ANSWER = """<script>/* run {run} */
{{
const show = (started) => {{
  const heading = [...document.querySelectorAll('h3')].find((h) => h.textContent.trim() === 'Prediction');
  if (!heading) {{ if (Date.now() - started < 3000) setTimeout(show, 100, started); return; }}
  if (heading.getBoundingClientRect().top < window.innerHeight * 0.6) return;  // the answer is already in view
  heading.tabIndex = -1;
  heading.focus({{preventScroll: true}});
  heading.scrollIntoView();
}};
setTimeout(show, 300, Date.now());
}}
</script>"""


# Run in the browser once per page change. The number makes each script new, so it runs again.
ARRIVE = """<script>/* turn {turn} */
// A block of its own: the page keeps every script, so a bare const would clash on the second run.
{{
const main = document.querySelector('[data-testid="stMain"]');
if (main) main.scrollTo(0, 0);
if (main && (document.activeElement === document.body || main.contains(document.activeElement))) {{
  main.focus({{preventScroll: true}});
}}
const close = document.querySelector('[data-testid="stSidebarCollapseButton"] button');
const menu = document.querySelector('[data-testid="stSidebar"]');
const byKeys = menu && menu.contains(document.activeElement) && document.activeElement.matches(':focus-visible');
// Up to this width the menu lies over the page. Arrow keys pick a page as they move, so a keyboard keeps it open.
if (close && window.innerWidth <= 768 && !byKeys) {{
  close.click();
  if (main) main.focus({{preventScroll: true}});  // the menu that held focus is now off screen
}}
if ({to_results}) {{
  const started = Date.now();
  const show = () => {{
    const heading = [...document.querySelectorAll('h3')].find((h) => h.textContent.trim() === 'Prediction');
    if (heading) {{
      // Focus goes with the view, so the next Tab carries on from the results and not from the top.
      heading.tabIndex = -1;
      heading.focus({{preventScroll: true}});
      heading.scrollIntoView();
    }}
    else if (Date.now() - started < 3000) setTimeout(show, 100);
  }};
  show();
}}
}}
</script>"""


# Added once per visit. A keyboard press on the menu button (detail 0) lands on the current page name,
# focus leaving a phone's menu closes it, however it was opened, and Back shows the page in the address.
MENU_FOCUS = """<script>
if (!window.areteusMenuFocus) {
  window.areteusMenuFocus = true;
  document.addEventListener('focusout', (event) => {
    const menu = event.target.closest?.('[data-testid="stSidebar"]');
    const next = event.relatedTarget;
    if (!menu || window.innerWidth > 768 || !next || menu.contains(next)) return;
    menu.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click();
  });
  document.addEventListener('click', (event) => {
    if (event.detail !== 0 || window.innerWidth > 768) return;
    if (!event.target.closest('[data-testid="stExpandSidebarButton"]')) return;
    const focus = (started) => {
      const current = document.querySelector('[data-testid="stSidebar"] input[type="radio"]:checked');
      if (current) current.focus();
      if (document.activeElement !== current && Date.now() - started < 2000) setTimeout(focus, 100, started);
    };
    setTimeout(focus, 350, Date.now());
  }, true);
  // Streamlit redraws nothing on Back, so the menu item the address names is picked again. The address
  // write that follows replaces the entry Back landed on instead of adding one, so Forward keeps working.
  let returning = false;
  const push = history.pushState.bind(history);
  history.pushState = (state, title, url) => {
    if (!returning) return push(state, title, url);
    returning = false;
    return history.replaceState(state, title, url);
  };
  window.addEventListener('popstate', () => {
    const pages = [...document.querySelectorAll('[data-testid="stSidebar"] label:has(input[type="radio"])')];
    const want = new URLSearchParams(location.search).get('page');
    const item = pages.find((page) => page.textContent.trim() === want) || pages[0];
    if (!item || item.querySelector('input').checked) return;
    returning = true;
    item.click();
  });
}
</script>"""


def arrive_on_new_page() -> None:
    """Start the new page at its top, and on a phone put the menu away."""
    turn = st.session_state.get("page_turns", 0)
    if turn != st.session_state.get("turn_shown", 0):
        st.session_state["turn_shown"] = turn
        to_results = "true" if st.session_state.pop("to_results", False) else "false"
        st.html(ARRIVE.format(turn=turn, to_results=to_results), unsafe_allow_javascript=True)


def main() -> None:
    current = st.session_state.get("page") or st.query_params.get("page", "")
    st.set_page_config(
        page_title=f"{current} | AreteusML" if current in PAGES else "AreteusML Dashboard",
        page_icon=":material/support_agent:",
        layout="wide",
        initial_sidebar_state="auto",
    )

    load_css()

    for key in KEPT:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]

    names = list(PAGES)
    if "page" not in st.session_state:
        wanted = st.query_params.get("page", names[0])
        st.session_state["page"] = wanted if wanted in PAGES else names[0]

    with st.sidebar:
        st.title("AreteusML", anchor=False)
        st.caption("Banking77 intent classification pipeline")
        st.divider()
        page = st.radio("Navigation", names, key="page", on_change=remember_page, label_visibility="collapsed")
        st.divider()
        # Inside Docker the address is a service name no browser can open, so only a local one is shown.
        local = httpx.URL(API_URL).host in ("localhost", "127.0.0.1")
        source = f"`{API_URL}`" if local else "the API service"
        if IN_PROCESS:
            st.caption("The model runs inside this demo. Messages are not stored, so do not type real account details.")
        else:
            st.caption(f"Live predictions come from {source}. The other pages read saved reports.")
        links = [f"[Source code]({REPO_URL})", f"[Model card]({MODEL_CARD})"]
        if local and not IN_PROCESS:
            links.append(f"[API docs]({API_URL}/docs)")
        st.caption(" · ".join(links))

    words_slot = PAGES[page]()
    with st.sidebar:
        arrive_on_new_page()
        st.html(MENU_FOCUS, unsafe_allow_javascript=True)
    # Last, because it is slow: run any earlier, the scroll and focus above would come seconds late
    fill_words(words_slot)


if __name__ == "__main__":
    setup_logging()
    main()
