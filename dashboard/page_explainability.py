"""The Explainability page."""

from __future__ import annotations

import glob
from pathlib import Path

import options
import pandas as pd
import streamlit as st
from loguru import logger
from options import ATTENTION, DASHBOARD_DIR, PROJECT_ROOT, SHAP
from shared import download_table, empty_state, label_names, load_json, readable, show_image


def shap_alt() -> str:
    """The chart's words, for a screen reader: a picture alone says nothing."""
    words = load_json(options.explainability_dir("shap_summary.png") / "shap_summary_words.json")
    if not isinstance(words, list) or not words:
        return "Bar chart of the words that move predictions most"
    return f"Bar chart of the words that move predictions most, strongest first: {', '.join(map(str, words))}"


def attention_samples() -> dict:
    """The message and predicted intent behind each attention picture, when the step saved them."""
    samples = load_json(options.explainability_dir("attention_sample_*.png") / "attention_samples.json")
    if not isinstance(samples, list):
        return {}
    usable = {}
    for s in samples:
        if isinstance(s, dict) and all(isinstance(s.get(key), str) for key in ("file", "message", "intent")):
            most = s.get("most")
            words = [str(word) for word in most] if isinstance(most, list) else []
            usable[s["file"]] = {**s, "most": words}
    return usable


def page_explainability() -> None:
    """Explainability page - SHAP, per-class features, attention, drift."""
    st.header("Explainability", anchor=False)
    st.caption(
        "Which words carry each intent, what the network attends to, and a drift check. For one message, "
        "see the words under its result on the Inference page."
    )

    words, per_intent, attention, drift = st.tabs(
        ["Top words", "Words per intent", "Attention", "Drift report"], key="explain_tab", on_change="rerun"
    )
    with words:
        show_shap()
    with per_intent:
        show_features()
    with attention:
        show_attention()
    with drift:
        if drift.open:  # several megabytes, sent only once somebody asks for it
            show_drift()


def show_shap() -> None:
    st.subheader("SHAP Summary", anchor=False)
    st.caption("Computed on the TF-IDF baseline, not on ModernBERT: it shows which words separate the intents.")
    shap_path = options.explainability_dir("shap_summary.png") / "shap_summary.png"
    if shap_path.exists():
        show_image(shap_path, caption="Words that move the predictions most", width="stretch", alt=shap_alt())
    else:
        empty_state("word importance chart", SHAP)


def show_features() -> None:
    st.subheader("Per-Class Feature Importance", anchor=False)
    st.caption(
        "The words that argue for the intent on its own test messages, strongest first, from the same TF-IDF baseline."
    )
    name = "top_features_per_class.json"
    features = load_json(options.explainability_dir(name) / name)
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
            if isinstance(feat_list, list) and feat_list and all(isinstance(item, dict) for item in feat_list):
                frame = pd.DataFrame(feat_list)
            else:
                items = feat_list if isinstance(feat_list, list) else [feat_list]
                frame = pd.DataFrame({"word": [str(item) for item in items]})
            st.dataframe(frame, width="stretch", hide_index=True, column_config={"feature": "word"})
            download_table(frame, "top_words.csv", "features")
    else:
        empty_state("top words per intent", SHAP)


def show_attention() -> None:
    st.subheader("Attention Heatmaps", anchor=False)
    folder = options.explainability_dir("attention_sample_*.png")
    attention_files = sorted(glob.glob(str(folder / "attention_sample_*.png")))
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
                show_image(fpath, width="stretch", caption=said, alt=alt)
            else:
                show_image(fpath, width="stretch", alt=f"Attention heatmap for test message {number}")
    else:
        empty_state("attention pictures", ATTENTION)


def show_drift() -> None:
    st.subheader("Evidently Drift Report", anchor=False)
    report_path = PROJECT_ROOT / "artifacts" / "reports" / "evidently_report.html"
    if not report_path.exists():
        report_path = DASHBOARD_DIR / "reports" / "evidently_report.html"
    st.caption(
        "The current data in this report is simulated: test set predictions altered on purpose to show what "
        "drift looks like, not incoming messages."
    )
    if report_path.exists():
        try:
            report = report_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.error(f"Unreadable report file {report_path}: {exc}")
            st.error(
                f"{report_path.name} is damaged and could not be read. Delete it and run the step that made it again."
            )
            return
        if "</html>" not in report[-5000:].lower():  # a cut or empty file would show as a blank box
            st.error(
                f"{report_path.name} is damaged and could not be shown. Delete it and run the step that made it again."
            )
            return
        st.download_button("Download the report", report_path.read_bytes(), "drift_report.html", "text/html")
        # The table scrolls sideways so a phone reaches the drift column, its headings wrap, the counters stack on a
        # narrow screen and whatever has the keyboard is ringed.
        report += (
            "<style>.MuiCardContent-root{overflow-x:auto}"
            ".MuiCardContent-root .MuiTypography-root{white-space:normal;overflow-wrap:anywhere;position:sticky;left:0}"
            "*:focus-visible{outline:2px solid #1565C0!important;outline-offset:-2px}"
            # A heading wraps inside its card, whatever the width of the table under it.
            ".MuiCardContent-root .MuiTypography-h5,.MuiCardContent-root .MuiTypography-h6{max-width:calc(100vw - 82px)}"
            # A finger swipe on a chart scrolls the report instead of zooming the chart.
            "@media (pointer:coarse){.js-plotly-plot .draglayer,.js-plotly-plot .draglayer *"
            "{pointer-events:none!important}}"
            "@media (max-width:420px){.MuiCardContent-root .MuiGrid-container>[class*='MuiGrid-grid-']"
            "{flex-basis:100%!important;max-width:100%!important}}</style>"
        )
        st.iframe(report, height=800, alt="Evidently drift report")
    else:
        st.info("No drift report yet. Build one with `python scripts/generate_drift_report.py`, then reload the page.")
