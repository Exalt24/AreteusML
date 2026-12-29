"""The Model Comparison page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from options import (
    PLOTLY_LAYOUT,
    PROJECT_ROOT,
    TRAIN,
    TRAIN_BASELINE,
    artifacts_dir,
    baseline_dir,
    in_process,
    modernbert_dir,
)
from shared import (
    comparison_rows,
    download_table,
    empty_state,
    latency_text,
    load_json,
    load_metrics,
    served_scores,
    show_image,
)

# The frozen encoders scored beside the served model, by their names in the results file.
ENCODERS = {"mpnet": "all-mpnet-base-v2", "bge-small": "bge-small", "minilm": "all-MiniLM-L6-v2"}


def small_encoders() -> str:
    """One line on the frozen encoders, read from the comparison's own results file. Empty when it is not there."""
    saved = load_json(PROJECT_ROOT / "results" / "rigor_ablations.json")
    if not isinstance(saved, dict):
        return ""
    try:
        scored = [(name, saved["cheap"][key]["int8"]) for key, name in ENCODERS.items()]
        scored.sort(key=lambda row: row[1]["test"]["accuracy"], reverse=True)
        said = [f"{name} {run['test']['accuracy']:.1%} at {run['ms_per_message']:.1f} ms" for name, run in scored]
    except (TypeError, KeyError, ValueError):
        return ""
    return (
        "Three small frozen encoders were also tried, each with a linear classifier on top. In the same kind of "
        f"test: {said[0]}, {said[1]} and {said[2]} "
        "([how they were compared](https://github.com/Exalt24/AreteusML#key-results))."
    )


def page_model_comparison() -> None:
    """Model comparison page - baselines vs ModernBERT from artifacts."""
    st.header("Model Comparison", anchor=False)
    st.caption("Three classic baselines beside the fine-tuned ModernBERT, on the same test set.")

    baselines = ["TF-IDF + SVM", "TF-IDF + LogReg", "TF-IDF + RandomForest"]
    all_models = comparison_rows(baselines)

    # --- Metric cards ---
    if not all_models:
        empty_state("scores to compare", f"{TRAIN}\nuv run python -m ml.training.train_baseline")
        return
    with st.container(key="comparison_cards"):
        cols = st.columns(len(all_models))
        for idx, m in enumerate(all_models):
            with cols[idx]:
                st.metric(m["model"], f"{m['accuracy'] * 100:.1f}%")
                st.caption(f"Accuracy. Macro F1 {m['f1_macro']:.1%}{latency_text(m['latency_ms'])}")
    notes = []
    full = load_metrics()
    if served_scores() and full:
        notes.append(
            f"The ModernBERT card is the INT8 copy {'this demo runs' if in_process() else 'the API serves'}. "
            f"The full precision model scores {full['accuracy']:.1%} on the same messages."
        )
    if baseline_dir().parent != artifacts_dir():
        notes.append("The three baselines are from your own run; ModernBERT is the published one.")
    notes.append("Times were measured on a Ryzen 7 9800X3D, so another machine will show others.")
    st.caption(" ".join(notes))

    small = small_encoders()
    if small:
        st.caption(small)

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
            title="Macro F1",
            color="model",
            color_discrete_sequence=colors,
            labels={"model": "", "f1_macro": "Macro F1"},
        )
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, yaxis_tickformat=".0%")
        st.plotly_chart(
            fig, width="stretch", alt="Bar chart of Macro F1 for each model; the figures are in the cards above"
        )

    download_table(df, "model_comparison.csv", "comparison")

    st.divider()

    # --- Confusion matrices in tabs ---
    st.subheader("Confusion Matrices", anchor=False)
    st.caption(
        "77 intents make small labels: download the picture and zoom in, or open it full screen on a wide screen."
    )
    tab_names = [*baselines, "ModernBERT"]
    tabs = st.tabs(tab_names)

    for i, name in enumerate(baselines):
        with tabs[i]:
            matrix = baseline_dir() / f"{name.replace(' ', '_')}_confusion_matrix.png"
            if matrix.exists():
                show_image(
                    matrix,
                    caption=f"Confusion matrix for {name}",
                    width="stretch",
                    alt=f"Confusion matrix for {name}",
                )
            else:
                empty_state(f"confusion matrix for {name}", TRAIN_BASELINE)

    with tabs[-1]:
        cm_path = modernbert_dir() / "test_confusion_matrix.png"
        if cm_path.exists():
            show_image(
                cm_path,
                caption="Confusion matrix for ModernBERT",
                width="stretch",
                alt="Confusion matrix for ModernBERT",
            )
        else:
            empty_state("confusion matrix for ModernBERT", TRAIN)
