"""The Overview page."""

from __future__ import annotations

import math

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from options import PLOTLY_LAYOUT, PUBLISHED, TRAIN, artifacts_dir, in_process, modernbert_dir
from shared import (
    download_table,
    empty_state,
    load_csv,
    load_metrics,
    notebook_state,
    readable,
    show_confused_pairs,
    show_image,
    show_limits,
)


def new_sort() -> None:
    """A press on a column name, and where the table was scrolled to, are kept by the table itself and would
    carry over to the next choice in Sort by. Counting the choices gives each one a new table."""
    st.session_state["sorts"] = st.session_state.get("sorts", 0) + 1


# The column and direction behind each choice; no column means the intent names.
SORT_ORDERS = {
    "Lowest F1 first": ("f1-score", True),
    "Highest F1 first": ("f1-score", False),
    "Lowest precision first": ("precision", True),
    "Lowest recall first": ("recall", True),
    "Intent name, A to Z": (None, True),
}


def page_overview() -> None:
    """Overview page - ModernBERT test metrics, training curves, confusion matrix."""
    st.header("Overview", anchor=False)
    st.caption("How the fine-tuned ModernBERT model did on the official Banking77 test set.")
    if artifacts_dir() == PUBLISHED:
        st.caption(
            "These are the figures of the published run, for the full precision model. "
            f"{'This demo runs' if in_process() else 'The API serves'} a smaller "
            "INT8 copy that scores 92.8% on the same test set."
            + ("" if in_process() else " Train your own and these are replaced.")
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
    history = load_csv(modernbert_dir() / "training_history.csv")
    if history is not None:
        numbers = [c for c in ("epoch", "loss", "eval_loss", "eval_accuracy") if c in history.columns]
        if not all(pd.api.types.is_numeric_dtype(history[c]) for c in numbers):  # words where numbers go
            st.error(
                "training_history.csv is damaged and could not be read. Delete it and run the step that made it again."
            )
            history = None
    if history is not None and "epoch" in history.columns:
        c1, c2 = st.columns(2)
        # A 77 way guess costs ln(77), about 4.3, so a much higher start means two batches were summed per step
        logged = history["loss"].dropna() if "loss" in history.columns else pd.Series(dtype=float)
        summed = not logged.empty and logged.iloc[0] > 1.5 * math.log(77)

        with c1:
            fig = go.Figure()
            if "loss" in history.columns:
                train_loss = history.dropna(subset=["loss"])
                fig.add_trace(
                    go.Scatter(
                        x=train_loss["epoch"],
                        y=train_loss["loss"] / 2 if summed else train_loss["loss"],
                        mode="lines",
                        name="Training",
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
                        name="Validation",
                        line=dict(color="#FFB74D", dash="dash"),
                    )
                )
            fig.update_layout(**PLOTLY_LAYOUT, title="Loss", height=350, xaxis_title="Epoch")
            fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.25, x=0))
            st.plotly_chart(fig, width="stretch", alt="Line chart of training and validation loss by epoch")
            if summed:
                st.caption(
                    "This run logged the training loss as the sum of two batches, "
                    "so it is drawn halved to compare with the validation loss."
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
                st.plotly_chart(fig, width="stretch", alt="Line chart of validation accuracy by epoch")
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
    cm_path = modernbert_dir() / "test_confusion_matrix.png"
    if cm_path.exists():
        show_image(
            cm_path,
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
    per_class = load_csv(modernbert_dir() / "test_per_class_report.csv")
    if per_class is not None:
        if per_class.columns[0] == "Unnamed: 0" or per_class.columns[0] == "":
            per_class = per_class.rename(columns={per_class.columns[0]: "class"})
        if "f1-score" in per_class.columns:
            st.caption(
                "The weakest intents are first. Pick another order, or press a column name. These are the full "
                "precision model's scores, so they differ a little from the served INT8 copy's."
            )
        orders = {label: rule for label, rule in SORT_ORDERS.items() if rule[0] is None or rule[0] in per_class}
        score = "f1-score"  # the number shown beside the name
        if "f1-score" in per_class.columns:
            column, ascending = orders[
                st.selectbox("Sort by", list(orders), key="per_class_sort", filter_mode=None, on_change=new_sort)
            ]
            column = column or per_class.columns[0]
            # Names sort as they read on screen: one label is capitalised, which would otherwise put it first.
            words = column == per_class.columns[0]
            score = score if words else column
            per_class = per_class.sort_values(
                column,
                ascending=ascending,
                kind="stable",
                key=(lambda names: names.astype(str).str.replace("_", " ").str.lower()) if words else None,
            )
        needle = st.text_input("Find an intent", placeholder="for example card", key="per_class_filter")
        if needle.strip():
            names = per_class.iloc[:, 0].astype(str).str.replace("_", " ")
            sought = needle.strip().replace("_", " ")  # found however it is typed
            per_class = per_class[names.str.contains(sought, case=False, regex=False)]
        if per_class.empty:
            st.info(
                "No intent matches that search. Clear the box to see all of them."
                if needle.strip()
                else "The per intent file holds no rows. Run the step that made it again."
            )
        else:
            with st.container(key=f"per_class_order_{st.session_state.get('sorts', 0)}"):
                st.dataframe(
                    # Shown as words; the download keeps the model's own labels.
                    per_class.assign(**{per_class.columns[0]: per_class.iloc[:, 0].astype(str).map(readable)}),
                    width="stretch",
                    hide_index=True,
                    height=400,
                    # A phone shows the first two columns: the name, wide enough to tell intents apart, and the score
                    # the table is sorted by.
                    column_order=(
                        per_class.columns[0],
                        score,
                        *(c for c in ("f1-score", "precision", "recall", "support") if c != score),
                    ),
                    column_config={
                        per_class.columns[0]: st.column_config.TextColumn("intent", width=270),
                        "f1-score": st.column_config.NumberColumn("F1", format="percent"),
                        "precision": st.column_config.NumberColumn(format="percent"),
                        "recall": st.column_config.NumberColumn(format="percent"),
                        "support": st.column_config.NumberColumn("messages", format="%d"),
                    },
                )
            download_table(per_class, "per_class_metrics.csv", "per_class")
    else:
        empty_state("per-intent scores", TRAIN)
