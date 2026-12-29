"""Asking the model and showing what it answered."""

from __future__ import annotations

import threading

import httpx
import pandas as pd
import streamlit as st
from intake import spreadsheet_safe, with_file_columns
from loguru import logger
from options import API_URL, in_process
from page_feedback import start_correction
from page_scripts import SHOW_PICKED
from shared import (
    confidence_bar_html,
    confidence_word,
    download_table,
    percent,
    read_reply,
    readable,
    remember_page,
    robustness,
)


def classify(messages: list[str]) -> list[dict]:
    """One request for one message or for many."""
    if in_process():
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


def show_correction(prediction_id: str | None) -> None:
    """What the person said the intent really was, when they did."""
    if fixed := st.session_state.get("corrected_to", {}).get(prediction_id):
        st.caption(f"You corrected this to: {readable(fixed)}.")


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


def go_correct(prediction_id: str) -> None:
    """Open the Feedback page with this prediction filled in."""
    st.session_state["feedback_id_box"] = prediction_id
    start_correction(prediction_id)
    st.session_state["page"] = "Feedback"
    remember_page()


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
            st.session_state["words_failed"] = False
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
    if in_process():
        import local_model

        try:
            reply = local_model.explain(message)
        except (OSError, ValueError) as exc:  # the answer stands without its explanation
            logger.warning(f"Could not explain the prediction: {exc}")
            st.session_state["words_failed"] = True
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
        else:
            st.session_state["words_failed"] = True
        logger.warning(f"No word explanation: {exc}")
        return [], 0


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
        elif st.session_state.get("words_failed"):
            st.caption("The words behind this answer could not be worked out. Press Predict again to retry.")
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


def result_widths(user_agent: str) -> dict:
    """Column widths for the results table: a phone needs the intent and the start of its message on one screen."""
    phone = "Mobi" in user_agent
    return {
        "intent": st.column_config.TextColumn(width=150 if phone else 255),
        "message": st.column_config.TextColumn(width=140 if phone else "medium"),
    }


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
        show_correction(result.get("prediction_id"))
        st.markdown(confidence_bar_html(confidence), unsafe_allow_html=True)
        st.caption(f"Confidence, and {result.get('latency_ms', 0.0):.1f} ms taken.")
        if result.get("low_confidence"):
            st.warning("Not sure enough: a person should check this one.")
            if measured := robustness():
                scores = measured["accuracy"]
                st.caption(
                    "If this is about banking, check the spelling first: one typing mistake in each message lowers the test accuracy "
                    f"from {scores['as_written']:.1%} to {scores['one_typo']:.1%}."
                )
        st.caption("Message")
        st.text(result.get("text", ""))
        show_runners_up(result.get("alternatives"))
        words_slot = st.empty()
        kept = st.session_state.get("words")
        # Nothing to say means no container: one would hold the last answer's words, faded, until this one's arrive
        if kept or st.session_state.get("words_busy") or st.session_state.get("words_failed"):
            with words_slot.container():
                show_words(kept, st.session_state.get("words_left_out", 0))
        st.button("Wrong intent? Correct it", on_click=go_correct, args=(result.get("prediction_id", ""),))
        with st.expander("Prediction ID"):
            st.code(result.get("prediction_id", ""), language=None)
    else:
        review = int((table["needs review"] == "yes").sum())
        st.write(f"{len(rows)} messages classified, {review} to review. The least sure are first.")
        st.caption("Tick a row to read it in full and correct its intent.")
        with st.container(key="keyboard_hint"):  # hidden where there is no keyboard
            st.caption(
                "On a keyboard: arrow to the row, press Shift+Space, then End and Tab twice to reach the button."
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
            column_config=result_widths(st.context.headers.get("User-Agent", "")),
        )
        chosen = picked.selection.rows
        if chosen:
            row = table.iloc[chosen[0]]
            with st.container(key="picked_row"):
                st.text(row["message"])
                st.caption(
                    f"The model said {readable(row['intent'])}, {percent(rows[int(row['row']) - 1].get('confidence', 0.0))} sure."
                )
                show_correction(row["prediction ID"])  # its own column is off a phone's screen
                st.button("Correct this one", on_click=go_correct, args=(table.iloc[chosen[0]]["prediction ID"],))
            picked_row = f"{st.session_state.get('run_number', 0)}.{chosen[0]}"
            # Once for each pick: run again on a later press, it pulls the page away from what that press said.
            if st.session_state.get("shown_row") != picked_row:
                st.session_state["shown_row"] = picked_row
                st.html(SHOW_PICKED.format(row=picked_row), unsafe_allow_javascript=True)
        else:
            st.session_state.pop("shown_row", None)
    download_table(complete, "predictions.csv", "predictions")
    return words_slot
