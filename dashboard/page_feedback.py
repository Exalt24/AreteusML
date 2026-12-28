"""The Feedback page."""

from __future__ import annotations

import httpx
import pandas as pd
import streamlit as st
from loguru import logger
from options import API_URL, MAX_COMMENT, PREDICTION_ID, in_process
from shared import download_table, label_names, plain_error, read_reply, readable, remember_page, say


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


def page_feedback() -> None:
    """Feedback page - submit corrections for predictions."""
    st.header("Feedback", anchor=False)
    st.caption(
        "Record which intent was right."
        if in_process()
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
            format_func=lambda x: readable(x[1]),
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
    # The model's own intent is nothing to correct, unless an earlier correction stands: then it takes that back.
    # An older run's answer is no longer on screen, so what the model said is kept for every ID handed out.
    said = match.get("label_name") if match else st.session_state.get("model_said", {}).get(prediction_id.strip())
    as_answered = correct_label is not None and said is not None and correct_label_name == said
    standing = st.session_state.get("corrected_to", {}).get(prediction_id.strip())
    # A send that got no answer may still have been saved, so the model's own intent can follow it.
    unanswered = prediction_id.strip() in st.session_state.get("unanswered", set())
    if submit and prediction_id.strip() and not PREDICTION_ID.fullmatch(prediction_id.strip()):
        say(st.warning, "That is not a prediction ID. It is 32 letters and numbers; copy it from the Inference page.")
    elif submit and prediction_id.strip() and correct_label is None:
        say(st.warning, "Choose the correct intent first.")
    elif submit and prediction_id.strip() and as_answered and not standing and not unanswered:
        say(st.warning, "That is what the model already said, so there is nothing to correct.")
    elif submit and prediction_id.strip() and as_answered and in_process():
        st.session_state["corrected_to"].pop(prediction_id.strip())
        say(st.success, "Correction removed, so the model's answer stands.")
    elif (
        submit
        and prediction_id.strip()
        and correction in st.session_state.get("saved", set())
        and not unanswered  # a later choice may have been saved without saying so
        # Going back to an earlier choice is a change, so only the standing one is refused.
        and st.session_state.get("corrected_to", {}).get(prediction_id.strip())
        == (correct_label_name or str(correct_label))
    ):
        say(st.info, "That correction is already saved.")
    elif (
        submit
        and prediction_id.strip()
        and in_process()
        and prediction_id.strip() not in st.session_state.get("issued", set())
    ):
        say(st.warning, "No answer from this visit has that ID. Copy it from the Inference page.")
    elif submit and prediction_id.strip() and in_process():
        st.session_state.setdefault("saved", set()).add(correction)
        st.session_state.setdefault("corrected_to", {})[prediction_id.strip()] = correct_label_name or str(
            correct_label
        )
        say(st.success, "Correction noted.")
    elif submit and prediction_id.strip():
        saved_keys = st.session_state.setdefault("saved", set())
        chosen_intents = st.session_state.setdefault("corrected_to", {})
        # A click during the send stops this run as the spinner closes, and nothing after that may touch the
        # session. So the ID counts as unanswered from before the send until a reply says what happened.
        unsure_ids = st.session_state.setdefault("unanswered", set())
        sent_id = prediction_id.strip()
        was_unsure = sent_id in unsure_ids
        unsure_ids.add(sent_id)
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
                saved_keys.add(correction)
                unsure_ids.discard(sent_id)
                if as_answered:  # the API keeps the latest, which now says the model was right
                    chosen_intents.pop(prediction_id.strip(), None)
                else:
                    chosen_intents[prediction_id.strip()] = correct_label_name or str(correct_label)
            st.success(f"Correction saved. Its ID is {saved.get('feedback_id', 'not given')}.")
            st.toast("Correction saved")
        except (httpx.HTTPError, ValueError) as exc:
            logger.error(f"Feedback failed: {exc}")
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.is_client_error and not was_unsure:
                unsure_ids.discard(sent_id)  # refused outright, so nothing new was saved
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
    if in_process():
        st.info(
            "This demo keeps corrections for your visit only and does not store them. The full app does, through its API."
        )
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
