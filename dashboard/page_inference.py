"""The Inference page."""

from __future__ import annotations

import threading

import httpx
import streamlit as st
from answers import announce, classify, code_name, show_results
from intake import check_messages, read_upload, split_messages
from loguru import logger
from options import MAX_CHARS, MAX_MESSAGES, MODEL_CARD, SAMPLE_MESSAGES, TEMPLATE_CSV, in_process
from page_feedback import start_correction
from page_scripts import SHOW_ANSWER, SHOW_PREDICT
from shared import label_names, plain_error, readable, robustness


def use_sample(message: str) -> None:
    """Put an example into the message box, unless the person's own text is in it."""
    typed = st.session_state.get("message_box", "").strip()
    if typed and typed not in SAMPLE_MESSAGES.values():
        st.session_state["sample_blocked"] = True
        return
    st.session_state["message_box"] = message
    st.session_state["example_presses"] = st.session_state.get("example_presses", 0) + 1
    st.session_state["show_predict"] = True


def clear_box() -> None:
    """Empty the box, drop an added file and take the last answer off the screen."""
    st.session_state["message_box"] = ""
    st.session_state["uploads"] = st.session_state.get("uploads", 0) + 1  # a new key is an empty file box
    for name in ("results", "words", "words_job", "file_columns"):
        st.session_state.pop(name, None)
    st.session_state["feedback_id_box"] = ""
    st.session_state.pop("file_name", None)


def note_file(key: str) -> None:
    """Keep the name of the file in the box, and forget it when the person takes it out."""
    added = st.session_state.get(key)
    st.session_state["file_name"] = added.name if added else None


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
            st.text(", ".join(readable(name).lower() for _, name in names))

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
    st.caption(
        f"Up to {MAX_CHARS:,} characters per message, up to {MAX_MESSAGES} messages at once. "
        "The model reads only the first 512 word pieces of each, about 2,000 characters."
    )
    as_one = st.empty()
    if not one_per_line and len(split_messages(text, one_per_line=True)) > 1:
        as_one.caption("This will be read as one message. Tick the box above to classify each line.")

    actions = st.container()  # Predict sits right under the box; the file controls follow it
    with st.expander("Or add a file"):
        uploaded = st.file_uploader(
            "A .txt with one message per line, or a .csv with a column named text (its other columns come back "
            "in the download). Up to 2 MB.",
            type=["txt", "csv", "xlsx", "xls"],  # Excel files are taken so the page can say what to do with them
            key=f"upload_{st.session_state.get('uploads', 0)}",
            on_change=note_file,
            args=(f"upload_{st.session_state.get('uploads', 0)}",),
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
        if in_process():  # the menu that says this is closed on a phone, so the CSS shows this line only there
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
            elif uploaded is None and st.session_state.get("file_name"):
                # A visit to another page empties the file box, which cannot be filled again. Said once,
                # before any text left in the message box is classified in the file's place.
                name = code_name(st.session_state.pop("file_name"))
                then = "press Predict again to classify the message box" if messages else "type a message"
                problem = f"{name} is no longer in the file box. Add it again, or {then}."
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
                    st.session_state["words_failed"] = False
                    if in_process():  # the only IDs a correction can be attached to
                        st.session_state.setdefault("issued", set()).update(r["prediction_id"] for r in rows)
                        st.session_state.setdefault("model_said", {}).update(
                            (r["prediction_id"], r.get("label_name")) for r in rows
                        )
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
    elif st.session_state.pop("show_predict", False):
        st.html(SHOW_PREDICT.format(run=st.session_state["example_presses"]), unsafe_allow_javascript=True)
    return words_slot  # filled by main(), once the page is set up
