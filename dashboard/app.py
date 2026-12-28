"""AreteusML Dashboard - Artifact-driven model analytics and live inference."""

from __future__ import annotations

import sys
from pathlib import Path

# The page modules sit beside this file, whoever runs it
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

import httpx
import streamlit as st
from answers import fill_words
from loguru import logger
from options import API_URL, CSS_FILE, DASHBOARD_DIR, MODEL_CARD, REPO_URL, in_process
from page_comparison import page_model_comparison
from page_explainability import page_explainability
from page_feedback import page_feedback
from page_inference import page_inference
from page_overview import page_overview
from page_scripts import KEEP_FOCUS, MENU_FOCUS, arrive_on_new_page
from shared import remember_page


@st.cache_resource
def setup_logging() -> None:
    """Add the log file once per server process; Streamlit runs this script again on every click."""
    logger.add(DASHBOARD_DIR / "logs" / "dashboard.log", rotation="10 MB", retention="7 days", level="INFO")
    logger.info("Dashboard started")


def load_css() -> None:
    """Inject custom CSS into the Streamlit app."""
    if CSS_FILE.exists():
        st.markdown(f"<style>{CSS_FILE.read_text()}</style>", unsafe_allow_html=True)


# The first one is where a new visitor lands: the page with the message box.
PAGES = {
    "Inference": page_inference,
    "Overview": page_overview,
    "Model Comparison": page_model_comparison,
    "Explainability": page_explainability,
    "Feedback": page_feedback,
}


# Widgets whose value should still be there after a visit to another page.
KEPT = (
    "message_box",
    "one_per_line",
    "per_class_filter",
    "per_class_sort",
    "feedback_id_box",
    "correct_label_box",
    "comment_box",
)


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
        if in_process():
            st.caption("The model runs inside this demo. Messages are not stored, so do not type real account details.")
        else:
            st.caption(f"Live predictions come from {source}. The other pages read saved reports.")
        links = [f"[Source code]({REPO_URL})", f"[Model card]({MODEL_CARD})"]
        if local and not in_process():
            links.append(f"[API docs]({API_URL}/docs)")
        st.caption(" · ".join(links))

    words_slot = PAGES[page]()
    with st.sidebar:
        arrive_on_new_page()
        st.html(MENU_FOCUS + KEEP_FOCUS, unsafe_allow_javascript=True)
    # Last, because it is slow: run any earlier, the scroll and focus above would come seconds late
    fill_words(words_slot)


if __name__ == "__main__":
    setup_logging()
    main()
