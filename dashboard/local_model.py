"""Predictions made inside the dashboard process, for a host that runs only this one process."""

from __future__ import annotations

import sys
import threading
import time
import uuid
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# One visitor's model runs at a time: eight long messages side by side ran a 690 MB host out of memory.
_busy = threading.Lock()


@st.cache_resource(show_spinner="Starting the model. The first start downloads 180 MB...")
def model() -> dict:
    from backend.app.core.model_loader import get_model
    from scripts.download_model import download

    download()
    return get_model()


def classify(messages: list[str]) -> list[dict]:
    from backend.app.services.inference import classify_text, needs_review

    data = model()
    rows = []
    for message in messages:
        with _busy:  # taken per message, so one long list does not hold every other visitor until it ends
            r = classify_text(data, message.strip())
        time.sleep(0.01)
        rows.append(
            {
                "label": r.label,
                "confidence": r.confidence,
                "label_name": r.label_name,
                "latency_ms": r.latency_ms,
                "low_confidence": needs_review(r.confidence),
                "alternatives": r.alternatives,
                "prediction_id": uuid.uuid4().hex,
                "text": message,
            }
        )
    return rows


def explain(message: str) -> dict:
    from backend.app.services.inference import explain, intent_probabilities

    model()

    def in_turn(data, text):
        with _busy:  # per run: a long message is dozens of runs, and others go between them
            found = intent_probabilities(data, text)
        time.sleep(0.01)
        return found

    return explain(message.strip(), in_turn)
