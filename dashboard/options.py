"""Addresses, folders, limits and the text that more than one page uses."""

from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


DASHBOARD_DIR = Path(__file__).parent


CSS_FILE = DASHBOARD_DIR / "css" / "custom.css"


# The address, not the name: on Windows `localhost` tries IPv6 first and loses two seconds a call.
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


REPO_URL = "https://github.com/Exalt24/AreteusML"


MODEL_CARD = f"{REPO_URL}/blob/main/docs/model-card.md"


# The reports of the published run are committed here, so a fresh checkout has something to show.
PUBLISHED = PROJECT_ROOT / "results"


def reports(own: Path, published: Path, marker: str) -> Path:
    """Your own run's files once you have trained, the committed ones until then."""
    return own if (own / marker).exists() else published


# The same limits the API enforces (backend/app/api/routes), so the page refuses first and says why.
MAX_CHARS = 10_000


MAX_MESSAGES = 100


MAX_COMMENT = 1_000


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


def in_process() -> bool:
    """No API: the model runs in this process."""
    return os.getenv("IN_PROCESS_MODEL") == "1"


def artifacts_dir() -> Path:
    if "ARTIFACTS_DIR" in os.environ:
        return Path(os.environ["ARTIFACTS_DIR"])
    return reports(PROJECT_ROOT / "artifacts", PUBLISHED, "modernbert/test_metrics.json")


def modernbert_dir() -> Path:
    return artifacts_dir() / "modernbert"


def baseline_dir() -> Path:
    if "ARTIFACTS_DIR" in os.environ:
        return artifacts_dir() / "baseline"
    # Your own baselines count even before you have trained ModernBERT
    return reports(PROJECT_ROOT / "artifacts" / "baseline", PUBLISHED / "baseline", "baseline_metrics.json")


def explainability_dir(marker: str = "shap_summary.png") -> Path:
    """The folder to read one kind of picture or list from: yours when you have made it, else the published one."""
    own = PROJECT_ROOT / "ml" / "explainability" / "outputs"
    return own if any(own.glob(marker)) else PUBLISHED / "explainability"
