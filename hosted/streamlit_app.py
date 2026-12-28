"""Entry point for a host that runs one process: the dashboard with the model inside it."""

import os
import sys
from pathlib import Path

os.environ.setdefault("IN_PROCESS_MODEL", "1")
os.environ.setdefault("ORT_THREADS", "2")  # the host gives two cores at most
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

import app

app.setup_logging()
app.main()
