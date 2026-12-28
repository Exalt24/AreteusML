"""What the README and the helpers promise, checked against the files."""

import re
import sys
from pathlib import Path

from ml.pipelines.training_pipeline import MLflowResource
from scripts import run_all

ROOT = Path(__file__).resolve().parents[2]


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_each_box_in_the_diagram_has_one_label():
    diagram = read("README.md").split("```mermaid")[1].split("```")[0]
    labels: dict[str, set[str]] = {}
    for node, label in re.findall(r"\b([A-Za-z0-9]+)[\[{(]+([^\]})]+)[\]})]+", diagram):
        labels.setdefault(node, set()).add(label)

    assert len(labels) > 5
    assert {node: found for node, found in labels.items() if len(found) > 1} == {}


def test_make_runs_the_dev_tools_with_the_dev_extra():
    calls = re.findall(r"uv run (.*)(?:ruff|pytest)", read("Makefile"))

    assert calls
    assert all("--extra dev" in options for options in calls)


def test_the_mlflow_screen_and_the_pipeline_read_where_training_writes():
    # The training scripts set no address, so they write to MLflow's default, mlflow.db here.
    assert MLflowResource().tracking_uri.endswith("/mlflow.db")
    assert "mlops_store" not in MLflowResource().tracking_uri
    assert '"sqlite:///mlflow.db"' in read("scripts/run_all.py")


def test_a_service_that_fails_leaves_its_output_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "LOG_DIR", tmp_path)
    failing = {"cmd": [sys.executable, "-c", "raise SystemExit('port taken')"], "url": "", "label": "x"}
    monkeypatch.setitem(run_all.SERVICES, "x", failing)

    run_all.start_service("x").wait(timeout=60)

    assert "port taken" in (tmp_path / "x.log").read_text(encoding="utf-8")
