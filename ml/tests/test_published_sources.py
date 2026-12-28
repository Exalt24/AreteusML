"""What gets published carries no local path, and a re-run reads the same base model and data."""

import re
from pathlib import Path

import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("torch")

from ml.data import load_data  # noqa: E402 - only where the training packages are installed
from ml.training import export_onnx, hyperparameter_search, train  # noqa: E402


def test_the_exporter_stack_traces_are_dropped_before_publishing():
    node = onnx.helper.make_node("Relu", ["a"], ["b"])
    node.metadata_props.add(key="pkg.torch.onnx.stack_trace", value="C:/somewhere/private.py")
    model = onnx.helper.make_model(onnx.helper.make_graph([node], "g", [], []))

    export_onnx.drop_file_paths(model)

    assert b"private.py" not in model.SerializeToString()


def test_the_dataset_and_the_base_model_are_fixed_commits():
    for url in (load_data.TRAIN_URL, load_data.TEST_URL):
        assert re.search(r"/resolve/[0-9a-f]{40}/", url), url
    for module in (train, hyperparameter_search):
        assert re.fullmatch(r"[0-9a-f]{40}", module.MODEL_REVISION)


def test_no_script_reads_the_dataset_from_a_branch_that_can_move():
    root = Path(__file__).resolve().parents[2]
    folders = ("backend", "dashboard", "llm", "ml", "monitoring", "notebooks", "runpod", "scripts")
    moving = [
        str(path.relative_to(root))
        for folder in folders
        for path in (root / folder).rglob("*.py")
        if path != Path(__file__).resolve() and "refs%2Fconvert" in path.read_text(encoding="utf-8")
    ]
    assert moving == []
