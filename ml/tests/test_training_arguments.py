"""Every TrainingArguments call uses names the installed transformers accepts."""

import ast
import inspect
from pathlib import Path

import pytest
from transformers import TrainingArguments

ROOT = Path(__file__).resolve().parents[2]
FILES = [
    "ml/training/train.py",
    "ml/training/hyperparameter_search.py",
    "ml/training/train_fewshot.py",
    "notebooks/kaggle_train.py",
    "ml/pipelines/training_pipeline.py",
]


@pytest.mark.parametrize("name", FILES)
def test_keywords_exist(name):
    accepted = set(inspect.signature(TrainingArguments).parameters)
    for node in ast.walk(ast.parse((ROOT / name).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "TrainingArguments":
            unknown = [k.arg for k in node.keywords if k.arg and k.arg not in accepted]
            assert not unknown, f"{name}:{node.lineno} {unknown}"
