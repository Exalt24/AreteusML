"""Version stamps for data splits and training configs.

A stamp is a set of SHA-256 digests recorded on every run, so two runs can be
compared only when they saw the same rows and used the same settings.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd

STAMP_VERSION = 1


def dataset_sha256(df: pd.DataFrame, text_col: str = "text", label_col: str = "label") -> str:
    """Hash the (text, label) rows of a split.

    The digest ignores row order and the DataFrame index, so the same rows in a
    different order give the same hash, and any changed text or label changes it.
    """
    rows = sorted((str(t), int(label)) for t, label in zip(df[text_col], df[label_col], strict=True))
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def config_sha256(config: dict[str, Any]) -> str:
    """Hash a training config, independent of key order."""
    payload = json.dumps(config, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_stamp(
    splits: dict[str, pd.DataFrame],
    config: dict[str, Any],
    text_col: str = "text",
    label_col: str = "label",
) -> dict[str, str | int]:
    """Return the flat stamp dict logged as MLflow params and tags.

    Keys: ``stamp_version``, ``config_sha256``, ``data_<split>_sha256`` and
    ``data_<split>_rows`` for each split, and ``stamp_id`` (a digest over all of them).
    """
    stamp: dict[str, str | int] = {"stamp_version": STAMP_VERSION, "config_sha256": config_sha256(config)}
    for name in sorted(splits):
        df = splits[name]
        stamp[f"data_{name}_sha256"] = dataset_sha256(df, text_col, label_col)
        stamp[f"data_{name}_rows"] = len(df)
    stamp["stamp_id"] = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return stamp
