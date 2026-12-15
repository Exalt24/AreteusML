"""Reproducible tracked run: train candidates, log them, register them, gate the promotion.

    python -m ml.mlops.run                       # LogReg, SVM and Keras on the saved Banking77 split
    python -m ml.mlops.run --train-per-class 20  # cap the training rows per class

Candidates run in order. The first one that clears the floor becomes the champion
(the registered baseline); each later one is promoted only if it beats the current
champion on the validation macro F1. Test metrics are logged but never used by the gate.
The result table is printed and written as JSON.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.mlops.registry import GatedRegistry, sqlite_uri
from ml.mlops.stamp import build_stamp
from ml.training.evaluate import compute_metrics
from ml.utils.reproducibility import SEED, set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "ml" / "data" / "processed"
DEFAULT_STORE = PROJECT_ROOT / "mlops_store" / "mlflow.db"
MODEL_NAME = "banking77-intent"
EXPERIMENT = "banking77-mlops"

TFIDF_PARAMS = {"max_features": 10_000, "ngram_range": [1, 2], "sublinear_tf": True}


def load_splits(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    splits = {}
    for name in ("train", "val", "test"):
        path = data_dir / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m ml.data.load_data` first.")
        splits[name] = pd.read_parquet(path)[["text", "label"]].reset_index(drop=True)
    return splits


def cap_per_class(df: pd.DataFrame, n: int | None, seed: int = SEED) -> pd.DataFrame:
    """Deterministic cap of ``n`` rows per class (all rows when ``n`` is None)."""
    if n is None:
        return df
    shuffled = df.sample(frac=1.0, random_state=seed)
    return shuffled.groupby("label").head(n).sort_index().reset_index(drop=True)


def _split_metrics(y_true, y_pred, prefix: str) -> dict[str, float]:
    m = compute_metrics(y_true, y_pred)
    return {f"{prefix}_{k}": float(v) for k, v in m.items()}


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=PROJECT_ROOT,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sklearn_candidate(name: str, clf_name: str, splits: dict[str, pd.DataFrame]):
    """Train a TF-IDF scikit-learn pipeline; returns (config, metrics, log_model, seconds)."""
    classifiers = {
        "logreg": LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED),
        "linear_svm": LinearSVC(class_weight="balanced", random_state=SEED, max_iter=2000),
    }
    config = {"model": name, "framework": "scikit-learn", "classifier": clf_name, "tfidf": TFIDF_PARAMS, "seed": SEED}
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", classifiers[clf_name]),
        ]
    )
    start = time.perf_counter()
    pipe.fit(splits["train"]["text"], splits["train"]["label"])
    seconds = time.perf_counter() - start
    metrics = {}
    for part in ("val", "test"):
        metrics.update(_split_metrics(splits[part]["label"], pipe.predict(splits[part]["text"]), part))
    metrics["train_seconds"] = seconds
    return config, metrics, lambda: mlflow.sklearn.log_model(pipe, name="model"), seconds


def keras_candidate(name: str, splits: dict[str, pd.DataFrame]):
    """Train the Keras baseline; returns (config, metrics, log_model, seconds)."""
    import mlflow.keras

    from ml.training.train_keras_baseline import KerasBaselineConfig, fit_keras_baseline, predict_labels

    cfg = KerasBaselineConfig()
    config = {"model": name, "framework": "keras", **cfg.as_dict()}
    start = time.perf_counter()
    model, history = fit_keras_baseline(splits["train"], splits["val"], cfg, num_classes=77)
    seconds = time.perf_counter() - start
    metrics = {}
    for part in ("val", "test"):
        metrics.update(_split_metrics(splits[part]["label"], predict_labels(model, splits[part]["text"]), part))
    metrics["train_seconds"] = seconds
    metrics["epochs_run"] = float(len(history["loss"]))
    return config, metrics, lambda: mlflow.keras.log_model(model, name="model"), seconds


def run(
    store: Path = DEFAULT_STORE,
    data_dir: Path = DATA_DIR,
    train_per_class: int | None = None,
    candidates: tuple[str, ...] = ("logreg", "linear_svm", "keras"),
    floor: float = 0.5,
    min_improvement: float = 0.005,
) -> list[dict]:
    set_seed(SEED)
    store.parent.mkdir(parents=True, exist_ok=True)
    splits = load_splits(data_dir)
    splits["train"] = cap_per_class(splits["train"], train_per_class)
    registry = GatedRegistry(sqlite_uri(store), EXPERIMENT, MODEL_NAME)
    git_sha = _git_sha()

    labels = {"logreg": "TF-IDF + LogReg", "linear_svm": "TF-IDF + LinearSVM", "keras": "Keras TF-IDF + Dense"}
    results: list[dict] = []
    for key in candidates:
        logger.info(f"Training {labels[key]} on {len(splits['train'])} rows")
        if key == "keras":
            config, metrics, log_model, _ = keras_candidate(labels[key], splits)
        else:
            config, metrics, log_model, _ = sklearn_candidate(labels[key], key, splits)
        config["train_per_class"] = train_per_class
        stamp = build_stamp(splits, config)
        stamp["git_sha"] = git_sha
        cand = registry.log_candidate(
            run_name=labels[key], log_model=log_model, params=config, metrics=metrics, stamp=stamp
        )
        decision = registry.promote_if_better(cand, floor=floor, min_improvement=min_improvement)
        logger.info(
            f"v{cand.version} {labels[key]}: {'PROMOTED' if decision.promoted else 'REFUSED'} - {decision.reason}"
        )
        results.append(
            {
                "model": labels[key],
                "version": cand.version,
                "run_id": cand.run_id,
                "val_f1_macro": metrics["val_f1_macro"],
                "test_accuracy": metrics["test_accuracy"],
                "test_f1_macro": metrics["test_f1_macro"],
                "train_seconds": round(metrics["train_seconds"], 2),
                "gate": "promoted" if decision.promoted else "refused",
                "gate_reason": decision.reason,
                "stamp_id": stamp["stamp_id"],
                "config_sha256": stamp["config_sha256"],
                "data_train_sha256": stamp["data_train_sha256"],
                "data_val_sha256": stamp["data_val_sha256"],
                "data_test_sha256": stamp["data_test_sha256"],
                "rows": {k: len(v) for k, v in splits.items()},
            }
        )
    return results


def print_table(results: list[dict]) -> str:
    lines = [
        "| Model | Registry version | Val F1 macro | Test accuracy | Test F1 macro | Train seconds | Gate |",
        "|-------|------------------|--------------|---------------|---------------|---------------|------|",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} | v{r['version']} | {r['val_f1_macro']:.4f} | {r['test_accuracy']:.4f} | "
            f"{r['test_f1_macro']:.4f} | {r['train_seconds']} | {r['gate']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE, help="SQLite file for the MLflow store")
    parser.add_argument("--train-per-class", type=int, default=None)
    parser.add_argument("--candidates", default="logreg,linear_svm,keras")
    parser.add_argument("--floor", type=float, default=0.5)
    parser.add_argument("--min-improvement", type=float, default=0.005)
    parser.add_argument("--out", type=Path, default=None, help="write the results as JSON")
    args = parser.parse_args(argv)

    results = run(
        store=args.store,
        train_per_class=args.train_per_class,
        candidates=tuple(args.candidates.split(",")),
        floor=args.floor,
        min_improvement=args.min_improvement,
    )
    table = print_table(results)
    sys.stdout.write(table + "\n")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
