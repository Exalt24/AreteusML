"""Tests for the Keras TF-IDF baseline. Skipped when TensorFlow is not installed (``uv sync --extra tf``)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tensorflow")

from ml.training.train_keras_baseline import KerasBaselineConfig, fit_keras_baseline, predict_labels

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"

TOPICS = {
    0: ["card", "arrive", "delivery", "post"],
    1: ["transfer", "send", "wire", "bank"],
    2: ["pin", "code", "forgot", "reset"],
    3: ["fee", "charge", "cost", "price"],
}


def synthetic(n_per_class: int, offset: int) -> pd.DataFrame:
    rows = []
    for label, words in TOPICS.items():
        for i in range(n_per_class):
            rows.append((f"{words[i % 4]} {words[(i + 1) % 4]} about my account {i + offset}", label))
    return pd.DataFrame(rows, columns=["text", "label"])


def test_keras_baseline_trains_and_reaches_a_minimum_accuracy():
    train, val, test = synthetic(40, 0), synthetic(10, 1000), synthetic(10, 2000)
    cfg = KerasBaselineConfig(max_epochs=20, hidden_units=32, learning_rate=1e-2)
    model, history = fit_keras_baseline(train, val, cfg, num_classes=4)
    accuracy = (predict_labels(model, test["text"]) == test["label"].to_numpy()).mean()
    assert accuracy >= 0.9
    assert history["loss"][-1] < history["loss"][0]


def test_keras_baseline_takes_raw_strings_and_outputs_one_probability_row_per_text():
    train, val = synthetic(20, 0), synthetic(5, 1000)
    model, _ = fit_keras_baseline(train, val, KerasBaselineConfig(max_epochs=2, hidden_units=16), num_classes=4)
    probs = model.predict(np.array(["card arrive", "send wire"], dtype=object), verbose=0)
    assert probs.shape == (2, 4)
    assert probs.sum(axis=1) == pytest.approx([1.0, 1.0], abs=1e-4)


def test_same_seed_gives_the_same_predictions():
    train, val, test = synthetic(20, 0), synthetic(5, 1000), synthetic(5, 2000)
    cfg = KerasBaselineConfig(max_epochs=3, hidden_units=16)
    a, _ = fit_keras_baseline(train, val, cfg, num_classes=4)
    b, _ = fit_keras_baseline(train, val, cfg, num_classes=4)
    assert (predict_labels(a, test["text"]) == predict_labels(b, test["text"])).all()


@pytest.mark.slow
@pytest.mark.skipif(not (PROCESSED / "train.parquet").exists(), reason="run `python -m ml.data.load_data` first")
def test_keras_baseline_on_a_banking77_subset_beats_a_floor():
    """10 training rows per class (770 rows), scored on the full saved test split (the same split the other models use)."""
    train = pd.read_parquet(PROCESSED / "train.parquet").sample(frac=1.0, random_state=42).groupby("label").head(10)
    val = pd.read_parquet(PROCESSED / "val.parquet")
    test = pd.read_parquet(PROCESSED / "test.parquet")
    model, _ = fit_keras_baseline(train, val, KerasBaselineConfig(max_epochs=15), num_classes=77)
    accuracy = (predict_labels(model, test["text"]) == test["label"].to_numpy()).mean()
    assert accuracy >= 0.45  # chance on 77 classes is about 0.013
