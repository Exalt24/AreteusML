"""Keras baseline: TF-IDF text vectorization plus dense layers, trained on CPU.

The model takes raw strings, so the saved model needs no separate vectorizer.
TensorFlow is an optional dependency (``uv sync --extra tf``) and is imported
only when a function here is called.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ml.utils.reproducibility import SEED


@dataclass(frozen=True)
class KerasBaselineConfig:
    max_tokens: int = 10_000
    ngrams: int = 2
    hidden_units: int = 256
    dropout: float = 0.3
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 15
    patience: int = 2
    seed: int = SEED

    def as_dict(self) -> dict:
        return asdict(self)


def _import_keras():
    # Quiet the C++ logs and keep the run on the CPU: this baseline is meant to be cheap.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import keras

    return keras


def build_keras_baseline(train_texts: pd.Series, num_classes: int, config: KerasBaselineConfig):
    """Build and compile the model; the TF-IDF layer is adapted on ``train_texts`` only."""
    keras = _import_keras()
    keras.utils.set_random_seed(config.seed)

    vectorizer = keras.layers.TextVectorization(
        max_tokens=config.max_tokens,
        output_mode="tf_idf",
        ngrams=config.ngrams,
        standardize="lower_and_strip_punctuation",
    )
    vectorizer.adapt(np.asarray(train_texts.astype(str)))

    inputs = keras.Input(shape=(), dtype="string", name="text")
    x = vectorizer(inputs)
    x = keras.layers.Dense(config.hidden_units, activation="relu")(x)
    x = keras.layers.Dropout(config.dropout)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="intent")(x)

    model = keras.Model(inputs, outputs, name="keras_tfidf_baseline")
    model.compile(
        optimizer=keras.optimizers.Adam(config.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def fit_keras_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: KerasBaselineConfig | None = None,
    num_classes: int | None = None,
):
    """Train with early stopping on validation loss; returns ``(model, history_dict)``."""
    keras = _import_keras()
    config = config or KerasBaselineConfig()
    num_classes = num_classes or int(max(train_df["label"].max(), val_df["label"].max()) + 1)

    model = build_keras_baseline(train_df["text"], num_classes, config)
    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.patience, restore_best_weights=True)
    history = model.fit(
        np.asarray(train_df["text"].astype(str)),
        train_df["label"].to_numpy(),
        validation_data=(np.asarray(val_df["text"].astype(str)), val_df["label"].to_numpy()),
        epochs=config.max_epochs,
        batch_size=config.batch_size,
        callbacks=[early_stop],
        verbose=0,
    )
    return model, history.history


def predict_labels(model, texts: pd.Series) -> np.ndarray:
    """Predicted class ids for raw strings."""
    probs = model.predict(np.asarray(texts.astype(str)), verbose=0)
    return probs.argmax(axis=1)
