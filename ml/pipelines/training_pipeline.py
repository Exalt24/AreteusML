"""Dagster training pipeline assets for Banking77 intent classification."""

import contextlib
import random
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from dagster import AssetExecutionContext, ConfigurableResource, asset
from loguru import logger
from mlflow.exceptions import MlflowException

from ml.mlops.registry import GatedRegistry, sqlite_uri
from ml.validation.data_validator import validate_split

REGISTERED_NAME = "banking77-modernbert"

# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


class MLflowResource(ConfigurableResource):
    tracking_uri: str = sqlite_uri("mlflow.db")
    experiment_name: str = "banking77-modernbert"


class ModelPathResource(ConfigurableResource):
    base_dir: str = "artifacts/models"
    data_dir: str = "artifacts/data"


def _open_store(resource: MLflowResource) -> GatedRegistry:
    """The local MLflow database, with its artifacts kept beside it."""
    Path(resource.tracking_uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    return GatedRegistry(resource.tracking_uri, resource.experiment_name, REGISTERED_NAME)


# ---------------------------------------------------------------------------
# Helpers - lightweight data augmentation
# ---------------------------------------------------------------------------


def _synonym_replace(text: str, n: int = 1) -> str:
    """Naive synonym replacement: swap random words with a simple synonym map."""
    synonym_map = {
        "money": "funds",
        "transfer": "send",
        "account": "profile",
        "card": "payment card",
        "bank": "financial institution",
        "pay": "remit",
        "cash": "money",
        "check": "verify",
        "lost": "missing",
        "stolen": "taken",
        "block": "freeze",
        "pin": "security code",
        "fee": "charge",
        "balance": "amount",
        "deposit": "credit",
        "withdraw": "debit",
    }
    words = text.split()
    replaced = 0
    for i, w in enumerate(words):
        lower = w.lower()
        if lower in synonym_map and replaced < n:
            words[i] = synonym_map[lower]
            replaced += 1
    return " ".join(words)


def _random_swap(text: str, n: int = 1) -> str:
    """Randomly swap two words in the sentence."""
    words = text.split()
    if len(words) < 2:
        return text
    for _ in range(n):
        i, j = random.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    return " ".join(words)


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------


@asset(group_name="training")
def raw_data(context: AssetExecutionContext, model_paths: ModelPathResource) -> pd.DataFrame:
    """Load Banking77 dataset and save as parquet."""
    logger.info("Loading Banking77 dataset from HuggingFace parquet export")
    train_url = (
        "https://huggingface.co/datasets/PolyAI/banking77/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
    )
    test_url = (
        "https://huggingface.co/datasets/PolyAI/banking77/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
    )
    train_df = pd.read_parquet(train_url)
    test_df = pd.read_parquet(test_url)

    data_dir = Path(model_paths.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "raw_train.parquet"
    test_path = data_dir / "raw_test.parquet"
    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    logger.info(f"Saved {len(train_df)} train and {len(test_df)} test samples to {data_dir}")
    context.log.info(f"Raw data: {len(train_df)} train, {len(test_df)} test")
    return train_df


@asset(group_name="training")
def validated_data(context: AssetExecutionContext, raw_data: pd.DataFrame) -> pd.DataFrame:
    """Run Pandera schema validation on raw data."""
    validated = validate_split(raw_data, "train")
    context.log.info(f"Validated {len(validated)} rows")
    return validated


@asset(group_name="training")
def augmented_data(
    context: AssetExecutionContext,
    validated_data: pd.DataFrame,
    model_paths: ModelPathResource,
) -> pd.DataFrame:
    """Augment underrepresented classes via synonym replacement and random swap."""
    label_counts = validated_data["label"].value_counts()
    median_count = int(label_counts.median())

    logger.info(f"Median class count: {median_count}")

    augmented_rows: list[dict] = []
    for label, count in label_counts.items():
        if count >= median_count:
            continue
        subset = validated_data[validated_data["label"] == label]
        needed = median_count - count
        for _ in range(needed):
            row = subset.sample(1).iloc[0]
            text = row["text"]
            new_text = _synonym_replace(text) if random.random() < 0.5 else _random_swap(text)  # noqa: S311
            augmented_rows.append({"text": new_text, "label": label})

    aug_df = pd.DataFrame(augmented_rows)
    combined = pd.concat([validated_data, aug_df], ignore_index=True)

    data_dir = Path(model_paths.data_dir)
    combined.to_parquet(data_dir / "augmented_train.parquet", index=False)

    logger.info(f"Augmented {len(augmented_rows)} samples; total: {len(combined)}")
    context.log.info(f"Augmented data: {len(combined)} total rows (+{len(augmented_rows)} new)")
    return combined


@asset(group_name="training")
def trained_model(
    context: AssetExecutionContext,
    augmented_data: pd.DataFrame,
    mlflow_resource: MLflowResource,
    model_paths: ModelPathResource,
) -> str:
    """Fine-tune ModernBERT on the augmented training data.

    Ten epochs on batches of 2 with no early stopping, so it needs a GPU and takes a while.
    The published model came from `python -m ml.training.train`.
    """
    from ml.training.train import train_modernbert  # local import to avoid top-level heavy deps

    _open_store(mlflow_resource)

    output_dir = Path(model_paths.base_dir) / "modernbert-banking77"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting ModernBERT fine-tuning with {len(augmented_data)} samples")

    with mlflow.start_run(run_name="training-pipeline"):
        mlflow.log_param("train_samples", len(augmented_data))
        model_path = train_modernbert(
            train_df=augmented_data,
            output_dir=str(output_dir),
        )
        mlflow.log_param("model_path", model_path)

    logger.info(f"Model saved to {model_path}")
    context.log.info(f"Trained model at {model_path}")
    return str(model_path)


@asset(group_name="training")
def evaluated_model(
    context: AssetExecutionContext,
    trained_model: str,
    mlflow_resource: MLflowResource,
    model_paths: ModelPathResource,
) -> dict:
    """Score the freshly trained model on the official test file."""
    from ml.training.evaluate import compute_metrics  # local imports: torch is heavy
    from ml.training.train import load_model_and_predict

    test_df = pd.read_parquet(Path(model_paths.data_dir) / "raw_test.parquet")
    predicted = load_model_and_predict(trained_model, test_df["text"].tolist())
    metrics = {k: float(v) for k, v in compute_metrics(test_df["label"].to_numpy(), np.array(predicted)).items()}

    _open_store(mlflow_resource)
    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_metrics(metrics)

    logger.info(f"Evaluation metrics: {metrics}")
    context.log.info(f"Scored {len(test_df)} test messages")
    return metrics


@asset(group_name="training")
def registered_model(
    context: AssetExecutionContext,
    trained_model: str,
    evaluated_model: dict,
    mlflow_resource: MLflowResource,
) -> str:
    """Register the trained model in MLflow if it clears the bar (weighted F1 of 0.90)."""
    f1 = evaluated_model.get("f1_weighted", 0.0)
    threshold = 0.90

    if f1 < threshold:
        msg = f"F1 {f1:.4f} below threshold {threshold}. Model NOT registered."
        logger.warning(msg)
        context.log.warning(msg)
        return "NOT_REGISTERED"

    logger.info(f"F1 {f1:.4f} meets threshold {threshold}. Registering model.")

    registry = _open_store(mlflow_resource)
    with mlflow.start_run(run_name="registration") as run:
        mlflow.log_metrics(evaluated_model)
        mlflow.log_artifacts(trained_model, artifact_path="model")

    with contextlib.suppress(MlflowException):  # raises when the name already exists
        registry.client.create_registered_model(REGISTERED_NAME)
    version = registry.client.create_model_version(
        name=REGISTERED_NAME, source=f"{run.info.artifact_uri}/model", run_id=run.info.run_id
    )
    context.log.info(f"Registered {REGISTERED_NAME} v{version.version}")
    return f"{REGISTERED_NAME}/v{version.version}"
