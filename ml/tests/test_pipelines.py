"""The Dagster pipeline and the data step, run for real on a few rows."""

import mlflow
import pandas as pd
import pandera.errors
import pytest
from dagster import Definitions, build_asset_context, materialize

from ml.data import load_data
from ml.mlops.registry import sqlite_uri
from ml.pipelines import monitoring_pipeline as monitoring
from ml.pipelines.definitions import defs
from ml.pipelines.training_pipeline import MLflowResource, registered_model


def test_the_definitions_load():
    Definitions.validate_loadable(defs)


def test_the_monitoring_job_runs_and_finds_no_drift_between_two_equal_files(tmp_path):
    frame = pd.DataFrame({"predicted_label": [1, 2, 3, 4] * 20, "confidence": [0.9, 0.8, 0.95, 0.7] * 20})
    frame.to_parquet(tmp_path / "reference.parquet")
    frame.to_parquet(tmp_path / "current.parquet")
    config = monitoring.MonitoringConfig(
        reference_data_path=str(tmp_path / "reference.parquet"),
        current_data_path=str(tmp_path / "current.parquet"),
    )

    result = materialize(
        [
            monitoring.reference_data,
            monitoring.current_predictions,
            monitoring.drift_report,
            monitoring.alert_check,
            monitoring.retrain_trigger,
        ],
        resources={"monitoring_config": config},
    )

    assert result.success
    assert result.output_for_node("drift_report")["drift_share"] == 0.0
    assert result.output_for_node("retrain_trigger")["should_retrain"] is False


def test_a_good_model_is_registered_in_the_local_store(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    store = MLflowResource(tracking_uri=sqlite_uri(tmp_path / "store" / "mlflow.db"), experiment_name="test")
    try:
        name = registered_model(build_asset_context(), str(model_dir), {"f1_weighted": 0.93}, store)
        weak = registered_model(build_asset_context(), str(model_dir), {"f1_weighted": 0.5}, store)
    finally:
        mlflow.set_tracking_uri(None)
        mlflow.set_registry_uri(None)

    assert name == "banking77-modernbert/v1"
    assert weak == "NOT_REGISTERED"


def test_the_data_step_stops_on_a_label_outside_the_77(tmp_path, monkeypatch):
    bad = pd.DataFrame({"text": [f"message {i}" for i in range(40)], "label": [0, 99] * 20})
    monkeypatch.setattr(load_data, "load_banking77", lambda: (bad, bad))
    monkeypatch.setattr(load_data, "PROCESSED_DIR", tmp_path)

    with pytest.raises(pandera.errors.SchemaError):
        load_data.main()

    assert not list(tmp_path.iterdir())
