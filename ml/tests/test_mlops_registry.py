"""Tests for the gated model registry. Everything runs offline against a temporary SQLite MLflow store."""

import mlflow.sklearn
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from ml.mlops.registry import CHAMPION_ALIAS, GatedRegistry, sqlite_uri
from ml.mlops.run import cap_per_class, run
from ml.mlops.stamp import build_stamp

pytestmark = pytest.mark.filterwarnings("ignore")

TOPICS = {
    0: ["card", "arrive", "delivery", "post"],
    1: ["transfer", "send", "wire", "bank"],
    2: ["pin", "code", "forgot", "reset"],
}


def synthetic_split(n_per_class: int, offset: int = 0) -> pd.DataFrame:
    rows = []
    for label, words in TOPICS.items():
        for i in range(n_per_class):
            rows.append((f"{words[i % 4]} {words[(i + 1) % 4]} please {i + offset}", label))
    return pd.DataFrame(rows, columns=["text", "label"])


def stamp_for(val: pd.DataFrame, lr: float = 0.1) -> dict:
    return build_stamp({"train": synthetic_split(5), "val": val, "test": synthetic_split(2, 99)}, {"lr": lr})


def register(registry: GatedRegistry, run_name: str, val_f1: float, stamp: dict):
    model = DummyClassifier(strategy="most_frequent").fit([[0], [1]], [0, 1])
    return registry.log_candidate(
        run_name=run_name,
        log_model=lambda: mlflow.sklearn.log_model(model, name="model"),
        params={"model": run_name},
        metrics={"val_f1_macro": val_f1},
        stamp=stamp,
    )


@pytest.fixture
def registry(tmp_path):
    return GatedRegistry(sqlite_uri(tmp_path / "mlflow.db"), "test-exp", "test-model")


class TestPromotionGate:
    def test_first_model_above_floor_becomes_champion(self, registry):
        cand = register(registry, "baseline", 0.70, stamp_for(synthetic_split(4)))
        decision = registry.promote_if_better(cand, floor=0.5)
        assert decision.promoted
        assert registry.champion_version() == cand.version

    def test_first_model_under_floor_is_refused(self, registry):
        cand = register(registry, "weak", 0.30, stamp_for(synthetic_split(4)))
        decision = registry.promote_if_better(cand, floor=0.5)
        assert not decision.promoted
        assert registry.champion_version() is None

    def test_better_model_is_promoted_and_alias_moves(self, registry):
        stamp = stamp_for(synthetic_split(4))
        first = register(registry, "baseline", 0.70, stamp)
        registry.promote_if_better(first, floor=0.5)
        better = register(registry, "better", 0.80, stamp)
        decision = registry.promote_if_better(better, min_improvement=0.01)
        assert decision.promoted
        assert decision.champion_version == first.version
        assert registry.champion_version() == better.version

    def test_worse_model_is_refused_and_champion_stays(self, registry):
        stamp = stamp_for(synthetic_split(4))
        first = register(registry, "baseline", 0.70, stamp)
        registry.promote_if_better(first, floor=0.5)
        worse = register(registry, "worse", 0.65, stamp)
        decision = registry.promote_if_better(worse)
        assert not decision.promoted
        assert registry.champion_version() == first.version

    def test_gain_smaller_than_min_improvement_is_refused(self, registry):
        stamp = stamp_for(synthetic_split(4))
        first = register(registry, "baseline", 0.70, stamp)
        registry.promote_if_better(first, floor=0.5)
        barely = register(registry, "barely", 0.703, stamp)
        assert not registry.promote_if_better(barely, min_improvement=0.01).promoted
        assert registry.champion_version() == first.version

    def test_better_metric_on_a_different_eval_split_is_refused(self, registry):
        first = register(registry, "baseline", 0.70, stamp_for(synthetic_split(4)))
        registry.promote_if_better(first, floor=0.5)
        other_split = register(registry, "other", 0.95, stamp_for(synthetic_split(4, offset=1000)))
        decision = registry.promote_if_better(other_split)
        assert not decision.promoted
        assert "not comparable" in decision.reason
        assert registry.champion_version() == first.version


class TestRecordedStamp:
    def test_version_and_run_carry_the_data_and_config_hashes(self, registry):
        stamp = stamp_for(synthetic_split(4))
        cand = register(registry, "baseline", 0.70, stamp)
        registry.promote_if_better(cand, floor=0.5)
        for key in ("data_train_sha256", "data_val_sha256", "data_test_sha256", "config_sha256", "stamp_id"):
            assert registry.version_tag(cand.version, f"stamp.{key}") == stamp[key]
        run_data = registry.client.get_run(cand.run_id).data
        assert run_data.params["stamp.data_val_sha256"] == stamp["data_val_sha256"]
        assert run_data.tags["stamp.config_sha256"] == stamp["config_sha256"]

    def test_decision_is_written_to_the_version_tags(self, registry):
        stamp = stamp_for(synthetic_split(4))
        first = register(registry, "baseline", 0.70, stamp)
        registry.promote_if_better(first, floor=0.5)
        worse = register(registry, "worse", 0.60, stamp)
        registry.promote_if_better(worse)
        assert registry.version_tag(first.version, "gate.decision") == "promoted"
        assert registry.version_tag(worse.version, "gate.decision") == "refused"
        assert registry.version_tag(worse.version, "gate.champion_version") == first.version

    def test_champion_alias_is_the_registered_alias_name(self, registry):
        cand = register(registry, "baseline", 0.70, stamp_for(synthetic_split(4)))
        registry.promote_if_better(cand, floor=0.5)
        mv = registry.client.get_model_version_by_alias("test-model", CHAMPION_ALIAS)
        assert str(mv.version) == cand.version

    def test_champion_loads_and_predicts(self, registry):
        cand = register(registry, "baseline", 0.70, stamp_for(synthetic_split(4)))
        registry.promote_if_better(cand, floor=0.5)
        preds = registry.load_champion().predict(pd.DataFrame({"x": [0, 1]}))
        assert len(preds) == 2


class TestReproducibleRun:
    @staticmethod
    def _write_data(data_dir):
        data_dir.mkdir()
        synthetic_split(30).to_parquet(data_dir / "train.parquet")
        synthetic_split(8, 500).to_parquet(data_dir / "val.parquet")
        synthetic_split(8, 900).to_parquet(data_dir / "test.parquet")

    def test_two_runs_give_identical_stamps_and_metrics(self, tmp_path):
        data_dir = tmp_path / "data"
        self._write_data(data_dir)
        kwargs = {"data_dir": data_dir, "candidates": ("logreg", "linear_svm"), "floor": 0.1}
        a = run(store=tmp_path / "a" / "m.db", **kwargs)
        b = run(store=tmp_path / "b" / "m.db", **kwargs)
        for ra, rb in zip(a, b, strict=True):
            for key in ("stamp_id", "config_sha256", "data_train_sha256", "data_val_sha256", "data_test_sha256"):
                assert ra[key] == rb[key]
            assert ra["val_f1_macro"] == rb["val_f1_macro"]
            assert ra["test_accuracy"] == rb["test_accuracy"]

    def test_changing_the_training_cap_changes_the_data_hash(self, tmp_path):
        data_dir = tmp_path / "data"
        self._write_data(data_dir)
        full = run(store=tmp_path / "a" / "m.db", data_dir=data_dir, candidates=("logreg",), floor=0.1)
        capped = run(
            store=tmp_path / "b" / "m.db", data_dir=data_dir, candidates=("logreg",), floor=0.1, train_per_class=10
        )
        assert full[0]["data_train_sha256"] != capped[0]["data_train_sha256"]
        assert full[0]["data_val_sha256"] == capped[0]["data_val_sha256"]

    def test_cap_per_class_is_deterministic_and_bounded(self):
        df = synthetic_split(12)
        a, b = cap_per_class(df, 5), cap_per_class(df, 5)
        assert a.equals(b)
        assert a.groupby("label").size().max() == 5
