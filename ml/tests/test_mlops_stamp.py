"""Tests for the data and config version stamp."""

import pandas as pd

from ml.mlops.stamp import build_stamp, config_sha256, dataset_sha256


def _df():
    return pd.DataFrame({"text": ["card arrived", "lost my card", "top up failed"], "label": [0, 1, 2]})


class TestDatasetHash:
    def test_same_rows_same_hash(self):
        assert dataset_sha256(_df()) == dataset_sha256(_df())

    def test_row_order_does_not_change_hash(self):
        shuffled = _df().iloc[[2, 0, 1]].reset_index(drop=True)
        assert dataset_sha256(shuffled) == dataset_sha256(_df())

    def test_changed_label_changes_hash(self):
        changed = _df()
        changed.loc[0, "label"] = 5
        assert dataset_sha256(changed) != dataset_sha256(_df())

    def test_changed_text_changes_hash(self):
        changed = _df()
        changed.loc[1, "text"] = "lost my card!"
        assert dataset_sha256(changed) != dataset_sha256(_df())

    def test_dropped_row_changes_hash(self):
        assert dataset_sha256(_df().iloc[:2]) != dataset_sha256(_df())


class TestConfigHash:
    def test_key_order_does_not_matter(self):
        assert config_sha256({"a": 1, "b": 2}) == config_sha256({"b": 2, "a": 1})

    def test_value_change_changes_hash(self):
        assert config_sha256({"lr": 0.001}) != config_sha256({"lr": 0.002})


class TestStamp:
    def test_stamp_records_every_split_and_the_config(self):
        splits = {"train": _df(), "val": _df().iloc[:2], "test": _df().iloc[1:]}
        stamp = build_stamp(splits, {"lr": 0.1})
        for name, df in splits.items():
            assert stamp[f"data_{name}_sha256"] == dataset_sha256(df)
            assert stamp[f"data_{name}_rows"] == len(df)
        assert stamp["config_sha256"] == config_sha256({"lr": 0.1})
        assert len(stamp["stamp_id"]) == 16

    def test_stamp_id_changes_with_config(self):
        splits = {"train": _df()}
        assert build_stamp(splits, {"lr": 0.1})["stamp_id"] != build_stamp(splits, {"lr": 0.2})["stamp_id"]
