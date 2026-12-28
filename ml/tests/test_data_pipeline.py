"""Tests for data loading and splitting pipeline."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def banking77_df():
    """Full-sized Banking77-like DataFrame."""
    np.random.seed(42)
    n_per_class = 20
    n_classes = 77
    texts = [f"Banking query {i} for class {c}" for c in range(n_classes) for i in range(n_per_class)]
    labels = np.repeat(np.arange(n_classes), n_per_class).tolist()
    return pd.DataFrame({"text": texts, "label": labels})


class TestLoadBanking77:
    def test_official_files_stay_apart(self):
        """The test file must never be mixed into the training rows."""
        train_df = pd.DataFrame({"text": ["query 1", "query 2"], "label": [0, 1]})
        test_df = pd.DataFrame({"text": ["query 3"], "label": [2]})

        with patch("ml.data.load_data.pd.read_parquet", side_effect=[train_df, test_df]):
            from ml.data.load_data import load_banking77

            train_file, test_file = load_banking77()

        assert train_file["text"].tolist() == ["query 1", "query 2"]
        assert test_file["text"].tolist() == ["query 3"]


class TestTrainValSplit:
    def split(self, df):
        with patch("ml.data.load_data.set_seed"):
            from ml.data.load_data import split_train_val

            return split_train_val(df)

    def test_proportions(self, banking77_df):
        train, val = self.split(banking77_df)
        assert abs(len(val) / len(banking77_df) - 0.15) < 0.01
        assert len(train) + len(val) == len(banking77_df)

    def test_no_row_in_both(self, banking77_df):
        train, val = self.split(banking77_df)
        assert set(train.index).isdisjoint(set(val.index))

    def test_every_intent_in_both(self, banking77_df):
        train, val = self.split(banking77_df)
        everything = set(banking77_df["label"].unique())
        assert set(train["label"].unique()) == everything
        assert set(val["label"].unique()) == everything

    def test_reproducible(self, banking77_df):
        first_train, first_val = self.split(banking77_df)
        again_train, again_val = self.split(banking77_df)
        pd.testing.assert_frame_equal(first_train, again_train)
        pd.testing.assert_frame_equal(first_val, again_val)
