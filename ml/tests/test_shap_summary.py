"""The overview chart shows one figure per word, whatever shape SHAP returns."""

import numpy as np
import pytest

pytest.importorskip("shap")

from ml.explainability.shap_analysis import overall_importance

# 2 messages, 3 words, 2 intents
VALUES = np.array(
    [
        [[1.0, -3.0], [0.0, 0.0], [2.0, 2.0]],
        [[-1.0, 1.0], [0.0, 0.0], [2.0, -2.0]],
    ]
)


def test_each_word_gets_the_sum_over_intents_of_its_mean_size():
    assert overall_importance(VALUES).tolist() == [3.0, 0.0, 4.0]


def test_the_list_of_one_array_per_intent_gives_the_same():
    assert overall_importance([VALUES[:, :, 0], VALUES[:, :, 1]]).tolist() == [3.0, 0.0, 4.0]
