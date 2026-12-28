"""The overview chart shows one figure per word, whatever shape SHAP returns."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

pytest.importorskip("shap")

from ml.explainability.shap_analysis import overall_importance, words_per_intent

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


def test_an_intent_lists_only_the_words_its_own_messages_use():
    # "age" is in the first intent's messages, "card" in the second's, "the" in all of them
    messages = csr_matrix(np.array([[1.0, 0, 1], [1, 0, 1], [0, 1, 1], [0, 1, 1]]))
    weights = np.array([[2.0, -2.0, 0.5], [-2.0, 2.0, 0.5]])
    top = words_per_intent(
        weights, np.array([0, 1]), messages, np.array([0, 0, 1, 1]), np.array(["age", "card", "the"]), ["0", "1"]
    )
    assert [word["feature"] for word in top["0"]] == ["age"]
    assert [word["feature"] for word in top["1"]] == ["card"]
