import numpy as np

from ml.training.robustness import confused_pairs, hardest_intents, review_line


def test_the_review_line_counts_what_is_marked_and_what_is_left():
    picked, labels = np.array([1, 2, 3, 4]), np.array([1, 2, 0, 0])
    sure = np.array([0.99, 0.6, 0.7, 0.95])

    assert review_line(picked, sure, labels, 0.8) == {
        "threshold": 0.8,
        "share_marked": 0.5,
        "accuracy_unmarked": 0.5,
        "errors_marked": 0.5,
    }


def test_the_commonest_mix_up_comes_first_with_a_message_that_shows_it():
    labels, picked = np.array([0, 0, 0, 1, 2]), np.array([1, 1, 0, 2, 2])

    assert confused_pairs(picked, labels, ["m0", "m1", "m2", "m3", "m4"], ["a", "b", "c"], count=5) == [
        {"true": "a", "predicted": "b", "count": 2, "example": "m0"},
        {"true": "b", "predicted": "c", "count": 1, "example": "m3"},
    ]


def test_the_hardest_intents_come_worst_first():
    picked, labels = np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2])

    assert list(hardest_intents(picked, labels, ["a", "b", "c"], count=2)) == ["b", "c"]
