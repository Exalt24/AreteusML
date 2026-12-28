import numpy as np

from ml.training.robustness import review_line


def test_the_review_line_counts_what_is_marked_and_what_is_left():
    picked, labels = np.array([1, 2, 3, 4]), np.array([1, 2, 0, 0])
    sure = np.array([0.99, 0.6, 0.7, 0.95])

    assert review_line(picked, sure, labels, 0.8) == {
        "threshold": 0.8,
        "share_marked": 0.5,
        "accuracy_unmarked": 0.5,
        "errors_marked": 0.5,
    }
