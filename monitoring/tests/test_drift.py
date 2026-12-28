"""The drift check runs: its library has broken on a dependency bump before."""

import numpy as np
import pandas as pd

from monitoring.drift_detection import detect_drift


def test_a_shifted_sample_is_reported_as_drift():
    rng = np.random.default_rng(1)
    reference = pd.DataFrame({"predicted_label": rng.integers(0, 5, 300), "confidence": rng.uniform(0.5, 1, 300)})
    current = pd.DataFrame({"predicted_label": rng.integers(0, 5, 300), "confidence": rng.uniform(0.1, 0.6, 300)})
    result = detect_drift(reference, current)
    assert result.drift_detected
    assert result.drifted_columns == ["confidence"]
