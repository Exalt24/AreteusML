"""The INT8 model has to give the same answers on a processor with VNNI and one without."""

import numpy as np
import pytest

from ml import int8

ort = pytest.importorskip("onnxruntime")


def product(options) -> int:
    session = ort.InferenceSession(str(int8.PROBE), options, providers=["CPUExecutionProvider"])
    return int(session.run(None, {session.get_inputs()[0].name: np.full((8, 64), 255, dtype=np.uint8)})[0][0, 0])


def test_the_serving_options_multiply_exactly_on_this_processor():
    # Holds on both kinds of machine: with VNNI it is exact anyway, without it the exact kernels are on
    assert product(int8.session_options()) == int8.EXACT


@pytest.mark.parametrize("wrong", [True, False])
def test_the_exact_kernels_are_asked_for_only_where_the_fast_ones_overflow(monkeypatch, wrong):
    monkeypatch.setattr(int8, "saturates", lambda: wrong)
    options = int8.session_options()

    if wrong:
        assert options.get_session_config_entry("session.x64quantprecision") == "1"
    else:
        with pytest.raises(RuntimeError):
            options.get_session_config_entry("session.x64quantprecision")
