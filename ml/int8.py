"""Keep the INT8 model's answers the same on processors without VNNI.

ONNX Runtime's fast 8 bit multiply adds two products in 16 bits there, which overflows with large values. The
published model then scored 91.9% where it scores 92.8% elsewhere. ``session.x64quantprecision`` turns on the
exact kernels. It costs about a third more time, so a small probe decides whether this machine needs it.
"""

from functools import cache
from pathlib import Path

import numpy as np

PROBE = Path(__file__).with_name("int8_probe.onnx")  # one MatMulInteger whose int8 weights are all 127
EXACT = 64 * 255 * 127  # 64 inputs of 255 times 64 weights of 127


@cache
def saturates() -> bool:
    """True when this processor gets the probe's multiplication wrong."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(PROBE), providers=["CPUExecutionProvider"])
    got = session.run(None, {session.get_inputs()[0].name: np.full((8, 64), 255, dtype=np.uint8)})[0]
    return int(got[0, 0]) != EXACT


def session_options():
    """Options for a session on the INT8 model."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    if saturates():
        options.add_session_config_entry("session.x64quantprecision", "1")
    return options
