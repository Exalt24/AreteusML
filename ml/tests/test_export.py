"""The layers INT8 quantization must leave alone."""

import pytest

onnx = pytest.importorskip("onnx")

from ml.training.export_onnx import feed_forward_output_layers  # noqa: E402


def graph():
    """One block: a widening layer, the closing layer, and a product of two activations."""
    weights = {"wide": (8, 24), "close": (12, 8)}
    initializers = [
        onnx.helper.make_tensor(name, onnx.TensorProto.FLOAT, dims, [0.0] * (dims[0] * dims[1]))
        for name, dims in weights.items()
    ]
    nodes = [
        onnx.helper.make_node("MatMul", ["x", "wide"], ["a"], name="widen"),
        onnx.helper.make_node("MatMul", ["gated", "close"], ["b"], name="close"),
        onnx.helper.make_node("MatMul", ["a", "b"], ["c"], name="attention"),
    ]
    return onnx.helper.make_model(onnx.helper.make_graph(nodes, "block", [], [], initializer=initializers))


def test_only_the_closing_layer_stays_in_full_precision():
    assert feed_forward_output_layers(graph(), intermediate_size=12, hidden_size=8) == ["close"]
