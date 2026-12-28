# LIFESPAN: permanent
"""Which layers stay in full precision: score INT8 variants of the FP32 export on the validation split.

The test split is never read, so it plays no part in the choice. Writes results/int8_layer_sweep.json.

    uv run python -m ml.data.load_data
    uv run python -m ml.training.train
    uv run python -m ml.training.export_onnx
    uv run python scripts/int8_layer_sweep.py            # all variants, about 6 minutes on a desktop CPU
    uv run python scripts/int8_layer_sweep.py released   # one variant
"""

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoConfig, AutoTokenizer

from ml.int8 import session_options
from ml.training.export_onnx import MODEL_DIR, ONNX_DIR, feed_forward_output_layers

VAL_FILE = ROOT / "ml" / "data" / "processed" / "val.parquet"
OUTPUT = ROOT / "results" / "int8_layer_sweep.json"


def score(path: Path, tokenizer, frame: pd.DataFrame) -> tuple[float, float]:
    """Accuracy on the frame and mean milliseconds per message, one message at a time."""
    session = ort.InferenceSession(str(path), session_options(), providers=["CPUExecutionProvider"])
    right, spent = 0, 0.0
    for text, label in zip(frame["text"], frame["label"], strict=True):
        x = tokenizer(text, return_tensors="np", truncation=True, max_length=64)
        feed = {"input_ids": x["input_ids"].astype(np.int64), "attention_mask": x["attention_mask"].astype(np.int64)}
        start = time.perf_counter()
        logits = session.run(None, feed)[0]
        spent += time.perf_counter() - start
        right += int(logits.argmax() == label)
    return right / len(frame), spent / len(frame) * 1000


def eight_bit_weights(source: Path, target: Path) -> None:
    """8-bit weights with float arithmetic in the MatMul layers, then 8-bit word embeddings."""
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    quantizer = MatMulNBitsQuantizer(
        onnx.load(str(source)), bits=8, block_size=128, is_symmetric=True, accuracy_level=1
    )
    quantizer.process()
    middle = target.with_name("middle.onnx")
    quantizer.model.save_model_to_file(str(middle), use_external_data_format=True)
    quantize_dynamic(str(middle), str(target), weight_type=QuantType.QUInt8, op_types_to_quantize=["Gather"])
    for extra in target.parent.glob("middle.onnx*"):
        extra.unlink()


def main() -> None:
    fp32 = ONNX_DIR / "fp32" / "model.onnx"
    if not fp32.exists() or not VAL_FILE.exists():
        sys.exit("Run ml.data.load_data, ml.training.train and ml.training.export_onnx first.")
    config = AutoConfig.from_pretrained(MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(ONNX_DIR / "fp32")
    frame = pd.read_parquet(VAL_FILE)

    model = onnx.load(str(fp32))
    del model.graph.value_info[:]
    for node in model.graph.node:
        del node.metadata_props[:]
    closing = feed_forward_output_layers(model, config.intermediate_size, config.hidden_size)
    shapes = {i.name: tuple(i.dims) for i in model.graph.initializer}
    opening = [
        n.name
        for n in model.graph.node
        if n.op_type == "MatMul" and shapes.get(n.input[1]) == (config.hidden_size, 2 * config.intermediate_size)
    ]
    signed, per_channel = {"weight_type": QuantType.QInt8}, {"weight_type": QuantType.QInt8, "per_channel": True}
    matmul = {"op_types_to_quantize": ["MatMul", "Gemm"]}
    variants = {
        "default": signed,
        "per_channel": per_channel,
        "matmul_only": signed | matmul,
        "matmul_per_channel": per_channel | matmul,
        "uint8_per_channel": {"weight_type": QuantType.QUInt8, "per_channel": True},
        "embeddings_only": {"weight_type": QuantType.QUInt8, "op_types_to_quantize": ["Gather"]},
        "matmul_weights_only": per_channel | {"extra_options": {"MatMulConstBOnly": True}},
        "eight_bit_weights": None,
        "released": per_channel | {"nodes_to_exclude": closing},
        "opening_layers_full": per_channel | {"nodes_to_exclude": opening},
    }
    wanted = sys.argv[1:] or list(variants)

    results = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else {"variants": {}}
    results["split"], results["rows"] = "validation", len(frame)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "source.onnx"
        onnx.save(model, str(source))
        del model
        if "full_precision" not in results["variants"]:
            accuracy, ms = score(fp32, tokenizer, frame)
            size = sum(f.stat().st_size for f in fp32.parent.glob("model.onnx*"))
            results["variants"]["full_precision"] = {
                "accuracy": round(accuracy, 4),
                "mib": round(size / 1024**2),
                "ms": round(ms, 1),
            }
        for name in wanted:
            out = Path(folder) / name
            out.mkdir()
            target = out / "model.onnx"
            if variants[name] is None:
                eight_bit_weights(source, target)
            else:
                quantize_dynamic(str(source), str(target), **variants[name])
            accuracy, ms = score(target, tokenizer, frame)
            size = sum(f.stat().st_size for f in out.iterdir())
            results["variants"][name] = {
                "accuracy": round(accuracy, 4),
                "mib": round(size / 1024**2),
                "ms": round(ms, 1),
            }
            print(f"{name}: {results['variants'][name]}", flush=True)
            OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
