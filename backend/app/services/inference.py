"""Inference service for text classification."""

import time
from dataclasses import dataclass, field

import numpy as np

from backend.app.core.model_loader import get_model

TOP_K = 3
MAX_EXPLAINED_WORDS = 40


@dataclass
class PredictionResult:
    label: int
    confidence: float
    label_name: str
    latency_ms: float
    alternatives: list[dict] = field(default_factory=list)


def _softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _get_label_name(label: int, label_map: dict) -> str:
    return label_map.get(str(label), f"class_{label}")


def _probabilities(model_data: dict, text: str) -> np.ndarray:
    """How likely the model thinks each intent is for one message."""
    tokenizer = model_data["tokenizer"]
    if model_data["backend"] == "onnx":
        inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=512, padding=True)
        session = model_data["session"]
        input_names = [i.name for i in session.get_inputs()]
        ort_inputs = {k: v.astype(np.int64) for k, v in inputs.items() if k in input_names}
        logits = session.run(None, ort_inputs)[0]
    else:
        import torch

        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
        with torch.no_grad():
            logits = model_data["model"](**inputs).logits.numpy()
    return _softmax(logits[0])


def _classify(model_data: dict, text: str) -> PredictionResult:
    label_map = model_data.get("label_map", {})
    start = time.perf_counter()
    probs = _probabilities(model_data, text)
    latency_ms = (time.perf_counter() - start) * 1000

    ranked = np.argsort(probs)[::-1][:TOP_K]
    label = int(ranked[0])
    return PredictionResult(
        label=label,
        confidence=round(float(probs[label]), 4),
        label_name=_get_label_name(label, label_map),
        latency_ms=round(latency_ms, 2),
        alternatives=[
            {"label_name": _get_label_name(int(i), label_map), "confidence": round(float(probs[i]), 4)} for i in ranked
        ],
    )


async def predict_single(text: str) -> PredictionResult:
    """Run inference on a single text."""
    return _classify(get_model(), text)


async def predict_batch(texts: list[str]) -> list[PredictionResult]:
    """Run inference on a batch of texts."""
    model_data = get_model()
    return [_classify(model_data, text) for text in texts]


def explain(text: str) -> dict:
    """Which words the answer leans on: drop one word at a time and see how far the confidence falls."""
    model_data = get_model()
    probs = _probabilities(model_data, text)
    label = int(np.argmax(probs))
    words = text.split()
    weights = []
    for i, word in enumerate(words[:MAX_EXPLAINED_WORDS]):
        rest = " ".join(words[:i] + words[i + 1 :])
        without = _probabilities(model_data, rest)[label]
        weights.append({"word": word, "weight": round(float(probs[label] - without), 4)})
    return {
        "label_name": _get_label_name(label, model_data.get("label_map", {})),
        "confidence": round(float(probs[label]), 4),
        "words": weights,
        "words_left_out": max(0, len(words) - MAX_EXPLAINED_WORDS),
    }
