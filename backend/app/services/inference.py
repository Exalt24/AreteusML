"""Inference service for text classification."""

import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from fastapi.concurrency import run_in_threadpool

from backend.app.core.model_loader import get_model

TOP_K = 3
MAX_EXPLAINED_WORDS = 40

# The fast tokenizer raises "Already borrowed" when two threads use it at once. Model runs are safe side by side.
_tokenizer_lock = threading.Lock()


def _tokenize(tokenizer, text: str, tensors: str):
    with _tokenizer_lock:
        return tokenizer(text, return_tensors=tensors, truncation=True, max_length=512, padding=True)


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


def as_written(text: str) -> str:
    """The model tells capitals apart and learned from ordinary typing, so a message all in capitals is lowered."""
    return text.lower() if text.isupper() else text


def _probabilities(model_data: dict, text: str) -> np.ndarray:
    """How likely the model thinks each intent is for one message."""
    tokenizer = model_data["tokenizer"]
    text = as_written(text)
    if model_data["backend"] == "onnx":
        inputs = _tokenize(tokenizer, text, "np")
        session = model_data["session"]
        input_names = [i.name for i in session.get_inputs()]
        ort_inputs = {k: v.astype(np.int64) for k, v in inputs.items() if k in input_names}
        logits = session.run(None, ort_inputs)[0]
    else:
        import torch

        inputs = _tokenize(tokenizer, text, "pt")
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
    """Run inference on a single text, off the event loop so other requests are still answered."""
    return await run_in_threadpool(lambda: _classify(get_model(), text))


async def predict_batch(texts: list[str]) -> list[PredictionResult]:
    """Run inference on a batch of texts, off the event loop: a long batch takes many seconds."""

    def classify_all() -> list[PredictionResult]:
        model_data = get_model()
        return [_classify(model_data, text) for text in texts]

    return await run_in_threadpool(classify_all)


def _without(text: str, word: re.Match) -> str:
    """The message with one word taken out and nothing else: line breaks change the answer too, so they stay."""
    before, after = text[: word.start()], text[word.end() :]
    if after[:1] in (" ", "\t"):
        after = after.lstrip(" \t")
    else:
        before = before.rstrip(" \t")
    return (before + after).strip()


def explain(text: str) -> dict:
    """Which words the answer leans on: drop one word at a time and see how far the confidence falls."""
    model_data = get_model()
    probs = _probabilities(model_data, text)
    label = int(np.argmax(probs))
    words = list(re.finditer(r"\S+", text))
    weights = []
    for word in words[:MAX_EXPLAINED_WORDS]:
        without = _probabilities(model_data, _without(text, word))[label]
        weights.append({"word": word.group(), "weight": round(float(probs[label] - without), 4)})
    return {
        "label_name": _get_label_name(label, model_data.get("label_map", {})),
        "confidence": round(float(probs[label]), 4),
        "words": weights,
        "words_left_out": max(0, len(words) - MAX_EXPLAINED_WORDS),
    }
