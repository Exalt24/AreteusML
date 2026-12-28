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
# An answer less sure than this is marked for a person to look at
CONFIDENCE_THRESHOLD = 0.8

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


def needs_review(confidence: float) -> bool:
    return confidence < CONFIDENCE_THRESHOLD


def _softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _get_label_name(label: int, label_map: dict) -> str:
    return label_map.get(str(label), f"class_{label}")


def _mostly_capitals(line: str) -> bool:
    cased = [c for c in line if c.isupper() or c.islower()]
    return bool(cased) and sum(c.isupper() for c in cased) > 0.6 * len(cased)


def as_written(text: str) -> str:
    """The model tells capitals apart and learned from ordinary typing, so shouted lines are lowered.

    Line by line, so a signature or a "thanks" does not leave the rest in capitals.
    """
    return "\n".join(line.lower() if _mostly_capitals(line) else line for line in text.split("\n"))


def intent_probabilities(model_data: dict, text: str) -> np.ndarray:
    """How likely the model thinks each intent is for one message."""
    tokenizer = model_data["tokenizer"]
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


def classify_text(model_data: dict, text: str) -> PredictionResult:
    label_map = model_data.get("label_map", {})
    start = time.perf_counter()
    probs = intent_probabilities(model_data, as_written(text))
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
    return await run_in_threadpool(lambda: classify_text(get_model(), text))


async def predict_batch(texts: list[str]) -> list[PredictionResult]:
    """Run inference on a batch of texts, off the event loop: a long batch takes many seconds."""

    def classify_all() -> list[PredictionResult]:
        model_data = get_model()
        return [classify_text(model_data, text) for text in texts]

    return await run_in_threadpool(classify_all)


def _without(text: str, word: re.Match) -> str:
    """The message with one word taken out and nothing else: line breaks change the answer too, so they stay."""
    before, after = text[: word.start()], text[word.end() :]
    if after[:1] in (" ", "\t"):
        after = after.lstrip(" \t")
    else:
        before = before.rstrip(" \t")
    return (before + after).strip()


def explain(text: str, probabilities=None) -> dict:
    """Which words the answer leans on: drop one word at a time and see how far the confidence falls.

    `probabilities` stands in for the model run, for a caller that takes turns between runs.
    """
    model_data = get_model()
    run = probabilities or intent_probabilities
    # Decided once for the whole message: taking a word out must not switch the lowering on or off.
    read = as_written(text)
    probs = run(model_data, read)
    label = int(np.argmax(probs))
    words = list(re.finditer(r"\S+", read))
    # The words are listed as they were typed.
    typed = text if len(text) == len(read) else read
    weights = []
    for word in words[:MAX_EXPLAINED_WORDS]:
        without = run(model_data, _without(read, word))[label]
        weights.append({"word": typed[word.start() : word.end()], "weight": round(float(probs[label] - without), 4)})
    return {
        "label_name": _get_label_name(label, model_data.get("label_map", {})),
        "confidence": round(float(probs[label]), 4),
        "words": weights,
        "words_left_out": max(0, len(words) - MAX_EXPLAINED_WORDS),
    }
