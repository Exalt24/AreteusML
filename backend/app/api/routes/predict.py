"""Prediction endpoints."""

import hashlib
import time
import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from loguru import logger
from prometheus_client import Histogram
from pydantic import BaseModel, BeforeValidator, Field, StringConstraints

from backend.app.core import model_loader
from backend.app.core.cache import cache_prediction, get_cached_prediction
from backend.app.middleware.rate_limit import limiter
from backend.app.services.audit import log_prediction, remember
from backend.app.services.inference import explain, predict_batch, predict_single
from monitoring.alerts import AlertManager
from monitoring.performance_tracker import PerformanceTracker

_tracker = PerformanceTracker()
_alert_manager = AlertManager()

router = APIRouter(prefix="/predict")

# Below this an answer is marked for review. results/robustness.json says what that catches.
CONFIDENCE_THRESHOLD = 0.8
ALERT_MIN_MESSAGES = 20

PREDICTION_CONFIDENCE = Histogram(
    "prediction_confidence",
    "Confidence of the intent the model chose",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)


def _whole_characters(text):
    """Text cut in the middle of an emoji arrives with half a character, which nothing downstream can encode."""
    return text.encode("utf-8", "replace").decode("utf-8").strip() if isinstance(text, str) else text


Message = Annotated[str, BeforeValidator(_whole_characters)]
# Each message in a batch has the same limits as a single one.
BatchMessage = Annotated[str, StringConstraints(min_length=1, max_length=10000), BeforeValidator(_whole_characters)]


class PredictRequest(BaseModel):
    text: Message = Field(..., min_length=1, max_length=10000, description="Text to classify")


class PredictBatchRequest(BaseModel):
    texts: list[BatchMessage] = Field(..., min_length=1, max_length=100, description="Texts to classify")


class PredictionResponse(BaseModel):
    label: int
    confidence: float
    label_name: str
    prediction_id: str
    latency_ms: float
    low_confidence: bool = False
    message: str | None = None
    alternatives: list[dict] = Field(default_factory=list, description="The likeliest intents, best first")


class ExplainResponse(BaseModel):
    label_name: str
    confidence: float
    words: list[dict]
    words_left_out: int = 0


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    total_latency_ms: float


def _cache_key(text: str) -> str:
    """The model tells capitals apart, so the key does too, and it changes when the model file does."""
    try:
        version = model_loader.get_model().get("version", "")
    except OSError as e:
        raise _no_model(e) from e
    return hashlib.sha256(f"{version}\n{text.strip()}".encode()).hexdigest()


def _monitor(answers: list[tuple[float, float, str]]) -> None:
    """Record each answer, then hold the alert thresholds against the last five minutes, not one message."""
    for latency_ms, confidence, label in answers:
        _tracker.record_prediction(latency_ms=latency_ms, confidence=confidence, label=label)
    summary = _tracker.get_metrics_summary("5min")
    if summary["count"] >= ALERT_MIN_MESSAGES:
        _alert_manager.check_all_alerts(
            {"mean_confidence": summary["confidence_mean"], "latency_p95": summary["latency_p95"]}
        )


def _no_model(error: OSError) -> HTTPException:
    """A fresh checkout has no trained model: say so, since trying again cannot help."""
    logger.error(f"Model not available: {error}")
    return HTTPException(status_code=503, detail="No trained model is available.")


@router.post("", response_model=PredictionResponse)
@limiter.limit("100/minute")
async def predict(request: Request, body: PredictRequest, background_tasks: BackgroundTasks):
    """Single text classification."""
    cache_key = _cache_key(body.text)

    looked_up = time.perf_counter()
    cached = await get_cached_prediction(cache_key)
    if cached is not None:
        cached["latency_ms"] = round((time.perf_counter() - looked_up) * 1000, 2)  # this request's time
        logger.debug(f"Cache hit for {cache_key[:12]}...")
        cached["prediction_id"] = uuid.uuid4().hex
        remember(cached["prediction_id"])
        # A correction names this ID, so it has to lead back to the message.
        background_tasks.add_task(log_prediction, body.text, dict(cached))
        PREDICTION_CONFIDENCE.observe(cached["confidence"])
        seen = (cached["latency_ms"], cached["confidence"], cached["label_name"])
        background_tasks.add_task(_monitor, [seen])
        return cached

    start = time.perf_counter()
    try:
        result = await predict_single(body.text)
    except OSError as e:
        raise _no_model(e) from e
    latency_ms = (time.perf_counter() - start) * 1000

    prediction_id = uuid.uuid4().hex
    remember(prediction_id)

    response = PredictionResponse(
        label=result.label,
        confidence=result.confidence,
        label_name=result.label_name,
        prediction_id=prediction_id,
        latency_ms=round(latency_ms, 2),
        low_confidence=result.confidence < CONFIDENCE_THRESHOLD,
        message="Low confidence - consider human review" if result.confidence < CONFIDENCE_THRESHOLD else None,
        alternatives=result.alternatives,
    )

    PREDICTION_CONFIDENCE.observe(result.confidence)
    await cache_prediction(cache_key, response.model_dump())
    background_tasks.add_task(log_prediction, body.text, response.model_dump())
    background_tasks.add_task(_monitor, [(round(latency_ms, 2), result.confidence, result.label_name)])

    return response


@router.post("/explain", response_model=ExplainResponse)
@limiter.limit("30/minute")
def explain_prediction(request: Request, body: PredictRequest):
    """Which words the answer leans on. A plain function, so the model calls run off the event loop."""
    try:
        return explain(body.text)
    except OSError as e:
        raise _no_model(e) from e


@router.post("/batch", response_model=BatchPredictionResponse)
@limiter.limit("20/minute")
async def predict_batch_endpoint(request: Request, body: PredictBatchRequest, background_tasks: BackgroundTasks):
    """Batch text classification."""
    start = time.perf_counter()
    try:
        results = await predict_batch(body.texts)
    except OSError as e:
        raise _no_model(e) from e
    total_latency = (time.perf_counter() - start) * 1000

    predictions = []
    for text, result in zip(body.texts, results, strict=False):
        pred = PredictionResponse(
            label=result.label,
            confidence=result.confidence,
            label_name=result.label_name,
            prediction_id=uuid.uuid4().hex,
            latency_ms=round(result.latency_ms, 2),
            low_confidence=result.confidence < CONFIDENCE_THRESHOLD,
            message="Low confidence - consider human review" if result.confidence < CONFIDENCE_THRESHOLD else None,
            alternatives=result.alternatives,
        )
        predictions.append(pred)
        remember(pred.prediction_id)
        PREDICTION_CONFIDENCE.observe(result.confidence)
        await cache_prediction(_cache_key(text), pred.model_dump())

    background_tasks.add_task(
        lambda: [log_prediction(t, p.model_dump()) for t, p in zip(body.texts, predictions, strict=False)]
    )

    background_tasks.add_task(_monitor, [(p.latency_ms, p.confidence, p.label_name) for p in predictions])

    return BatchPredictionResponse(predictions=predictions, total_latency_ms=round(total_latency, 2))
