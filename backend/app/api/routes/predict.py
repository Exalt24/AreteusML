"""Prediction endpoints."""

import hashlib
import time
import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from loguru import logger
from pydantic import BaseModel, Field

from backend.app.core.cache import cache_prediction, get_cached_prediction
from backend.app.middleware.rate_limit import limiter
from backend.app.services.audit import log_prediction
from backend.app.services.inference import explain, predict_batch, predict_single
from monitoring.alerts import AlertManager
from monitoring.performance_tracker import PerformanceTracker

_tracker = PerformanceTracker()
_alert_manager = AlertManager()

router = APIRouter()

CONFIDENCE_THRESHOLD = 0.5


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Text to classify")


class PredictBatchRequest(BaseModel):
    texts: list[str] = Field(..., min_items=1, max_items=100, description="Texts to classify")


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


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()


def _no_model(error: OSError) -> HTTPException:
    """A fresh checkout has no trained model: say so, since trying again cannot help."""
    logger.error(f"Model not available: {error}")
    return HTTPException(status_code=503, detail="No trained model is available.")


@router.post("", response_model=PredictionResponse)
@limiter.limit("100/minute")
async def predict(request: Request, body: PredictRequest, background_tasks: BackgroundTasks):
    """Single text classification."""
    cache_key = _text_hash(body.text)

    cached = await get_cached_prediction(cache_key)
    if cached is not None:
        logger.debug(f"Cache hit for {cache_key[:12]}...")
        cached["prediction_id"] = uuid.uuid4().hex
        # A correction names this ID, so it has to lead back to the message.
        background_tasks.add_task(log_prediction, body.text, dict(cached))
        return cached

    start = time.perf_counter()
    try:
        result = await predict_single(body.text)
    except OSError as e:
        raise _no_model(e) from e
    latency_ms = (time.perf_counter() - start) * 1000

    prediction_id = uuid.uuid4().hex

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

    await cache_prediction(cache_key, response.model_dump())
    background_tasks.add_task(log_prediction, body.text, response.model_dump())
    background_tasks.add_task(
        _tracker.record_prediction,
        latency_ms=round(latency_ms, 2),
        confidence=result.confidence,
        label=result.label_name,
    )
    background_tasks.add_task(
        _alert_manager.check_all_alerts,
        {"mean_confidence": result.confidence, "latency_p95": round(latency_ms, 2)},
    )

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
        cache_key = _text_hash(text)
        await cache_prediction(cache_key, pred.model_dump())

    background_tasks.add_task(
        lambda: [log_prediction(t, p.model_dump()) for t, p in zip(body.texts, predictions, strict=False)]
    )

    return BatchPredictionResponse(predictions=predictions, total_latency_ms=round(total_latency, 2))
