"""Feedback endpoints for human-in-the-loop corrections."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Request
from loguru import logger
from pydantic import BaseModel, BeforeValidator, Field

from backend.app.middleware.rate_limit import limiter
from backend.app.services.audit import get_feedback_stats, log_feedback, was_predicted
from ml.training.labels import LABEL_NAMES

router = APIRouter(prefix="/feedback")


def _whole_characters(text):
    return text.encode("utf-8", "replace").decode("utf-8") if isinstance(text, str) else text


class FeedbackRequest(BaseModel):
    prediction_id: Annotated[str, BeforeValidator(_whole_characters)] = Field(
        ..., min_length=1, max_length=64, description="ID of the prediction to correct"
    )
    correct_label: int = Field(..., ge=0, le=len(LABEL_NAMES) - 1, description="The correct label")
    correct_label_name: str | None = Field(None, max_length=100, description="Ignored: the name follows the number")
    comment: Annotated[str | None, BeforeValidator(_whole_characters)] = Field(None, max_length=1000)


class FeedbackResponse(BaseModel):
    status: str
    feedback_id: str


class FeedbackStats(BaseModel):
    total_corrections: int
    top_corrected_classes: list[dict]


@router.post("", response_model=FeedbackResponse)
@limiter.limit("50/minute")
async def submit_feedback(request: Request, body: FeedbackRequest):
    """Submit a correction for a prediction."""
    logger.info(f"Feedback received for prediction {body.prediction_id}: label={body.correct_label}")
    try:
        known = await was_predicted(body.prediction_id)
    except Exception as e:
        logger.error(f"Prediction log not read: {e}")
        raise HTTPException(status_code=503, detail="The correction could not be saved.") from e
    if not known:
        raise HTTPException(status_code=422, detail="No prediction has that ID.")
    try:
        feedback_id = await log_feedback(
            prediction_id=body.prediction_id,
            correct_label=body.correct_label,
            correct_label_name=LABEL_NAMES[body.correct_label],
            comment=body.comment,
        )
    except Exception as e:
        logger.error(f"Correction not saved: {e}")
        raise HTTPException(status_code=503, detail="The correction could not be saved.") from e
    return FeedbackResponse(status="recorded", feedback_id=feedback_id)


@router.get("/stats", response_model=FeedbackStats)
async def feedback_stats():
    """Get feedback statistics."""
    try:
        stats = await get_feedback_stats()
    except Exception as e:
        logger.error(f"Correction statistics not read: {e}")
        raise HTTPException(status_code=503, detail="The corrections could not be read.") from e
    return FeedbackStats(
        total_corrections=stats["total_corrections"],
        top_corrected_classes=stats["top_corrected_classes"],
    )
