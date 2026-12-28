"""Model management endpoints."""

from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Response
from loguru import logger
from pydantic import BaseModel

from backend.app.core.model_loader import get_model, model_state, reload_model
from backend.app.core.security import get_current_user
from backend.app.services.inference import intent_probabilities

router = APIRouter(prefix="/model")


class ModelInfo(BaseModel):
    model_name: str
    model_path: str
    backend: str
    loaded_at: str | None
    status: str


class ModelHealth(BaseModel):
    healthy: bool
    inference_ok: bool
    message: str


@router.get("/info", response_model=ModelInfo)
async def model_info():
    """Current model version and metadata."""
    state = model_state()
    return ModelInfo(
        model_name=state.get("model_name", "unknown"),
        model_path=Path(state.get("model_path", "unknown")).name,  # no folders of the server
        backend=state.get("backend", "unknown"),
        loaded_at=state.get("loaded_at"),
        status=state.get("status", "unknown"),
    )


@router.get("/health", response_model=ModelHealth, responses={503: {"model": ModelHealth}})
async def model_health(response: Response):
    """Run a dummy prediction to verify model health."""
    try:
        intent_probabilities(get_model(), "health check")  # the path a prediction takes

        return ModelHealth(healthy=True, inference_ok=True, message="Model is operational")
    except Exception as e:
        logger.error(f"Model health check failed: {e}")
        response.status_code = 503
        return ModelHealth(healthy=False, inference_ok=False, message="The model is not available.")


@router.post("/reload")
async def model_reload(user: dict = Depends(get_current_user)):
    """Reload model from disk. Admin only."""
    logger.info(f"Model reload requested by {user.get('sub', 'unknown')}")
    try:
        reload_model()
        return {"status": "reloaded", "timestamp": datetime.now(UTC).isoformat()}
    except Exception as e:
        logger.error(f"Model reload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Reload failed: {e}") from e
