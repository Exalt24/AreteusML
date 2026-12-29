"""Shared fixtures for backend tests."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture
def no_stand_in_outlives_its_test():
    """A stand-in left behind changes what every later test is testing."""
    from backend.app.core import model_loader
    from backend.app.services import inference

    real = (model_loader.get_model, inference.get_model)
    yield
    assert (model_loader.get_model, inference.get_model) == real, "this test left a stand-in for get_model"


@pytest.fixture(autouse=True)
def alerts_go_to_a_temporary_file(no_stand_in_outlives_its_test, tmp_path, monkeypatch):
    """The API appends alerts to a file the repository tracks."""
    from backend.app.api.routes import predict

    monkeypatch.setattr(predict._alert_manager, "alert_log_path", tmp_path / "alerts.jsonl")


@pytest.fixture
def sample_text():
    return "I need to activate my new card"


@pytest.fixture
def sample_texts():
    return [
        "I need to activate my new card",
        "How do I check my balance?",
        "I want to transfer money to another account",
    ]


@pytest.fixture
def mock_prediction_result():
    """A mock PredictionResult dataclass instance."""
    from unittest.mock import MagicMock

    result = MagicMock()
    result.label = 5
    result.confidence = 0.92
    result.label_name = "activate_my_card"
    result.latency_ms = 12.5
    return result


@pytest.fixture
def mock_low_confidence_result():
    """A mock PredictionResult with low confidence."""
    result = MagicMock()
    result.label = 10
    result.confidence = 0.3
    result.label_name = "check_balance"
    result.latency_ms = 15.0
    return result


@pytest.fixture
def mock_model():
    """Mock model dict matching get_model() return shape."""
    model = MagicMock()
    tokenizer = MagicMock()
    return {
        "model": model,
        "tokenizer": tokenizer,
        "session": MagicMock(),
        "backend": "onnx",
        "label_map": {"0": "activate_my_card", "5": "check_balance"},
        "model_path": "/mock/path/model.onnx",
    }


@pytest.fixture
def mock_redis():
    """Mock async Redis client."""
    redis = AsyncMock()
    redis.get = AsyncMock(return_value=None)
    redis.setex = AsyncMock()
    redis.ping = AsyncMock()
    redis.close = AsyncMock()
    return redis


@pytest.fixture
def test_client(monkeypatch):
    """FastAPI TestClient with all external dependencies mocked."""
    with (
        patch("backend.app.core.model_loader.get_model") as mock_get_model,
        patch("backend.app.core.model_loader.cleanup_model"),
        # main.py holds its own names for these, so startup has to be patched there too.
        patch("backend.app.main.get_model"),
        patch("backend.app.main.cleanup_model"),
        patch("backend.app.main.get_redis"),
        patch("backend.app.main.close_redis"),
        patch("backend.app.core.cache.get_redis") as mock_get_redis,
        patch("backend.app.core.cache.close_redis"),
        patch("backend.app.services.inference.get_model") as mock_inf_model,
    ):
        mock_redis = AsyncMock()
        mock_redis.ping = AsyncMock()
        mock_redis.get = AsyncMock(return_value=None)
        mock_redis.setex = AsyncMock()
        mock_redis.close = AsyncMock()
        mock_get_redis.return_value = mock_redis

        mock_model_data = {
            "model": MagicMock(),
            "tokenizer": MagicMock(),
            "session": MagicMock(),
            "backend": "onnx",
            "label_map": {"0": "activate_my_card"},
            "model_path": "/mock/model.onnx",
        }
        mock_get_model.return_value = mock_model_data
        mock_inf_model.return_value = mock_model_data

        from fastapi.testclient import TestClient

        from backend.app.main import app

        with TestClient(app) as client:
            yield client
        # A test's own patches come off while the stand-ins above are still in place. Undone later, they
        # would put a stand-in back for good.
        monkeypatch.undo()


@pytest.fixture
def auth_headers():
    """Valid JWT auth headers for admin endpoints."""
    from backend.app.core.security import create_access_token

    token = create_access_token(data={"sub": "admin", "role": "admin"})
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def expired_token_headers():
    """Expired JWT auth headers."""
    from datetime import timedelta

    from backend.app.core.security import create_access_token

    token = create_access_token(
        data={"sub": "admin", "role": "admin"},
        expires_delta=timedelta(seconds=-1),
    )
    return {"Authorization": f"Bearer {token}"}
