"""Tests for feedback endpoints."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from backend.app.services import audit


@pytest.fixture
def _mock_feedback():
    with (
        patch("backend.app.api.routes.feedback.log_feedback", new_callable=AsyncMock) as mock_log,
        patch("backend.app.api.routes.feedback.get_feedback_stats", new_callable=AsyncMock) as mock_stats,
        patch("backend.app.api.routes.feedback.was_predicted", new_callable=AsyncMock, return_value=True),
    ):
        mock_log.return_value = "abc123feedbackid"
        mock_stats.return_value = {
            "total_corrections": 42,
            "top_corrected_classes": [
                {"label": 5, "label_name": "activate_my_card", "count": 10},
            ],
        }
        yield mock_log, mock_stats


@pytest.fixture
def _mock_feedback_empty_stats():
    with patch("backend.app.api.routes.feedback.get_feedback_stats", new_callable=AsyncMock) as mock_stats:
        mock_stats.return_value = {
            "total_corrections": 0,
            "top_corrected_classes": [],
        }
        yield


class TestSubmitFeedback:
    def test_submit_feedback(self, test_client, _mock_feedback):
        resp = test_client.post(
            "/feedback",
            json={
                "prediction_id": "pred_001",
                "correct_label": 5,
                "correct_label_name": "activate_my_card",
                "comment": "Wrong prediction",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "recorded"
        assert "feedback_id" in data

    def test_feedback_invalid_label(self, test_client, _mock_feedback):
        resp = test_client.post(
            "/feedback",
            json={
                "prediction_id": "pred_001",
                "correct_label": -1,
            },
        )
        assert resp.status_code == 422

    def test_feedback_missing_fields(self, test_client, _mock_feedback):
        resp = test_client.post("/feedback", json={})
        assert resp.status_code == 422

    def test_an_id_the_api_never_gave_out_is_refused(self, test_client, _mock_feedback):
        save, _ = _mock_feedback
        with patch("backend.app.api.routes.feedback.was_predicted", new_callable=AsyncMock, return_value=False):
            resp = test_client.post("/feedback", json={"prediction_id": "made_up", "correct_label": 1})

        assert resp.status_code == 422
        save.assert_not_called()

    def test_an_empty_id_is_refused(self, test_client, _mock_feedback):
        assert test_client.post("/feedback", json={"prediction_id": "", "correct_label": 1}).status_code == 422


class TestFeedbackStats:
    def test_feedback_stats(self, test_client, _mock_feedback):
        resp = test_client.get("/feedback/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_corrections"] == 42
        assert len(data["top_corrected_classes"]) > 0

    def test_feedback_stats_empty(self, test_client, _mock_feedback_empty_stats):
        resp = test_client.get("/feedback/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_corrections"] == 0
        assert data["top_corrected_classes"] == []


class TestStorageFailure:
    """A correction that was not stored must never be reported as saved."""

    def test_a_failed_save_is_an_error(self, test_client):
        with (
            patch("backend.app.api.routes.feedback.was_predicted", new_callable=AsyncMock, return_value=True),
            patch("backend.app.services.audit._get_engine", side_effect=PermissionError("read only")),
        ):
            resp = test_client.post("/feedback", json={"prediction_id": "a", "correct_label": 1})
        assert resp.status_code == 503

    def test_unreadable_statistics_are_an_error_not_zero(self, test_client):
        with patch("backend.app.services.audit._get_engine", side_effect=PermissionError("read only")):
            resp = test_client.get("/feedback/stats")
        assert resp.status_code == 503


def test_postgres_url_names_the_installed_driver():
    from sqlalchemy.engine import make_url

    from backend.app.core.config import settings

    dialect = make_url(settings.database_url).get_dialect()
    assert dialect.import_dbapi().__name__ == "psycopg2"


def test_an_id_is_known_from_this_process_or_from_the_log(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "_engine", None)
    monkeypatch.setattr(audit, "_sqlite_path", lambda: tmp_path / "audit.db")
    monkeypatch.setattr(audit.settings, "postgres_host", "")
    audit.log_prediction("where is my card", {"prediction_id": "a" * 32})
    audit._issued.clear()
    audit.remember("c" * 32)

    def known(prediction_id):
        return asyncio.run(audit.was_predicted(prediction_id))

    assert known("a" * 32)  # from the log, as after a restart
    assert known("c" * 32)  # before its log is written
    assert not known("b" * 32)
    assert not known("%")  # a wildcard is only a character


def test_only_the_standing_correction_is_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.settings, "postgres_host", "")
    monkeypatch.setattr(audit, "_sqlite_path", lambda: tmp_path / "audit.db")
    monkeypatch.setattr(audit, "_engine", None)
    for pid in ("changed", "withdrawn", "once"):
        audit.log_prediction("where is my card", {"prediction_id": pid, "label": 11})

    def correct(pid: str, label: int) -> None:
        asyncio.run(audit.log_feedback(pid, label, f"intent_{label}"))

    correct("changed", 3)
    correct("changed", 41)
    correct("withdrawn", 41)
    correct("withdrawn", 11)
    correct("once", 3)
    stats = asyncio.run(audit.get_feedback_stats())
    assert stats["total_corrections"] == 2
    assert {row["label"]: row["count"] for row in stats["top_corrected_classes"]} == {41: 1, 3: 1}
    correct("withdrawn", 5)  # corrected again after all
    assert asyncio.run(audit.get_feedback_stats())["total_corrections"] == 3
    audit._engine.dispose()


def test_the_models_own_intent_is_never_a_correction(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.settings, "postgres_host", "")
    monkeypatch.setattr(audit, "_sqlite_path", lambda: tmp_path / "audit.db")
    monkeypatch.setattr(audit, "_engine", None)
    audit.log_prediction("where is my card", {"prediction_id": "confirmed", "label": 11})
    for _ in range(2):  # a retry sends it again, and the count must not flip
        asyncio.run(audit.log_feedback("confirmed", 11, "card_arrival"))
        assert asyncio.run(audit.get_feedback_stats()) == {"total_corrections": 0, "top_corrected_classes": []}
    audit._engine.dispose()
