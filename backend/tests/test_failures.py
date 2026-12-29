"""Crashes are counted, a damaged file is "no model", and the database never runs on the event loop."""

import asyncio
import contextlib
import threading

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from backend.app.core import model_loader
from backend.app.main import app
from backend.app.services import audit


def test_a_crash_is_counted_as_a_500(monkeypatch):
    async def crash():
        raise RuntimeError("boom")

    app.add_api_route("/crash-for-the-test", crash)
    try:
        labels = {"method": "GET", "endpoint": "/crash-for-the-test", "status": "500"}
        before = REGISTRY.get_sample_value("http_requests_total", labels) or 0

        reply = TestClient(app, raise_server_exceptions=False).get("/crash-for-the-test")

        assert reply.status_code == 500
        assert REGISTRY.get_sample_value("http_requests_total", labels) == before + 1
    finally:
        app.router.routes.pop()


def test_a_damaged_tokenizer_is_no_model(tmp_path, monkeypatch):
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "model.onnx").write_bytes(b"x")
    (tmp_path / "onnx" / "tokenizer.json").write_text('{"version": "1.0", "trunc', encoding="utf-8")
    monkeypatch.setattr(model_loader, "_model_instance", None)
    monkeypatch.setattr(model_loader, "_find_project_root", lambda: tmp_path)
    monkeypatch.setattr(model_loader.settings, "model_path", "none")
    monkeypatch.setattr(model_loader.settings, "onnx_model_path", "onnx")

    with pytest.raises(OSError, match="tokenizer"):
        model_loader.get_model()


@pytest.mark.parametrize(
    "call",
    [
        lambda: audit.log_feedback("abc", 11),
        lambda: audit.get_feedback_stats(),
        lambda: audit.get_recent_audit_logs(),
    ],
)
def test_the_database_is_used_off_the_event_loop(monkeypatch, call):
    used_by = []

    def no_database():
        used_by.append(threading.get_ident())
        raise OSError("locked")

    monkeypatch.setattr(audit, "_get_engine", no_database)

    async def run():
        with contextlib.suppress(OSError):
            await call()
        return threading.get_ident()

    loop_thread = asyncio.run(run())

    assert used_by and used_by[0] != loop_thread


def test_an_audit_log_that_cannot_be_read_is_not_an_empty_one(test_client, auth_headers, monkeypatch):
    def no_database():
        raise OSError("locked")

    monkeypatch.setattr(audit, "_get_engine", no_database)
    reply = test_client.get("/admin/audit", headers=auth_headers)
    assert reply.status_code == 503, reply.text
