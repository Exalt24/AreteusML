"""What the API does with input it cannot trust, and with a model file that is damaged or replaced."""

import threading
import zipfile
from unittest.mock import AsyncMock, patch

import pytest

from backend.app.core import model_loader
from backend.app.core.config import Settings, settings
from backend.app.middleware.rate_limit import limiter
from scripts.download_model import unpack


@pytest.fixture(autouse=True)
def _fresh_limits():
    limiter.reset()


def test_capitals_get_their_own_cache_entry_and_a_new_model_does_not_reuse_old_answers():
    from backend.app.api.routes import predict

    with patch.object(model_loader, "get_model", return_value={"version": "model-a"}):
        lower = predict._cache_key("i want to top up by card")
        upper = predict._cache_key("I WANT TO TOP UP BY CARD")
        padded = predict._cache_key("  i want to top up by card ")
    with patch.object(model_loader, "get_model", return_value={"version": "model-b"}):
        newer = predict._cache_key("i want to top up by card")

    assert lower != upper
    assert lower == padded
    assert lower != newer


def test_admin_is_off_until_a_password_is_set(test_client, monkeypatch):
    monkeypatch.setattr(settings, "admin_password", "")
    reply = test_client.post("/admin/token", json={"username": "admin", "password": "change-me-in-production"})

    assert reply.status_code == 503
    assert "ADMIN_PASSWORD" in reply.json()["detail"]


def test_password_guessing_is_slowed_down(test_client, monkeypatch):
    monkeypatch.setattr(settings, "admin_password", "right")
    codes = [
        test_client.post("/admin/token", json={"username": "admin", "password": f"wrong{i}"}).status_code
        for i in range(8)
    ]

    assert codes[:5] == [401] * 5
    assert set(codes[5:]) == {429}


def test_the_signing_key_is_not_one_that_can_be_read_in_the_source(monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)

    first, second = Settings(_env_file=None).secret_key, Settings(_env_file=None).secret_key

    assert first != second
    assert len(first) >= 32


@pytest.mark.parametrize("limit", [-1, 0, 100000])
def test_the_audit_log_cannot_be_asked_for_everything(test_client, auth_headers, limit):
    assert test_client.get(f"/admin/audit?limit={limit}", headers=auth_headers).status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {"prediction_id": "x" * 65, "correct_label": 1},
        {"prediction_id": "abc", "correct_label": 999},
        {"prediction_id": "abc", "correct_label": 1, "comment": "c" * 1001},
    ],
)
def test_oversized_or_unknown_corrections_are_refused(test_client, body):
    assert test_client.post("/feedback", json=body).status_code == 422


def test_the_saved_name_follows_the_number(test_client):
    with patch("backend.app.api.routes.feedback.log_feedback", new_callable=AsyncMock, return_value="1") as saved:
        reply = test_client.post(
            "/feedback",
            json={"prediction_id": "abc", "correct_label": 11, "correct_label_name": "something_else"},
        )

    assert reply.status_code == 200
    assert saved.call_args.kwargs["correct_label_name"] == "card_arrival"


def test_half_an_emoji_does_not_break_the_message():
    from backend.app.api.routes.predict import PredictBatchRequest, PredictRequest

    assert PredictRequest(text="a \ud800 b").text == "a ? b"
    assert PredictBatchRequest(texts=["\udc00"]).texts == ["?"]


@pytest.mark.parametrize(
    "path,body",
    [
        ("/predict", b'{"text": 5, "x": "\\ud800"}'),
        ("/admin/token", b'{"username": "\\ud800", "password": "\\ud800"}'),
        ("/feedback", b'{"prediction_id": "a\\ud800", "correct_label": 999}'),
    ],
)
def test_a_refused_request_with_half_an_emoji_is_not_a_crash(test_client, path, body):
    reply = test_client.post(path, content=body, headers={"Content-Type": "application/json"})

    assert reply.status_code < 500 or reply.status_code == 503


def test_each_route_is_counted_under_its_whole_path(test_client):
    test_client.get("/model/info")
    test_client.post("/feedback", json={"prediction_id": "abc", "correct_label": 999})
    metrics = test_client.get("/metrics").text

    assert 'endpoint="/model/info"' in metrics
    assert 'endpoint="/feedback"' in metrics
    assert 'endpoint=""' not in metrics


def test_made_up_addresses_share_one_metric_label(test_client):
    for i in range(3):
        test_client.get(f"/nothing-here-{i}")
    metrics = test_client.get("/metrics").text

    assert "nothing-here" not in metrics
    assert 'endpoint="other"' in metrics


@pytest.mark.asyncio
async def test_the_model_runs_off_the_event_loop(monkeypatch):
    from backend.app.services import inference

    ran_on = []
    monkeypatch.setattr(inference, "get_model", lambda: {})
    monkeypatch.setattr(inference, "_classify", lambda model, text: ran_on.append(threading.get_ident()))

    await inference.predict_single("one")
    await inference.predict_batch(["two"])

    assert len(ran_on) == 2
    assert threading.get_ident() not in ran_on


def test_a_damaged_model_file_reads_as_no_model(tmp_path, monkeypatch):
    folder = tmp_path / "onnx" / "int8"
    folder.mkdir(parents=True)
    (folder / "model.onnx").write_bytes(b"half a model")
    monkeypatch.setattr(model_loader, "_model_instance", None)
    monkeypatch.setattr(model_loader, "_find_project_root", lambda: tmp_path)
    monkeypatch.setattr(model_loader.settings, "model_path", "production")
    monkeypatch.setattr(model_loader.settings, "onnx_model_path", "onnx/int8")
    monkeypatch.setattr(model_loader.AutoTokenizer, "from_pretrained", lambda path: object())

    with pytest.raises(OSError, match="could not be loaded"):
        model_loader.get_model()


def test_unpacking_that_stops_leaves_no_model_behind(tmp_path, monkeypatch):
    archive = tmp_path / "model.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("model.onnx", "model")
        z.writestr("tokenizer.json", "{}")
    target = tmp_path / "int8"

    def stop(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr("scripts.download_model.os.replace", stop)
    with pytest.raises(KeyboardInterrupt):
        unpack(archive, target)
    assert not (target / "model.onnx").exists()

    monkeypatch.undo()
    unpack(archive, target)
    assert sorted(p.name for p in target.iterdir()) == ["model.onnx", "tokenizer.json"]
