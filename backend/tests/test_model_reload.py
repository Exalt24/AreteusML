import pytest

from backend.app.api.routes import predict
from backend.app.core import model_loader
from backend.app.services.inference import PredictionResult


def test_a_failed_reload_keeps_the_model_that_was_serving(monkeypatch, tmp_path):
    serving = {"model_path": "the model in use", "backend": "onnx"}
    monkeypatch.setattr(model_loader, "_model_instance", serving)
    monkeypatch.setattr(model_loader.settings, "onnx_model_path", str(tmp_path))
    monkeypatch.setattr(model_loader.settings, "model_path", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        model_loader.reload_model()
    assert model_loader.get_model() is serving


def test_a_batch_is_cached_under_the_model_that_answered_it(test_client, monkeypatch):
    # The client fixture already stands in for get_model. Patching it again here would be undone after the
    # fixture, which leaves that stand-in in place for every later test.
    serving = model_loader.get_model()
    serving["version"] = "old"
    key_of_the_old_model = predict._cache_key("where is my card")
    filed = []

    async def answer_while_a_reload_lands(texts):
        serving["version"] = "new"
        return [PredictionResult(label=11, confidence=0.9, label_name="card_arrival", latency_ms=1.0)]

    async def file_it(key, data):
        filed.append(key)

    monkeypatch.setattr(predict, "predict_batch", answer_while_a_reload_lands)
    monkeypatch.setattr(predict, "cache_prediction", file_it)
    monkeypatch.setattr(predict, "log_prediction", lambda *args: None)
    reply = test_client.post("/predict/batch", json={"texts": ["where is my card"]})
    assert reply.status_code == 200, reply.text
    assert filed == [key_of_the_old_model]
