import pytest

from backend.app.core import model_loader


def test_a_failed_reload_keeps_the_model_that_was_serving(monkeypatch, tmp_path):
    serving = {"model_path": "the model in use", "backend": "onnx"}
    monkeypatch.setattr(model_loader, "_model_instance", serving)
    monkeypatch.setattr(model_loader.settings, "onnx_model_path", str(tmp_path))
    monkeypatch.setattr(model_loader.settings, "model_path", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        model_loader.reload_model()
    assert model_loader.get_model() is serving
