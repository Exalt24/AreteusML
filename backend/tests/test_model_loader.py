"""An empty or half written model folder is the same as no model."""

import pytest

from backend.app.core import model_loader


@pytest.mark.parametrize("made", [[], ["production"], ["production", "onnx/int8"]])
def test_folders_without_a_model_are_no_model(tmp_path, monkeypatch, made):
    for name in made:
        (tmp_path / name).mkdir(parents=True)
    monkeypatch.setattr(model_loader, "_model_instance", None)
    monkeypatch.setattr(model_loader, "_find_project_root", lambda: tmp_path)
    monkeypatch.setattr(model_loader.settings, "model_path", "production")
    monkeypatch.setattr(model_loader.settings, "onnx_model_path", "onnx/int8")

    with pytest.raises(FileNotFoundError):
        model_loader.get_model()


def test_a_pytorch_model_alone_is_not_served_without_pytorch(tmp_path, monkeypatch):
    (tmp_path / "production").mkdir()
    (tmp_path / "production" / "config.json").write_text("{}")
    monkeypatch.setattr(model_loader, "_model_instance", None)
    monkeypatch.setattr(model_loader, "_find_project_root", lambda: tmp_path)
    monkeypatch.setattr(model_loader.settings, "model_path", "production")
    monkeypatch.setattr(model_loader.settings, "onnx_model_path", "onnx/int8")
    monkeypatch.setattr(model_loader, "find_spec", lambda name: None)

    with pytest.raises(FileNotFoundError):
        model_loader.get_model()
