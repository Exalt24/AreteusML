"""The training image carries the settings a run depends on."""

from __future__ import annotations

from pathlib import Path

DOCKERFILE = Path(__file__).parents[1] / "Dockerfile"


def env_settings() -> dict[str, str]:
    lines = DOCKERFILE.read_text(encoding="utf-8").splitlines()
    return dict(pair.split("=", 1) for line in lines if line.startswith("ENV ") for pair in line.split()[1:])


def test_the_image_lets_card_memory_be_reused():
    assert env_settings()["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
