"""The API image copies parts of ml/, so a new import there can work everywhere except in the container."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def copied() -> list[str]:
    lines = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8").splitlines()
    return [source for line in lines if line.startswith("COPY ml/") for source in line.split()[1:-1]]


def test_every_ml_module_the_api_imports_is_in_the_image():
    sources = [path for path in (ROOT / "backend").rglob("*.py") if "tests" not in path.parts]
    imported = {
        name
        for path in sources
        for name in re.findall(r"^\s*(?:from|import) (ml(?:\.\w+)+)", path.read_text(encoding="utf-8"), re.M)
    }
    assert "ml.int8" in imported  # the scan finds real imports

    for name in imported:
        file = name.replace(".", "/") + ".py"
        assert any(file == source or (source.endswith("/") and file.startswith(source)) for source in copied()), name


def test_the_file_the_probe_reads_is_in_the_image():
    assert "ml/int8_probe.onnx" in copied()
