"""Delete caches and coverage files, on Windows as well as Linux and macOS."""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHES = ("__pycache__", ".pytest_cache", "htmlcov")


def clean(root: Path = ROOT) -> None:
    for name in CACHES:
        for folder in list(root.rglob(name)):
            if ".venv" not in folder.parts:
                shutil.rmtree(folder, ignore_errors=True)
    for name in (".coverage", "coverage.xml"):
        (root / name).unlink(missing_ok=True)


if __name__ == "__main__":
    clean()
