# LIFESPAN: permanent
"""Fetch the published INT8 model so the API can answer without training anything.

Run with:
    uv run python scripts/download_model.py
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/Exalt24/AreteusML/releases/download/model-v2/areteusml-int8.zip"
SHA256 = "ea1e5354ddd5a4a2ea95389452365c7aa1261ee3b2c54f548a2c0bf4c3a12a17"
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "ml" / "models" / "onnx" / "int8"
# The dashboard container mounts these. Docker on Linux would create a missing one as root, and training
# could then not write into it.
MOUNTED = (ROOT / "artifacts", ROOT / "ml" / "explainability" / "outputs")


def make_mounted_folders(folders: tuple[Path, ...] = MOUNTED) -> None:
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)


def unpack(archive: Path, target: Path) -> None:
    """Unpack beside the target and move the model in last, so a stopped run never leaves half a model."""
    target.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=target, prefix=".unpack-"))
    try:
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if Path(member).name != member:
                    raise ValueError(f"Unexpected path in the archive: {member}")
            z.extractall(staging)
        for file in sorted(staging.iterdir(), key=lambda f: f.name == "model.onnx"):
            os.replace(file, target / file.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def download(url: str = URL, sha256: str = SHA256, target: Path = TARGET) -> Path:
    """Download the zip, check it is the published file, and unpack it into the folder the API reads."""
    if (target / "model.onnx").exists():
        print(f"A model is already in {target}; delete it first to download again.")
        return target
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "model.zip"
        print(f"Downloading {url}")
        # A timeout, so a stalled connection ends in a plain error and not a wait with no end.
        with urllib.request.urlopen(url, timeout=60) as reply, archive.open("wb") as out:  # noqa: S310
            shutil.copyfileobj(reply, out)
        found = hashlib.sha256(archive.read_bytes()).hexdigest()
        if found != sha256:
            raise ValueError(f"The download does not match the published file (sha256 {found}).")
        unpack(archive, target)
    print(f"Model ready in {target}")
    return target


def main() -> None:
    try:
        make_mounted_folders()
        download()
    except PermissionError as error:
        sys.exit(
            f"Could not write the model: {error}. Docker on Linux creates a missing folder as root; "
            'run `sudo chown -R "$USER" ml artifacts` and try again.'
        )
    except (OSError, ValueError) as error:
        sys.exit(f"Could not fetch the model: {error}")


if __name__ == "__main__":
    main()
