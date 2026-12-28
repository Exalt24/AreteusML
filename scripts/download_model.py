"""Fetch the published INT8 model so the API can answer without training anything.

Run with:
    uv run python scripts/download_model.py
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/Exalt24/AreteusML/releases/download/model-v1/areteusml-int8.zip"
SHA256 = "a004fe75f3a4caf173d32c6380945a4b80c474fa8585bcb39ad71ae32613cc31"
TARGET = Path(__file__).resolve().parents[1] / "ml" / "models" / "onnx" / "int8"


def download(url: str = URL, sha256: str = SHA256, target: Path = TARGET) -> Path:
    """Download the zip, check it is the published file, and unpack it into the folder the API reads."""
    if (target / "model.onnx").exists():
        print(f"A model is already in {target}; delete it first to download again.")
        return target
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "model.zip"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, archive)  # noqa: S310 - the address is this repo's release
        found = hashlib.sha256(archive.read_bytes()).hexdigest()
        if found != sha256:
            raise ValueError(f"The download does not match the published file (sha256 {found}).")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if Path(member).name != member:
                    raise ValueError(f"Unexpected path in the archive: {member}")
            z.extractall(target)
    print(f"Model ready in {target}")
    return target


if __name__ == "__main__":
    try:
        download()
    except (OSError, ValueError) as error:
        sys.exit(f"Could not fetch the model: {error}")
