"""Entry point for a host that runs one process: the dashboard with the model inside it."""

import gc
import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("IN_PROCESS_MODEL", "1")
os.environ.setdefault("ORT_THREADS", "2")  # the host gives two cores at most
ROOT = Path(__file__).resolve().parents[1]


def drop_stale_modules() -> None:
    """Forget this project's imported modules after a source file changes.

    The host pulls new code into a running process and only watches this folder, so without this an old module
    can end up calling a new one.
    """
    folders = ("dashboard/*.py", "backend/**/*.py", "ml/**/*.py", "scripts/*.py")
    sources = [path for folder in folders for path in ROOT.glob(folder)]
    stamp = max(path.stat().st_mtime for path in sources)
    # Kept on sys because this file runs afresh for every visitor, and two can arrive just after a change.
    with sys.__dict__.setdefault("areteus_lock", threading.Lock()):
        if getattr(sys, "areteus_stamp", stamp) != stamp:
            if old := sys.modules.get("local_model"):
                old.model.clear()  # the cache would keep the old model beside the one the new code loads
            ours = {path.resolve() for path in sources}
            for name, module in list(sys.modules.items()):
                file = getattr(module, "__file__", None)
                if file and Path(file).resolve() in ours:
                    sys.modules.pop(name, None)
            gc.collect()
        sys.areteus_stamp = stamp


drop_stale_modules()
sys.path.insert(0, str(ROOT / "dashboard"))

import app  # noqa: E402 - after the old copy is dropped and the folder is on the path

app.setup_logging()
app.main()

# Loaded once the page is up, so the first Predict does not wait for the download and the load
if os.getenv("WARM_MODEL", "1") == "1":
    import local_model

    try:
        local_model.model()
    except (OSError, ValueError) as exc:  # the next Predict tries again and says what went wrong
        app.logger.warning(f"The model was not loaded ahead: {exc}")
