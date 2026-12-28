"""Entry point for a host that runs one process: the dashboard with the model inside it."""

import os
import sys
from pathlib import Path

os.environ.setdefault("IN_PROCESS_MODEL", "1")
os.environ.setdefault("ORT_THREADS", "2")  # the host gives two cores at most
ROOT = Path(__file__).resolve().parents[1]


def drop_stale_modules() -> None:
    """Forget this project's imported modules after a source file changes.

    The host pulls new code into a running process and only watches this folder, so without this an old module
    can end up calling a new one.
    """
    sources = [*ROOT.glob("dashboard/*.py"), *ROOT.glob("backend/**/*.py"), *ROOT.glob("scripts/*.py")]
    stamp = max(path.stat().st_mtime for path in sources)
    if getattr(sys, "areteus_stamp", stamp) != stamp:
        ours = {path.resolve() for path in sources}
        for name, module in list(sys.modules.items()):
            file = getattr(module, "__file__", None)
            if file and Path(file).resolve() in ours:
                del sys.modules[name]
    sys.areteus_stamp = stamp


drop_stale_modules()
sys.path.insert(0, str(ROOT / "dashboard"))

import app  # noqa: E402 - after the old copy is dropped and the folder is on the path

app.setup_logging()
app.main()
