"""Launch all AreteusML services in a single terminal.

Usage:
    python scripts/run_all.py              # API + Streamlit + Dagster + MLflow
    python scripts/run_all.py --no-dagster # Skip Dagster
    python scripts/run_all.py --no-mlflow  # Skip MLflow UI
    python scripts/run_all.py stop         # Stop all services from a previous run

Press Ctrl+C to stop all services.
"""

import argparse
import contextlib
import ctypes
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from ctypes import wintypes
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PID_FILE = PROJECT_ROOT / ".run_all.pid"
LOG_DIR = PROJECT_ROOT / "logs"

SERVICES = {
    "api": {
        "cmd": [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--port", "8000", "--host", "127.0.0.1"],
        "url": "http://localhost:8000/health",
        "label": "FastAPI",
        "port": 8000,
    },
    "streamlit": {
        "cmd": [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "dashboard/app.py",
            "--server.port",
            "8501",
            "--server.headless",
            "true",
        ],
        "url": "http://localhost:8501",
        "label": "Streamlit Dashboard",
        "port": 8501,
    },
    "dagster": {
        "cmd": [sys.executable, "-m", "dagster", "dev", "-m", "ml.pipelines.definitions", "-p", "3000"],
        "url": "http://localhost:3000",
        "label": "Dagster",
        "port": 3000,
    },
    "mlflow": {
        "cmd": [
            sys.executable,
            "-m",
            "mlflow",
            "ui",
            "--port",
            "5000",
            "--backend-store-uri",
            "sqlite:///mlflow.db",
        ],
        "url": "http://localhost:5000",
        "label": "MLflow UI",
        "port": 5000,
    },
}

processes: dict[str, subprocess.Popen] = {}
shutting_down = False


def start_service(name: str) -> subprocess.Popen:
    svc = SERVICES[name]
    print(f"  Starting {svc['label']} -> {svc['url']}")
    LOG_DIR.mkdir(exist_ok=True)
    with (LOG_DIR / f"{name}.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            svc["cmd"],
            cwd=str(PROJECT_ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},  # or the last lines are lost when it is stopped
            start_new_session=sys.platform != "win32",
        )
    return proc


written = ""  # what this run put in the PID file


def stop_all():
    global shutting_down
    if shutting_down:
        return
    shutting_down = True

    print("\nShutting down all services...")
    for name, proc in processes.items():
        label = SERVICES[name]["label"]
        if proc.poll() is None:
            with contextlib.suppress(OSError, ProcessLookupError):  # it can end between the check and the kill
                kill_tree(proc.pid)
            try:
                proc.wait(timeout=5)
                print(f"  {label} stopped")
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                print(f"  {label} killed")
        else:
            print(f"  {label} already exited")

    if owns_pid_file():  # a later run's file is left for it
        PID_FILE.unlink()
    print("All services stopped.")


def owns_pid_file() -> bool:
    """True while the PID file still holds what this run wrote."""
    return bool(written) and PID_FILE.exists() and PID_FILE.read_text(encoding="utf-8") == written


def kill_tree(pid: int) -> None:
    """End a service and what it started: Dagster and MLflow serve from child processes."""
    if sys.platform == "win32":
        try:
            done = subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, timeout=30)
        except subprocess.TimeoutExpired as exc:
            raise OSError(f"taskkill did not finish for {pid}") from exc
        if done.returncode != 0:
            raise ProcessLookupError(f"No process {pid}")
    else:
        os.killpg(pid, signal.SIGTERM)  # each service is started as the leader of its own group


def started_at(pid: int) -> str:
    """When a process began, or "" if there is none. Process numbers are reused; this is not."""
    if sys.platform != "win32":
        shown = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=30)
        return shown.stdout.strip()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)  # query limited information
    if not handle:
        return ""
    times = [wintypes.FILETIME() for _ in range(4)]
    try:
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return ""
    finally:
        kernel.CloseHandle(handle)
    return f"{times[0].dwHighDateTime}.{times[0].dwLowDateTime}"


def stop_from_pid_file():
    """Stop services started by a previous run using the PID file."""
    if not PID_FILE.exists():
        print("No running services found (no .run_all.pid file).")
        return

    pids = PID_FILE.read_text(encoding="utf-8").strip().splitlines()
    PID_FILE.unlink()  # first, so the run that wrote it does not report its services as crashing
    print(f"Stopping {len(pids)} processes from previous run...")

    for line in pids:
        name, rest = line.split("=", 1)
        pid_str, _, began = rest.partition("@")
        pid = int(pid_str)
        label = SERVICES.get(name, {}).get("label", name)
        if not began or started_at(pid) != began:
            print(f"  {label} (PID {pid}) already gone")
            continue
        try:
            kill_tree(pid)
            print(f"  {label} (PID {pid}) terminated")
        except (OSError, ProcessLookupError):
            print(f"  {label} (PID {pid}) already gone")

    print("Done.")


def watch(pause: float = 5.0) -> None:
    """Name each service that exits, once, until Ctrl+C or a `stop` from another terminal."""
    reported = set()
    while not shutting_down:
        time.sleep(pause)
        if not owns_pid_file():  # `stop` removed it, and a new run may have written its own
            print("Stopped from another terminal.")
            return
        for name, proc in list(processes.items()):
            if name not in reported and proc.poll() is not None:
                reported.add(name)
                # Not restarted here: a service that cannot start would loop
                print(f"WARNING: {SERVICES[name]['label']} exited with code {proc.returncode}")


def save_pid_file():
    lines = [f"{name}={proc.pid}@{started_at(proc.pid)}" for name, proc in processes.items()]
    global written
    written = "\n".join(lines)
    PID_FILE.write_text(written, encoding="utf-8")


def check_health(name: str) -> bool:
    url = SERVICES[name]["url"].replace("localhost", "127.0.0.1")  # `localhost` tries IPv6 first
    try:
        urllib.request.urlopen(url, timeout=2)  # noqa: S310
        return True
    except (urllib.error.URLError, OSError):
        return False


def check_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def handle_signal(*_):
    stop_all()
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description="Launch all AreteusML services")
    parser.add_argument(
        "command",
        nargs="?",
        default="start",
        choices=["start", "stop"],
        help="'start' (default) or 'stop' to kill a previous run",
    )
    parser.add_argument("--no-dagster", action="store_true", help="Skip Dagster")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow UI")
    args = parser.parse_args()

    if args.command == "stop":
        stop_from_pid_file()
        return

    enabled = ["api", "streamlit"]
    if not args.no_dagster:
        enabled.append("dagster")
    if not args.no_mlflow:
        enabled.append("mlflow")

    # Check for port conflicts before starting
    blocked = []
    for name in enabled:
        port = SERVICES[name]["port"]
        if not check_port_free(port):
            blocked.append((name, port))
    if blocked:
        print("ERROR: Ports already in use:")
        for name, port in blocked:
            print(f"  :{port} ({SERVICES[name]['label']})")
        if PID_FILE.exists():
            print("\nTry: python scripts/run_all.py stop")
        else:
            print("\nFind and kill the processes using those ports.")
        sys.exit(1)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    print("AreteusML - Starting services...\n")

    for name in enabled:
        processes[name] = start_service(name)

    save_pid_file()

    # Wait for services to come up
    print("\nWaiting for services to be ready...")
    deadline = time.time() + 30
    while time.time() < deadline and not all(check_health(n) for n in enabled):
        time.sleep(0.5)

    all_ready = True
    for name in enabled:
        proc = processes[name]
        if proc.poll() is not None:
            print(f"  {SERVICES[name]['label']}: FAILED (exit code {proc.returncode})")
            all_ready = False
            continue
        healthy = check_health(name)
        status = "READY" if healthy else "starting..."
        print(f"  {SERVICES[name]['label']}: {status} -> {SERVICES[name]['url']}")

    if not all_ready:
        print(f"\nSome services failed. Their output is in {LOG_DIR}. Press Ctrl+C to stop.")
    else:
        print("\nAll services running. Press Ctrl+C to stop.\n")

    try:
        watch()
    except KeyboardInterrupt:
        stop_all()


if __name__ == "__main__":
    main()
