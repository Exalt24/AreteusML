"""The helper scripts do what they say."""

import socket
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from ml.training.train_fewshot import label_ids
from scripts import run_all
from scripts.clean import clean
from scripts.generate_drift_report import build_report


def listening(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def wait_for(port: int, state: bool) -> bool:
    for _ in range(200):
        if listening(port) is state:
            return True
        time.sleep(0.1)
    return False


def test_stop_ends_what_a_service_started(tmp_path, monkeypatch):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    server = f"import socket,time; s=socket.create_server(('127.0.0.1', {port})); time.sleep(120)"
    parent = f"import subprocess,sys; subprocess.run([sys.executable, '-c', {server!r}])"
    monkeypatch.setattr(run_all, "PID_FILE", tmp_path / "pids")
    proc = subprocess.Popen([sys.executable, "-c", parent], start_new_session=sys.platform != "win32")  # noqa: S603
    try:
        assert wait_for(port, True)
        (tmp_path / "pids").write_text(f"x={proc.pid}@{run_all.started_at(proc.pid)}", encoding="utf-8")

        run_all.stop_from_pid_file()

        assert wait_for(port, False)
    finally:
        proc.kill()
        proc.wait()


def test_stop_leaves_a_stranger_that_reused_the_number(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "PID_FILE", tmp_path / "pids")
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (tmp_path / "pids").write_text(f"x={stranger.pid}@an-earlier-process", encoding="utf-8")

        run_all.stop_from_pid_file()

        time.sleep(0.5)
        assert stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait()


def test_a_service_log_keeps_what_was_printed_before_it_was_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "LOG_DIR", tmp_path)
    talk = "import time; print('served one request'); time.sleep(60)"
    monkeypatch.setitem(run_all.SERVICES, "x", {"cmd": [sys.executable, "-c", talk], "label": "x", "url": ""})
    proc = run_all.start_service("x")
    try:
        for _ in range(100):
            if "served one request" in (tmp_path / "x.log").read_text(encoding="utf-8"):
                break
            time.sleep(0.1)
        assert "served one request" in (tmp_path / "x.log").read_text(encoding="utf-8")
    finally:
        proc.kill()
        proc.wait()


def test_intents_that_stop_coming_count_as_drift():
    rng = np.random.default_rng(1)
    confidence = rng.uniform(0.8, 1.0, 2000)
    every = pd.DataFrame({"predicted_label": rng.integers(0, 10, 2000), "confidence": confidence})
    # Half the intents vanish while the average id stays about the same.
    some = pd.DataFrame({"predicted_label": rng.choice([0, 2, 4, 5, 7, 9], 2000), "confidence": confidence})

    result = build_report(every, some).as_dict()["metrics"]
    columns = next(m["result"]["drift_by_columns"] for m in result if "drift_by_columns" in m["result"])

    assert columns["predicted_label"]["drift_detected"]
    assert not columns["confidence"]["drift_detected"]


def test_few_shot_answers_are_turned_back_into_ids():
    assert list(label_ids(np.array(["b", "a"]), ["a", "b"])) == [1, 0]


def test_clean_removes_caches_and_keeps_the_virtual_environment(tmp_path):
    for folder in ("pkg/__pycache__", ".venv/lib/__pycache__", "htmlcov"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / ".coverage").write_text("x", encoding="utf-8")

    clean(tmp_path)

    assert not (tmp_path / "pkg/__pycache__").exists()
    assert not (tmp_path / "htmlcov").exists() and not (tmp_path / ".coverage").exists()
    assert (tmp_path / ".venv/lib/__pycache__").exists()


def test_the_launcher_ends_when_another_terminal_stops_it(tmp_path, monkeypatch, capsys):
    pids = tmp_path / "pids"
    pids.write_text("x=1", encoding="utf-8")
    monkeypatch.setattr(run_all, "PID_FILE", pids)
    monkeypatch.setattr(run_all, "written", "x=1")
    monkeypatch.setitem(run_all.SERVICES, "x", {"cmd": [], "label": "Thing", "url": ""})
    gone = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    gone.wait()
    monkeypatch.setattr(run_all, "processes", {"x": gone})
    rounds = []

    def stop_after_three(_seconds):
        rounds.append(1)
        if len(rounds) == 3:
            pids.unlink()

    monkeypatch.setattr(run_all.time, "sleep", stop_after_three)

    run_all.watch()

    out = capsys.readouterr().out
    assert out.count("exited with code 3") == 1 and "Stopped from another terminal" in out


def test_the_launcher_leaves_the_pid_file_of_a_later_run(tmp_path, monkeypatch, capsys):
    pids = tmp_path / "pids"
    pids.write_text("x=2", encoding="utf-8")  # a new run wrote this after ours was stopped
    monkeypatch.setattr(run_all, "PID_FILE", pids)
    monkeypatch.setattr(run_all, "written", "x=1")
    monkeypatch.setattr(run_all, "processes", {})
    monkeypatch.setattr(run_all, "shutting_down", False)

    run_all.watch(pause=0)
    run_all.stop_all()

    assert "Stopped from another terminal" in capsys.readouterr().out
    assert pids.read_text(encoding="utf-8") == "x=2"
