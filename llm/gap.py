"""Closing the gap between a student trained on synthetic rows and one trained on real rows.

The runs are fixed here before any of them is scored, so no recipe is picked by looking at the test rows. All train the same
0.5B student the same way and are scored on the same test rows. The two `seeded` runs were added after the first seven had
been scored, as the step they pointed to; their rows come from `llm.synth --examples out/gap/real-few.jsonl`.

    python -m llm.gap filter                 # ask the teacher to label every synthetic row again, keep the ones it agrees with
    python -m llm.gap build                  # write one training file per run to out/gap/
    python -m llm.gap run                    # train, serve and score each file (needs the GPU and the training image)
    python -m llm.gap report                 # one table from the result files
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

from llm.data import messages, splits
from llm.synth import chat
from ml.training.labels import LABEL_NAMES

STUDENT = "Qwen/Qwen2.5-0.5B-Instruct"
TEACHER = "qwen3:14b"
SYNTH = Path("docs/llm/synthetic-banking77.jsonl")
FILTERED = Path("docs/llm/synthetic-banking77-teacher-agrees.jsonl")
SEEDED = Path("docs/llm/synthetic-banking77-seeded.jsonl")
WORK = Path("out/gap")
RESULTS = Path("docs/llm")
BATCH, ACCUM = 4, 2
CONTROL_ROWS = 1000  # what the real-rows control trained on
REAL_PER_INTENT = 2

RUNS = {
    "synth-all": "every synthetic row (the earlier run, repeated here)",
    "real-1000": "1,000 real rows (the earlier control, repeated here)",
    "synth-1000": "1,000 synthetic rows, as many as the control",
    "synth-plus-real": "every synthetic row plus 2 real rows for each intent",
    "filtered": "synthetic rows the teacher labels the same way a second time",
    "filtered-plus-real": "the filtered rows plus 2 real rows for each intent",
    "real-few": "only those 2 real rows for each intent, for as many steps as the control",
    "seeded-1000": "1,000 synthetic rows written from 2 real examples per intent",
    "seeded-all": "every synthetic row written from 2 real examples per intent",
}


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def frame_rows(frame: pd.DataFrame) -> list[dict]:
    """A Banking77 frame (label as a number) as the rows `train_qlora --data` reads (label as the intent name)."""
    return [{"text": t, "label": LABEL_NAMES[int(y)]} for t, y in zip(frame["text"], frame["label"], strict=True)]


def stratified(rows: list[dict], n: int, seed: int = 42) -> list[dict]:
    """`n` rows with every label as close to its share of `rows` as whole rows allow."""
    frame = pd.DataFrame(rows).sample(frac=1.0, random_state=seed)
    frame["rank"] = frame.groupby("label").cumcount()
    frame["share"] = (frame["rank"] + 0.5) / frame.groupby("label")["label"].transform("size")
    return frame.sort_values(["share", "label"], kind="stable").head(n)[["text", "label"]].to_dict("records")


def real_few(train_df: pd.DataFrame, per_intent: int, seed: int = 42) -> list[dict]:
    """`per_intent` real rows for each label, taken from the training split only."""
    shuffled = train_df.sample(frac=1.0, random_state=seed)
    return frame_rows(shuffled.groupby("label", sort=True).head(per_intent))


def agreeing(rows: list[dict], answers: list[str]) -> list[dict]:
    """The rows whose second label from the teacher matches the intent it was asked to write about."""
    return [r for r, a in zip(rows, answers, strict=True) if a.strip() == r["label"]]


def epochs_for(rows: int, steps: int) -> float:
    """The epochs that give `rows` rows exactly `steps` optimizer steps in `train_qlora`."""
    return steps * BATCH * ACCUM / rows * (1 - 1e-9)


def teacher_filter() -> None:
    rows = read_rows(SYNTH)
    answers, t0 = [], time.time()
    for i, row in enumerate(rows):
        answers.append(chat(TEACHER, messages(row["text"]), temperature=0.0, num_predict=24))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(rows)} labelled, {round(time.time() - t0)} s", flush=True)
    kept = agreeing(rows, answers)
    write_rows(FILTERED, kept)
    print(f"kept {len(kept)} of {len(rows)} rows, {len({r['label'] for r in kept})} of {len(LABEL_NAMES)} intents")


def build() -> None:
    train_df, _, _ = splits()
    synth, filtered = read_rows(SYNTH), read_rows(FILTERED)
    seeded = read_rows(SEEDED)
    few = real_few(train_df, REAL_PER_INTENT)
    control = frame_rows(train_df.sample(CONTROL_ROWS, random_state=42))  # the rows `--limit 1000` trains on
    files = {
        "synth-all": synth,
        "real-1000": control,
        "synth-1000": stratified(synth, CONTROL_ROWS),
        "synth-plus-real": synth + few,
        "filtered": filtered,
        "filtered-plus-real": filtered + few,
        "real-few": few,
        "seeded-1000": stratified(seeded, CONTROL_ROWS),
        "seeded-all": seeded,
    }
    assert list(files) == list(RUNS)
    for name, rows in files.items():
        write_rows(WORK / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)} rows")


def result_path(name: str) -> Path:
    return RESULTS / f"results-gap-{name}.json"


def wait_for(url: str, server: subprocess.Popen, seconds: int = 600) -> None:
    end = time.time() + seconds
    while time.time() < end:
        if server.poll() is not None:
            raise RuntimeError(f"the server stopped with code {server.returncode}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=5):
                return
        except OSError:
            time.sleep(2)
    raise RuntimeError("the server did not answer in time")


def run(names: list[str]) -> None:
    py, url = sys.executable, "http://127.0.0.1:8000"
    for name in names:
        data, adapter = WORK / f"{name}.jsonl", WORK / name
        if result_path(name).exists():
            continue  # scored already, so a run that stopped part way carries on
        train = [py, "-m", "llm.train_qlora", "--base", STUDENT, "--data", str(data), "--out", str(adapter)]
        train += ["--bs", str(BATCH), "--accum", str(ACCUM)]
        if name == "real-few":
            steps = math.ceil(CONTROL_ROWS / (BATCH * ACCUM))
            train += ["--epochs", repr(epochs_for(len(read_rows(data)), steps))]
        print(f"=== {name}: train", flush=True)
        subprocess.run(train, check=True)  # noqa: S603 - this interpreter and our own arguments
        (RESULTS / f"train_log_gap_{name}.json").write_text(
            (adapter / "train_log.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        print(f"=== {name}: serve and score", flush=True)
        serve = [py, "-m", "llm.serve", "--base", STUDENT, "--adapter", str(adapter), "--port", "8000"]
        server = subprocess.Popen(serve)  # noqa: S603
        try:
            wait_for(url, server)
            score = [py, "-m", "llm.evaluate", "--url", url, "--model", f"gap-{name}"]
            subprocess.run([*score, "--out", str(result_path(name)), "--workers", "16"], check=True)  # noqa: S603
        finally:
            server.terminate()
            server.wait(timeout=60)


def report() -> str:
    lines = [
        "| Run | Training rows | Accuracy | F1 macro | Not an intent name |",
        "|-----|---------------|----------|----------|--------------------|",
    ]
    for name, what in RUNS.items():
        if not result_path(name).exists():
            continue
        res = json.loads(result_path(name).read_text(encoding="utf-8"))
        rows = json.loads((RESULTS / f"train_log_gap_{name}.json").read_text(encoding="utf-8"))["rows"]
        lines.append(
            f"| {what} | {rows:,} | {res['accuracy']:.1%} | {res['f1_macro']:.1%} | {res['not_an_intent_name']} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["filter", "build", "run", "report"])
    ap.add_argument("--only", nargs="*", choices=list(RUNS), help="run just these")
    a = ap.parse_args()
    if a.step == "filter":
        teacher_filter()
    elif a.step == "build":
        build()
    elif a.step == "run":
        run(a.only or list(RUNS))
    else:
        print(report())


if __name__ == "__main__":
    main()
