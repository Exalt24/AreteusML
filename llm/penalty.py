"""Every Transformers row of the tables, scored with the model's own repetition penalty (1.1) and with it off.

Both numbers come from the same in-process scorer (`score_direct`), so each pair differs only in the penalty. Adapters that
are not on disk are trained first with the same commands the first runs used.

    python -m llm.penalty            # needs the GPU and the training image; run `llm.gap run` first for the students
    python -m llm.penalty report
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

BIG = "Qwen/Qwen2.5-1.5B-Instruct"
SMALL = "Qwen/Qwen2.5-0.5B-Instruct"
WORK = Path("out/penalty")
GAP = Path("out/gap")
OUT = Path("docs/llm/results-penalty-full.json")
PENALTIES = {"with": None, "without": 1.0}
PREFS_BASE = "docs/llm/preferences-base-model-errors.jsonl"
PREFS_TUNED = "docs/llm/preferences-tuned-model-errors.jsonl"
TUNED = WORK / "tuned"
MERGED = WORK / "merged"


def dpo(base: str, prefs: str, out: Path, *extra: str) -> list[str]:
    return ["llm.train_dpo", "--base", base, "--prefs", prefs, "--out", str(out), *extra]


# (name, what the row is, base model, adapter folder or None)
ROWS = [
    ("base", "1.5B, no training", BIG, None),
    ("tuned", "1.5B, QLoRA", BIG, TUNED),
    ("dpo-plain", "1.5B base, plain DPO", BIG, WORK / "dpo-plain"),
    ("dpo-plain-skip-end", "1.5B base, plain DPO with the end token left out", BIG, WORK / "dpo-plain-skip-end"),
    ("dpo-term", "1.5B base, DPO plus the likelihood term", BIG, WORK / "dpo-term"),
    ("dpo-control", "1.5B base, right answers only", BIG, WORK / "dpo-control"),
    ("dpo-tuned", "1.5B tuned, DPO plus the term", str(MERGED), WORK / "dpo-tuned"),
    ("small", "0.5B, no training", SMALL, None),
    ("synth-all", "0.5B, every synthetic row", SMALL, GAP / "synth-all"),
    ("real-1000", "0.5B, 1,000 real rows", SMALL, GAP / "real-1000"),
    ("synth-1000", "0.5B, 1,000 synthetic rows", SMALL, GAP / "synth-1000"),
    ("synth-plus-real", "0.5B, synthetic plus 2 real per intent", SMALL, GAP / "synth-plus-real"),
    ("filtered", "0.5B, filtered synthetic rows", SMALL, GAP / "filtered"),
    ("filtered-plus-real", "0.5B, filtered plus 2 real per intent", SMALL, GAP / "filtered-plus-real"),
    ("real-few", "0.5B, 2 real rows per intent only", SMALL, GAP / "real-few"),
    ("seeded-1000", "0.5B, 1,000 rows written from examples", SMALL, GAP / "seeded-1000"),
    ("seeded-all", "0.5B, every row written from examples", SMALL, GAP / "seeded-all"),
]

TRAIN = {
    "tuned": [
        # the published run's settings: without --limit this trains on every row, which is a different model
        ["llm.train_qlora", "--out", str(TUNED), "--limit", "1000", "--bs", "4", "--accum", "2"],
        ["llm.merge", "--base", BIG, "--adapter", str(TUNED), "--out", str(MERGED)],
    ],
    "dpo-plain": [dpo(BIG, PREFS_BASE, WORK / "dpo-plain", "--sft-alpha", "0")],
    "dpo-plain-skip-end": [dpo(BIG, PREFS_BASE, WORK / "dpo-plain-skip-end", "--sft-alpha", "0", "--skip-end-token")],
    "dpo-term": [dpo(BIG, PREFS_BASE, WORK / "dpo-term")],
    "dpo-control": [dpo(BIG, PREFS_BASE, WORK / "dpo-control", "--no-dpo")],
    "dpo-tuned": [dpo(str(MERGED), PREFS_TUNED, WORK / "dpo-tuned")],
}


def module(args: list[str]) -> None:
    subprocess.run([sys.executable, "-m", *args], check=True)  # noqa: S603 - this interpreter and our own arguments


def saved() -> dict:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}


def run() -> None:
    for name, what, base, adapter in ROWS:
        if name in TRAIN and not (adapter / "adapter_config.json").exists():
            for step in TRAIN[name]:
                print(f"=== {name}: {step[0]}", flush=True)
                module(step)
        for side, penalty in PENALTIES.items():
            done = saved()
            if side in done.get(name, {}):
                continue
            out = WORK / f"score-{name}-{side}.json"
            args = ["llm.score_direct", "--base", base, "--name", f"{name}-{side}", "--out", str(out)]
            args += ["--adapter", str(adapter)] if adapter else []
            args += ["--repetition-penalty", str(penalty)] if penalty is not None else []
            print(f"=== {name}: score {side} the penalty", flush=True)
            module(args)
            res = json.loads(out.read_text(encoding="utf-8"))
            done.setdefault(name, {"what": what})[side] = {
                k: res[k] for k in ("accuracy", "f1_macro", "not_an_intent_name")
            }
            OUT.write_text(json.dumps(done, indent=1), encoding="utf-8")


def report() -> str:
    lines = [
        "| Model | With the penalty | Without | Invalid answers, with and without |",
        "|-------|------------------|---------|-----------------------------------|",
    ]
    for res in saved().values():
        if "with" in res and "without" in res:
            a, b = res["with"], res["without"]
            lines.append(
                f"| {res['what']} | {a['accuracy']:.1%} | {b['accuracy']:.1%} | {a['not_an_intent_name']} and {b['not_an_intent_name']} |"
            )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="run", choices=["run", "report"])
    if ap.parse_args().step == "run":
        run()
    else:
        print(report())


if __name__ == "__main__":
    main()
