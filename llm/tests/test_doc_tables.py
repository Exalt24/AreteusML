"""The written tables must say what the result files say."""

import json
from pathlib import Path

from llm import gap

DOCS = Path(__file__).resolve().parents[2] / "docs" / "llm"


def test_every_gap_run_is_in_the_write_up_with_its_own_figures():
    text = (DOCS / "more-runs.md").read_text(encoding="utf-8")
    for name in gap.RUNS:
        res = json.loads((DOCS / f"results-gap-{name}.json").read_text(encoding="utf-8"))
        log = json.loads((DOCS / f"train_log_gap_{name}.json").read_text(encoding="utf-8"))
        row = (
            f"| {log['rows']:,} | {log['steps']} | {res['accuracy']:.1%} | {res['f1_macro']:.1%} "
            f"| {res['not_an_intent_name']} |"
        )
        assert row in text, f"{name}: {row}"
