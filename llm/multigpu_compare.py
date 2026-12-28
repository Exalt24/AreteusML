"""The same QLoRA training on one GPU and on two, then the merged models served by vLLM on one GPU and split across two.

Needs a Linux machine with two GPUs of the same kind. `runpod/run_multigpu.py` rents one and runs this on it.

    python -m llm.multigpu_compare --out out/multigpu
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], log: list[str], gpus: str) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
    log.append(f"$ CUDA_VISIBLE_DEVICES={gpus} python {' '.join(cmd)}")
    proc = subprocess.Popen(  # noqa: S603
        [sys.executable, *cmd], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    tail: list[str] = []
    for line in proc.stdout or []:
        line = line.rstrip()
        tail.append(line)
        if line.startswith("{") or line.startswith("saved "):
            log.append(line)
            print(line, flush=True)
    if proc.wait() != 0:
        print("\n".join(tail[-60:]), flush=True)
        raise RuntimeError("command failed: " + " ".join(cmd))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--limit", default="1000")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    results: dict = {}

    def phase(name: str) -> None:
        (out / "status.json").write_text(json.dumps({"phase": name}))

    def save() -> None:
        (out / "result.json").write_text(json.dumps({**results, "log": log}, indent=1))

    try:
        smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout.strip()  # noqa: S607
        cards = [re.sub(r"\s*\(UUID:.*\)", "", line) for line in smi.splitlines()]
        if len(cards) < 2:
            raise RuntimeError(f"this comparison needs two GPUs, found {len(cards)}")
        log.extend(cards)
        results["gpus_listed"] = cards
        for n, accum, gpus in ((1, 2, "0"), (2, 1, "0,1")):
            phase(f"train on {n} GPU")
            run(
                [
                    "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}", "-m", "llm.train_ddp",
                    "--base", a.base, "--out", str(out / f"adapter{n}"), "--limit", a.limit, "--bs", "4", "--accum", str(accum),
                ],
                log,
                gpus,
            )  # fmt: skip
            results[f"train_{n}gpu"] = json.loads((out / f"adapter{n}" / "train_log.json").read_text())
            save()
            phase(f"merge the {n} GPU adapter")
            run(
                [
                    "-m",
                    "llm.merge",
                    "--base",
                    a.base,
                    "--adapter",
                    str(out / f"adapter{n}"),
                    "--out",
                    str(out / f"merged{n}"),
                ],
                log,
                "0",
            )
        for name, model_n, tp, gpus in (
            ("adapter1_tp1", 1, 1, "0"),
            ("adapter2_tp1", 2, 1, "0"),
            ("adapter2_tp2", 2, 2, "0,1"),
        ):
            phase(f"evaluate {name}")
            run(
                [
                    "-m",
                    "llm.eval_vllm",
                    "--model",
                    str(out / f"merged{model_n}"),
                    "--tensor-parallel",
                    str(tp),
                    "--out",
                    str(out / f"{name}.json"),
                ],
                log,
                gpus,
            )
            results[f"eval_{name}"] = json.loads((out / f"{name}.json").read_text())
            save()
        phase("done")
    except Exception as err:
        (out / "error.txt").write_text(f"{type(err).__name__}: {err}\n")
        save()
        phase("error")
        raise


if __name__ == "__main__":
    main()
