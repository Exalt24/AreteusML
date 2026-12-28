"""Score a merged model on the Banking77 test split with vLLM's offline engine, on one GPU or split across several with tensor parallelism.

The model's own generation config is ignored (`generation_config="vllm"`), so no repetition penalty is applied, matching the `--generation-config vllm` rows in docs/llm/more-runs.md.

    python -m llm.eval_vllm --model out/merged --tensor-parallel 2 --out docs/llm/results-multigpu-tp2.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    from sklearn.metrics import f1_score
    from vllm import LLM, SamplingParams

    from llm.data import messages, splits
    from ml.training.labels import LABEL_NAMES

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tensor-parallel", type=int, default=1)
    a = ap.parse_args()

    _, _, test_df = splits()
    texts, gold = list(test_df["text"]), [int(y) for y in test_df["label"]]
    llm = LLM(
        model=a.model,
        dtype="half",
        tensor_parallel_size=a.tensor_parallel,
        max_model_len=2048,
        gpu_memory_utilization=0.8,
        generation_config="vllm",
    )
    params = SamplingParams(temperature=0, max_tokens=24)
    chats = [messages(t) for t in texts]
    llm.chat(chats[:64], params)  # warm-up, not timed
    t0 = time.perf_counter()
    outs = llm.chat(chats, params)
    wall = time.perf_counter() - t0

    index = {n: i for i, n in enumerate(LABEL_NAMES)}
    pred = [index.get(o.outputs[0].text.strip(), -1) for o in outs]
    res = {
        "tensor_parallel": a.tensor_parallel,
        "rows": len(gold),
        "accuracy": round(sum(p == g for p, g in zip(pred, gold, strict=True)) / len(gold), 4),
        "f1_macro": round(
            float(f1_score(gold, pred, labels=list(range(len(LABEL_NAMES))), average="macro", zero_division=0)), 4
        ),
        "not_an_intent": sum(p == -1 for p in pred),
        "seconds": round(wall, 2),
        "requests_per_second": round(len(gold) / wall, 1),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
