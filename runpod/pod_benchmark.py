"""Times the ModernBERT classifier on the GPU it runs on.

It runs in three places with no change: on a RunPod pod (run_gpu_inference.py
ships this file there and reads /out/result.json back over the pod's HTTP
proxy), inside the container built from runpod/Dockerfile, and directly on a
local GPU (run_gpu_inference.py --local). BENCH_OUT sets the output folder
(default /out) and BENCH_REPO the repo folder (default /workspace/AreteusML);
if that folder already holds the repo it is used as is, otherwise the repo is
cloned there. The label list, the test-split URL and the 64 token limit come
from the repo itself (ml/training/labels.py, ml/data/load_data.py,
ml/training/train.py).

The trained weights are DVC-tracked and not in the repo, so the classifier
head here is freshly initialised on top of answerdotai/ModernBERT-base. The
timings are valid for the architecture; the predictions are not meaningful and
no accuracy is reported.
"""

import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback

OUT = os.environ.get("BENCH_OUT", "/out")
REPO_DIR = os.environ.get("BENCH_REPO", "/workspace/AreteusML")
MODEL_NAME = "answerdotai/ModernBERT-base"  # same as ml/training/train.py
MAX_LENGTH = 64  # same as ml/training/train.py
SINGLE_REQUESTS = 200
WARMUP = 20
BATCH_SIZES = (1, 8, 32, 128)
BATCHES_PER_SIZE = 30


def status(phase: str, **extra) -> None:
    with open(os.path.join(OUT, "status.json"), "w") as fh:
        json.dump({"phase": phase, "t": time.time(), **extra}, fh)


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[idx]


def summarize(ms: list[float]) -> dict:
    return {
        "n": len(ms),
        "p50_ms": round(pct(ms, 0.50), 2),
        "p95_ms": round(pct(ms, 0.95), 2),
        "mean_ms": round(statistics.fmean(ms), 2),
    }


def main() -> None:
    if not os.path.isdir(os.path.join(REPO_DIR, "ml")):
        status("cloning repo")
        with open(os.path.join(OUT, "clone.log"), "w") as clone_log:
            subprocess.run(  # noqa: S603
                ["git", "clone", "--depth", "1", "https://github.com/Exalt24/AreteusML", REPO_DIR],  # noqa: S607
                stdout=clone_log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    sys.path.insert(0, REPO_DIR)

    status("importing")
    import pandas as pd
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from ml.data.load_data import TEST_URL
    from ml.training.labels import LABEL_NAMES

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this machine")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)

    status("loading queries")
    queries = pd.read_parquet(TEST_URL)["text"].tolist()

    status("loading model")
    id2label = dict(enumerate(LABEL_NAMES))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABEL_NAMES), id2label=id2label, label2id={v: k for k, v in id2label.items()}
    )
    model.to(device).eval()

    def encode(texts: list[str]) -> dict:
        enc = tokenizer(texts, return_tensors="pt", truncation=True, max_length=MAX_LENGTH, padding=True)
        return {k: v.to(device) for k, v in enc.items()}

    def predict(texts: list[str]) -> None:
        # Same steps as the PyTorch path in backend/app/services/inference.py,
        # with the tensors on the GPU: tokenize, forward pass, softmax, argmax.
        with torch.no_grad():
            logits = model(**encode(texts)).logits
            probs = torch.softmax(logits.float(), dim=-1)
            probs.argmax(dim=-1).cpu()  # copy back so the timer includes the sync

    result: dict = {
        "gpu_name": props.name,
        "gpu_memory_gb": round(props.total_memory / 1024**3, 1),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "model": MODEL_NAME,
        "weights": "base model with a freshly initialised 77-class head (trained weights are not in the repo)",
        "max_length": MAX_LENGTH,
        "query_source": "Banking77 test split, " + str(len(queries)) + " queries",
    }

    status("single request latency")
    for q in queries[:WARMUP]:
        predict([q])
    singles = []
    for q in queries[WARMUP : WARMUP + SINGLE_REQUESTS]:
        start = time.perf_counter()
        predict([q])
        singles.append((time.perf_counter() - start) * 1000)
    result["single_request_fp32"] = summarize(singles)

    for dtype_name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        model.to(dtype)
        rows = []
        for bs in BATCH_SIZES:
            status(f"batch {bs} {dtype_name}")
            for i in range(3):
                predict(queries[i * bs : (i + 1) * bs])
            times = []
            for i in range(BATCHES_PER_SIZE):
                lo = (i * bs) % (len(queries) - bs)
                start = time.perf_counter()
                predict(queries[lo : lo + bs])
                times.append((time.perf_counter() - start) * 1000)
            row = summarize(times)
            row["batch_size"] = bs
            row["queries_per_sec"] = round(bs / (statistics.fmean(times) / 1000), 1)
            rows.append(row)
        result[f"batches_{dtype_name}"] = rows

    result["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2)
    with open(os.path.join(OUT, "result.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    status("done")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    try:
        main()
    except Exception:
        with open(os.path.join(OUT, "error.txt"), "w") as fh:
            fh.write(traceback.format_exc())
        status("error")
        raise
