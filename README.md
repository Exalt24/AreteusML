# AreteusML

![CI](https://github.com/Exalt24/AreteusML/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-117%20collected-blue)

ML pipeline for Banking77 intent classification, from data validation through ONNX-optimized serving. Fine-tunes ModernBERT-base on 77 banking intent classes (13,083 samples) with class-weighted loss, exports to ONNX INT8 for about 10 ms per request on CPU (10.11 ms mean over 100 samples; PyTorch 45.66 ms), and serves predictions through a FastAPI REST API.

![terminal: pytest on a fresh clone, 86 passed and 5 skipped](docs/demo.gif)

*The test suite on a fresh clone: 86 passed, 5 skipped (the five are integration tests that need a running API). The clip replays the output of one real run. Full-quality clip: [`docs/demo.mp4`](docs/demo.mp4).*

## Key Results

| Model | Accuracy | F1 Macro | Inference Latency |
|-------|----------|----------|-------------------|
| **ModernBERT-base (fine-tuned)** | **91.3%** | **91.4%** | 45.66ms (PyTorch) |
| ONNX FP32 | -- | -- | 19.86ms (2.3x faster) |
| **ONNX INT8 (served)** | -- | -- | **10.11ms (4.52x faster)** |
| SVM baseline | 87.9% | -- | -- |
| Logistic Regression baseline | 84.5% | -- | -- |
| Random Forest baseline | 83.9% | -- | -- |

*These are numbers I recorded from my own training and benchmark runs. The trained weights and the benchmark output file are not in the repo (`ml/models/` is gitignored), so a fresh clone does not reproduce them until you run training yourself. See "ONNX Export and Benchmarks" for what is and is not re-runnable.*

## Architecture

```mermaid
graph LR
    A[Banking77 Dataset] --> B[Pandera Validation]
    B --> C[Train/Val/Test Split]
    C --> D[Classical Baselines<br>SVM, LogReg, RF]
    C --> E[ModernBERT Fine-tuning<br>Class-weighted Loss]
    E --> F[MLflow Tracking]
    E --> G[ONNX Export + INT8 Quantization]
    G --> H[FastAPI Serving<br>ONNX Runtime]
    H --> I["/predict"]
    H --> J["/predict/batch"]
    H --> K["/model/info"]
    H --> L["/model/health"]
    H --> P["/feedback"]
    E --> M[SHAP Explainability]
    H --> N[Monitoring<br>SQLite + Alerts]
    N --> O[Grafana Dashboard]
```

## Project Structure

```
areteusml/
├── ml/
│   ├── data/            # Data loading, splitting, processed outputs
│   ├── validation/      # Pandera schemas for data validation
│   ├── training/        # train.py, train_baseline.py, evaluate.py, hyperparameter_search.py
│   ├── models/          # Saved models (production/, onnx/)
│   ├── pipelines/       # Dagster pipeline definitions
│   ├── explainability/  # SHAP analysis
│   ├── utils/           # Reproducibility, seed management
│   └── tests/           # ML unit tests
├── backend/
│   └── app/
│       ├── api/routes/  # predict, model, admin, feedback endpoints
│       ├── core/        # Model loader, cache, security
│       ├── services/    # Inference, audit logging
│       └── middleware/  # Rate limiting, security headers
├── dashboard/           # Streamlit dashboard (5 pages)
├── monitoring/          # Performance tracking, alerts, drift detection
├── infrastructure/      # Prometheus, Grafana configs
├── artifacts/           # Training metrics, plots, confusion matrices
├── notebooks/           # EDA and analysis notebooks
├── scripts/             # Drift reports, prediction generation, run_all
├── docs/                # Project walkthrough and decision records
├── Makefile             # install, dev, lint, test, train, serve, docker targets
├── docker-compose.yml   # Full stack: API, Redis, Dashboard, Prometheus, Grafana
└── pyproject.toml
```

## Quick Start

### Install

```bash
# Requires Python 3.12 and uv
uv sync
```

### Download and Prepare Data

```bash
python -m ml.data.load_data
```

Downloads Banking77 from HuggingFace and creates train/val/test splits in `ml/data/processed/`.

### Train Classical Baselines

```bash
python -m ml.training.train_baseline
```

Trains SVM, Logistic Regression, and Random Forest with TF-IDF features. Results logged to MLflow.

### Fine-tune ModernBERT

```bash
python -m ml.training.train
```

Fine-tunes `answerdotai/ModernBERT-base` with class-weighted cross-entropy loss. Runs on a CUDA GPU with as little as 6GB VRAM thanks to gradient checkpointing, a batch size of 2 with gradient accumulation, and the memory-efficient Adafactor optimizer (trained on the Kaggle T4 free tier); more VRAM just lets you raise the batch size and train faster. Model saved to `ml/models/production/`, metrics to `artifacts/modernbert/`.

### Export to ONNX

```bash
python -m ml.training.export_onnx
```

Exports to ONNX format with INT8 dynamic quantization. Output in `ml/models/onnx/`.

### Serve

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

## API Usage

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I want to know when my card will arrive"}'
```

```json
{
  "label": 7,
  "confidence": 0.94,
  "label_name": "card_arrival",
  "prediction_id": "a1b2c3d4e5f6...",
  "latency_ms": 8.7,
  "low_confidence": false,
  "message": null
}
```

### Batch Prediction

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["How do I top up?", "My transfer failed", "What are the fees?"]}'
```

### Model Info

```bash
curl http://localhost:8000/model/info
```

### Health Check

```bash
curl http://localhost:8000/model/health
```

### Submit Feedback

```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"prediction_id": "abc123", "correct_label": 5, "correct_label_name": "card_arrival"}'
```

## Docker Deployment

```bash
docker compose up --build
```

| Service | URL | Description |
|---------|-----|-------------|
| API | http://localhost:8000 | FastAPI prediction service |
| Redis | localhost:6379 | Prediction caching |
| Dashboard | http://localhost:8501 | Streamlit analytics dashboard |
| Prometheus | http://localhost:9090 | Metrics collection |
| Grafana | http://localhost:3000 | Monitoring dashboards (admin/admin) |

## Training Details

| Hyperparameter | Value |
|----------------|-------|
| Base model | `answerdotai/ModernBERT-base` |
| Max sequence length | 64 tokens |
| Learning rate | 2e-5 |
| Epochs | 10 (with early stopping) |
| Early stopping patience | 3 |
| Optimizer | Adafactor |
| Weight decay | 0.01 |
| Warmup ratio | 0.1 |
| FP16 training | Yes |
| Gradient checkpointing | Yes |
| Seed | 42 |

**Class-weighted cross-entropy:** Computes per-class weights via `sklearn.utils.class_weight.compute_class_weight` to handle imbalance across the 77 intent categories. Weights are passed to `torch.nn.CrossEntropyLoss` through a custom `WeightedTrainer` subclass.

**Early stopping:** Monitors validation F1 macro with patience of 3 epochs. Best checkpoint is restored automatically.

**Gradient checkpointing:** Enabled to reduce VRAM usage, making fine-tuning feasible on 6GB GPUs.

## ONNX Export and Benchmarks

The trained PyTorch model is exported to ONNX and quantized to INT8 using dynamic quantization via ONNX Runtime.

| Format | Model size | Latency (avg, 100 samples) | Speedup |
|--------|-----------|----------------------------|---------|
| PyTorch FP32 | 571 MB | 45.66ms | 1.0x |
| ONNX FP32 | 577 MB | 19.86ms | 2.3x |
| **ONNX INT8** | **146 MB** | **10.11ms** | **4.52x** |

The API serves the INT8 model. The accuracy and F1 above are for the PyTorch model, and the INT8 row reports size and latency.

The latencies are CPU wall-clock means over 100 test-split texts, one request at a time, measured once on one machine. `python -m ml.training.export_onnx` re-runs the export and the benchmark and writes `ml/models/onnx/benchmark_results.json`. It needs the fine-tuned model in `ml/models/production/`, which `python -m ml.training.train` produces. The `artifacts/` and `data/` folders are tracked with DVC, but the DVC remote is a local folder on my own machine, so `dvc pull` only works there. DVC is not a project dependency; run it as a standalone tool with `uvx dvc pull`.

### What broke

ONNX export of ModernBERT failed through `optimum` (LayerNorm), so the export calls `torch.onnx.export` directly with opset 18. INT8 quantization then failed on the exported graph until I cleared its `value_info` entries, because the stale shape information broke shape inference. Details are in `docs/PROJECT_WALKTHROUGH.md`.

## GPU inference on RunPod

A script creates a RunPod GPU pod, runs the inference benchmark on it and always terminates the pod. [`runpod/run_gpu_inference.py`](runpod/run_gpu_inference.py) picks the cheapest listed NVIDIA GPU through the RunPod API, starts a `runpod/pytorch` pod, ships [`runpod/pod_benchmark.py`](runpod/pod_benchmark.py) to it, reads the result back, then terminates the pod in a `finally` block and lists the account's pods to check none are left. The trained weights are not in the repo, so the benchmark loads ModernBERT-base with a fresh 77-class head and times the same tokenize, forward pass and softmax steps as the PyTorch path in the API on 3,080 Banking77 test queries; it measures speed only and reports no accuracy.

On the RunPod run of 2026-12-10 (an RTX 3080 at $0.17 per hour, pod alive for 228 seconds, about one cent) a single request took 10.5 ms at p50 and 13.0 ms at p95 in fp32, and batches of 128 ran at 1,236 queries per second in fp32 and 2,328 in fp16. The full output is in [`runpod/results/2026-12-10-run.txt`](runpod/results/2026-12-10-run.txt). To repeat it, set `RUNPOD_API_KEY` and run `python runpod/run_gpu_inference.py`; the script stops before creating anything if the account balance is under 2 dollars. The numbers come from that one run; two reruns after a later lint cleanup of the script did not get a working GPU, and the script terminated those pods too (see the note at the top of the results file).

The same benchmark also ran on a local RTX 5070 Ti (`python runpod/run_gpu_inference.py --local`, output in [`runpod/results/2026-12-10-local-run.txt`](runpod/results/2026-12-10-local-run.txt)): 12.1 ms at p50 for a single fp32 request, and batches of 128 at 1,483 queries per second in fp32 and 3,444 in fp16. [`runpod/Dockerfile`](runpod/Dockerfile) packages the benchmark as an image that serves its result on port 8000 and can be deployed to a RunPod pod as is; I have not built that image or run it on a pod, only the script path above.

## Fine-tuning a small LLM with QLoRA, serving it and testing it against its base model

The Banking77 task again, this time with a chat model that must answer with one of the 77 intent names. `llm/train_qlora.py` trains a LoRA adapter on Qwen2.5-1.5B-Instruct loaded in 4-bit NF4 with bitsandbytes in a plain PyTorch loop, `llm/serve.py` merges the adapter and serves it with Hugging Face Transformers behind a FastAPI chat endpoint that batches requests, `llm/train_unsloth.py` repeats the training through Unsloth, `llm/merge.py` writes the merged model so vLLM can load it, and `llm/evaluate.py` scores every model on the same 1,963 test rows the ModernBERT run uses. On the local RTX 5070 Ti (2026-12-19), trained on 1,000 of the 9,158 training rows for one epoch in 396 seconds:

| Model and server | Accuracy | F1 macro | Answers that are not an intent name | Requests per second |
|------------------|----------|----------|-------------------------------------|---------------------|
| Qwen2.5-1.5B-Instruct, base, same prompt, Transformers | 42.1% | 41.6% | 226 of 1,963 | 29.8 |
| Same model, QLoRA adapter merged, Transformers | **70.2%** | **71.0%** | 70 of 1,963 | 31.1 |
| Same merged model, vLLM in Docker | 70.0% | 70.9% | 70 of 1,963 | 328.4 |
| Adapter trained with Unsloth, merged, Transformers | 71.7% | 72.2% | 34 of 1,963 | 33.0 |
| Same merged model, vLLM in Docker, rerun in the same session as the next three | 70.2% | 71.1% | 71 of 1,963 | 346.7 |
| Same merged model, SGLang in Docker | 71.1% | 71.0% | 9 of 1,963 | 206.7 |
| Same merged model, SGLang with fp8 weights | 71.0% | 70.9% | 9 of 1,963 | 197.6 |
| Same merged model, TensorRT-LLM in Docker | 70.9% | 70.7% | 8 of 1,963 | 286.8 |
| Base model plus a DPO adapter, Transformers | 62.5% | 60.3% | 27 of 1,963 | 29.4 |
| Tuned model plus a DPO adapter, Transformers | 67.6% | 66.2% | 3 of 1,963 | 28.4 |

The vLLM row is the official `vllm/vllm-openai` image with the merged model mounted, which is how I ran vLLM on this Windows machine; it answers the same test rows about ten times faster than the Transformers server (32 client threads against 16, so a rough ratio), and its accuracy differs by a few rows from the Transformers run. It is not like for like with ModernBERT's 91.3% above, which trained on all the rows. I ran the 1.5B model only, not a 7B. Seventeen tests cover the label mask, the batcher, the endpoint, the preference pairs, the DPO loss, the synthetic data reader and the receipt scorer. The run, the repeat commands and the limits are in [`docs/llm/README.md`](docs/llm/README.md), and the later runs below are in [`docs/llm/more-runs.md`](docs/llm/more-runs.md).

Direct preference optimisation (DPO): `llm/prefs.py` turns a model's wrong answers on training rows into preference pairs (chosen is the gold intent name, rejected is the model's own answer) and `llm/train_dpo.py` runs DPO in a plain PyTorch loop, which took the base model from 42.1% to 62.5% on the test rows once a likelihood term on the chosen answer was added, while plain DPO broke it (5.9% accuracy, 1,711 answers that were not an intent name) and on top of the tuned model it scored 67.6%, below the 70.2% it started from.

Serving: the merged model also ran on SGLang and on the TensorRT-LLM 1.3 container (its PyTorch backend, not a prebuilt engine), both official Docker images on the RTX 5070 Ti, and SGLang with fp8 weights used 1.76 GB against 3.03 GB for bf16 at 0.1 points of accuracy; each throughput is the second of two runs on a warm server, so read the ratios between servers as rough.

Model distillation with synthetic training data: Qwen3 14B wrote 2,302 synthetic customer messages from the intent names alone, and a Qwen2.5-0.5B student trained on those rows only scored 52.5% on the real test rows against 19.3% untrained and 57.9% when trained on 1,000 real rows.

Mixture of experts: OLMoE-1B-7B-Instruct (6.92B parameters in total, 1.28B active at a time) in 4-bit scored 1.6% zero shot because it explains instead of naming an intent, and 42.4% on a 500 row sample with 10 worked examples, at 1.7 to 2.9 requests per second on the Transformers server.

Multimodal document understanding: Qwen2-VL-2B, a vision language model, read 50 receipt photos from the CORD test split and returned valid JSON for 47, with the total exactly right on 39 of the 47 receipts that have one; it is not fine-tuned and tax was the weakest field at 8 of 23.

Not run: multi-GPU inference and distributed training, because this machine has one GPU.

## Experiment tracking, model registry and a Keras baseline

`python -m ml.mlops.run` trains three TF-IDF candidates on the saved split, logs each to MLflow (params, metrics, a stamp, the model), registers each as a model version in a local SQLite store, and gives the `champion` alias only to a version that passes a gate. Code: [`ml/mlops/`](ml/mlops/) and [`ml/training/train_keras_baseline.py`](ml/training/train_keras_baseline.py).

**The gate** ([`registry.py`](ml/mlops/registry.py)): with no champion, a candidate must clear a floor on validation macro F1 (0.50). After that it must beat the champion's validation macro F1 by more than 0.005, scored on the same validation rows, or the comparison is refused. Test metrics are logged and never used by the gate. Each decision is written to the version and the run as `gate.*` tags.

**The stamp** ([`stamp.py`](ml/mlops/stamp.py)): each run records a SHA-256 of the train, validation and test rows (row order ignored), a SHA-256 of the config, row counts and the git commit, as params and tags.

**The Keras baseline**: a `TextVectorization` layer in TF-IDF mode (10,000 uni and bigram features), a 256 unit dense layer, dropout and a 77 way softmax, with early stopping on validation loss. It takes raw strings. TensorFlow is an optional extra (`uv sync --extra tf`, `tensorflow-cpu`).

Measured on 2026-12-15, CPU only, on the existing split (train 9,158, validation 1,962, test 1,963 rows; seed 42), one run of `python -m ml.mlops.run` ([`docs/mlops/results-2026-12-15.json`](docs/mlops/results-2026-12-15.json)):

| Model | Registry version | Val F1 macro | Test accuracy | Test F1 macro | Train time | Gate |
|-------|------------------|--------------|---------------|---------------|------------|------|
| TF-IDF + LogReg | v1 | 0.8604 | 84.56% | 0.8477 | 2.2 s | promoted (first, over the floor) |
| TF-IDF + LinearSVM | v2 | 0.8850 | 87.62% | 0.8774 | 0.5 s | promoted (0.8850 vs 0.8604) |
| Keras TF-IDF + Dense | v3 | 0.8733 | 86.40% | 0.8654 | 8.1 s | refused (0.8733 vs 0.8850) |

The Keras model came out 1.2 points of test accuracy behind the linear SVM, so the gate kept v2 as champion. ModernBERT is not in this table because its weights are not in the repo. A second run gave identical metrics and stamps.

```bash
uv sync --extra dev --extra tf
python -m ml.data.load_data
python -m ml.mlops.run --out docs/mlops/results.json
mlflow ui --backend-store-uri sqlite:///mlops_store/mlflow.db
pytest ml/tests/test_mlops_stamp.py ml/tests/test_mlops_registry.py ml/tests/test_keras_baseline.py
```

The 26 new tests run offline on small synthetic data and pass in 82 seconds on CPU: promote a better model, refuse a worse one, a gain under the margin and a better score on a different validation split, store the hashes, repeat a run exactly, and train Keras to at least 0.90 accuracy on a synthetic set (it reached 1.00). One `slow` test needs the downloaded split and trains Keras on 10 rows per class (54.5% test accuracy against a 45% floor). A gate that always passes turned two tests red.

Limits: the registry is a local SQLite file, with no serving or rollout; promotion only moves an alias. The candidates are small TF-IDF models, so the table says nothing about a larger network. The 0.005 margin is a rule I picked on one validation split and one seed, not a significance test. The figures are from one run on one machine, and the MLflow store is not committed, so the JSON run ids point at a store you rebuild by running the command.

## Tech Stack

| Category | Tools |
|----------|-------|
| ML Framework | PyTorch, HuggingFace Transformers, scikit-learn |
| Model | ModernBERT-base (encoder-only transformer, Dec 2024) |
| Inference | ONNX Runtime, INT8 dynamic quantization |
| API | FastAPI, Pydantic, uvicorn |
| Data Validation | Pandera |
| Experiment Tracking | MLflow (runs, model registry with a promotion gate) |
| Baseline Network | Keras 3 on TensorFlow (CPU, optional extra) |
| Explainability | SHAP |
| Hyperparameter Search | Optuna |
| Package Management | uv |
| Monitoring | Prometheus, Grafana, SQLite (metrics), AlertManager |
| Orchestration | Dagster |
| Dashboard | Streamlit, Plotly |
| Data Versioning | DVC |
| Containerization | Docker, Docker Compose |
| Linting | Ruff |
| Testing | pytest (117 collected: 91 earlier, 86 passing and 5 skipped, plus 26 new) |
| CI | GitHub Actions: ruff, pytest with coverage, pip-audit (no deploy workflow) |
