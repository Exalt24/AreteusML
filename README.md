# AreteusML

![CI](https://github.com/Exalt24/AreteusML/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-117%20collected-blue)

ML pipeline for Banking77 intent classification, from data validation through ONNX-optimized serving. Fine-tunes ModernBERT-base on 77 banking intent classes (13,083 samples) with class-weighted loss, exports to ONNX INT8 for about 10 ms per request on CPU (10.11 ms mean over 100 samples; PyTorch 45.66 ms), and serves predictions through a FastAPI REST API.

**The LLM work is in this repo too:** a QLoRA fine-tune of Qwen2.5 1.5B served with vLLM and Transformers, then DPO, SGLang, TensorRT-LLM and distillation runs. Code is in [`llm/`](llm/), results and training logs are in [`docs/llm/`](docs/llm/README.md), and [`docs/llm/more-runs.md`](docs/llm/more-runs.md) covers DPO and distillation.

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

To run the dashboard alone: `uv run streamlit run dashboard/app.py`. It classifies one message, up to 100 lines, or a `.txt` or `.csv` file (with the API running), shows the per-intent scores weakest first, takes corrections, and downloads its tables as CSV. Without the report files each page says which command makes them. Its tests are `uv run pytest dashboard/tests`.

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

Direct preference optimisation (DPO): `llm/prefs.py` turns a model's wrong answers on training rows into preference pairs (chosen is the gold intent name, rejected is the model's own answer) and `llm/train_dpo.py` runs DPO in a plain PyTorch loop, which took the base model from 42.1% to 62.5% on the test rows once a likelihood term on the chosen answer was added, while plain DPO broke it (5.9% accuracy, 1,711 answers that were not an intent name) and on top of the tuned model it scored 67.6%, below the 70.2% it started from. A control with the preference loss switched off (`--no-dpo`, same pairs and steps) scored 62.9% against 61.8% for DPO retrained and scored the same way, so the gain came from the right answers and not from DPO.

Serving: the merged model also ran on SGLang and on the TensorRT-LLM 1.3 container (its PyTorch backend, not a prebuilt engine), both official Docker images on the RTX 5070 Ti, and SGLang with fp8 weights used 1.76 GB against 3.03 GB for bf16 at 0.1 points of accuracy; each throughput is the second of two runs on a warm server, so read the ratios between servers as rough.

Model distillation with synthetic training data: Qwen3 14B wrote 2,302 synthetic customer messages from the intent names alone, and a Qwen2.5-0.5B student trained on those rows only scored 52.5% on the real test rows against 19.3% untrained and 57.9% when trained on 1,000 real rows.

Mixture of experts: OLMoE-1B-7B-Instruct (6.92B parameters in total, 1.28B active at a time) in 4-bit scored 1.6% zero shot because it explains instead of naming an intent, and 42.4% on a 500 row sample with 10 worked examples, at 1.7 to 2.9 requests per second on the Transformers server.

Multimodal document understanding: Qwen2-VL-2B, a vision language model, read 50 receipt photos from the CORD test split and returned valid JSON for 47, with the total exactly right on 39 of the 47 receipts that have one; it is not fine-tuned and tax was the weakest field at 8 of 23.

Not run: multi-GPU inference and distributed training, because this machine has one GPU.

## More runs

- [GPU inference on RunPod](docs/runpod-inference.md)
- [Experiment tracking, model registry and a Keras baseline](docs/experiment-tracking.md)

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
