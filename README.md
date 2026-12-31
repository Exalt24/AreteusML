# AreteusML

![CI](https://github.com/Exalt24/AreteusML/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-200%2B-blue)

Sorts a bank customer's message into one of 77 intents. A fine-tuned ModernBERT scores 93.2% on the official Banking77 test set (five retrainings of the same recipe scored 92.4% to 92.8%), and the served INT8 export scores 92.8% at about 7 ms on a CPU.

The pipeline runs from data validation through class-weighted training on 8,502 messages to ONNX export, a FastAPI service and a Streamlit dashboard.

![The dashboard classifying a typed message: intent, confidence, the next two candidates and the words the answer leaned on](docs/demo.gif)

*A typed message and its answer ([full quality](docs/demo.mp4)).*

**[Try it live](https://areteusml.streamlit.app)** (free host: on the first visit after a quiet spell, press its button and give it a minute to wake up).

**The LLM work is in this repo too:** a QLoRA fine-tune of Qwen2.5 1.5B served with vLLM and Transformers, then DPO, SGLang, TensorRT-LLM, distillation and two-GPU runs. Code: [`llm/`](llm/). Results and logs: [`docs/llm/`](docs/llm/README.md).

## Try it

The trained model is published with the repo: no GPU or training needed. With Docker and Python installed:

```bash
git clone https://github.com/Exalt24/AreteusML
cd AreteusML
python3 scripts/download_model.py   # `python` on Windows. The INT8 model from the model-v2 release, 180 MB
docker compose up --build
```

Then open the dashboard at `http://localhost:8501` and type a message such as "where is my card". The API is at `http://localhost:8000/docs`.

## Key Results

| Model | Accuracy | F1 Macro | Time per message (CPU) |
|-------|----------|----------|------------------------|
| **ModernBERT-base (fine-tuned)** | **93.2%** | **93.2%** | 20.2 ms (PyTorch) |
| ONNX FP32 | 93.2% | 93.2% | 10.8 ms |
| **ONNX INT8 (served)** | **92.8%** | **92.8%** | **6.6 ms** |
| Frozen all-mpnet-base-v2 encoder + linear classifier (INT8) | 93.5% | 93.5% | 2.8 ms |
| Frozen bge-small encoder + linear SVM (INT8) | 93.3% | 93.3% | 1.7 ms |
| Frozen all-MiniLM-L6-v2 encoder + linear classifier (INT8) | 92.9% | 92.9% | 0.9 ms |
| TF-IDF + SVM | 89.0% | 89.0% | 0.2 ms |
| TF-IDF + Logistic Regression | 86.6% | 86.6% | 0.2 ms |
| TF-IDF + Random Forest | 85.3% | 85.3% | 27 ms |

On this task the cheap route is as good as the fine-tuned model: [bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5) left untrained with a linear classifier on top is a 34 MB file, and its 0.5 point lead over the served file is within noise on 3,080 messages (McNemar p = 0.22). The service still serves ModernBERT, since fine-tuning, exporting and quantizing it is what the pipeline here does; for sorting messages that belong to one of the 77 intents, start with the small encoder. Messages about something else are another matter: in a side check the small encoder let clearly more of them through without a review mark than the fine-tuned model. It is one of three encoders tried: all-mpnet-base-v2 did best on validation and test at three times bge-small's size (110 MB), and all-MiniLM-L6-v2 is the smallest (23 MB). The 93.3% is also the best of bge-small's five training splits (mean 93.0%). To reproduce the comparison, run `scripts/download_model.py`, then `python -m ml.data.load_data`, then `scripts/rigor_ablations.py cheap`, then `scripts/rigor_ablations.py summary`.

All scored on the official Banking77 test set (3,080 messages, 40 per intent). Times are means over 100 test messages, one at a time, on a Ryzen 7 9800X3D. The figures come from the files in [`results/`](results/), and the served model is the one in the [model-v2 release](https://github.com/Exalt24/AreteusML/releases/tag/model-v2). The [model card](docs/model-card.md) covers intended use and limits.

The served model finds these intents hardest: `balance_not_updated_after_bank_transfer` (F1 0.72), `topping_up_by_card` (0.77) and `pending_transfer` (0.78).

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
    D --> M[SHAP on the baselines]
    H --> Q["/predict/explain"]
    H --> N[Monitoring<br>SQLite + Alerts]
    H --> R[Prometheus]
    R --> O[Grafana Dashboard]
```

## Project Structure

The folder by folder map is in [docs/project-structure.md](docs/project-structure.md).

## Quick Start

Training and serving from source need Linux or Windows; on a Mac use the Docker steps above.

### Install

```bash
# Requires Python 3.12 and uv
uv sync
```

### Download and Prepare Data

```bash
uv run python -m ml.data.load_data
```

Downloads Banking77 from HuggingFace into `ml/data/processed/`. The official test file stays the test set; validation is 15% of the official train file.

### Train Classical Baselines

```bash
uv run python -m ml.training.train_baseline
```

Trains SVM, Logistic Regression, and Random Forest with TF-IDF features. Results logged to MLflow.

### Fine-tune ModernBERT

```bash
uv run python -m ml.training.train
```

Fine-tunes `answerdotai/ModernBERT-base`. From 12 GB of GPU memory up it uses batches of 16, below that 2 with gradient checkpointing and the Adafactor optimizer to use less memory. The published run took under 6 minutes on an RTX 5070 Ti. Model saved to `ml/models/production/`, metrics to `artifacts/modernbert/`.

`make train-notebook` runs the one-file Kaggle version, [`notebooks/kaggle_train.py`](notebooks/kaggle_train.py), into `out/notebook/`.

### Export to ONNX

```bash
uv run python -m ml.training.export_onnx
```

Exports to ONNX format with INT8 dynamic quantization. Output in `ml/models/onnx/`.

### Serve

```bash
uv run uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

[`docs/dagster.md`](docs/dagster.md) runs these steps as Dagster assets.

## API Usage

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I want to know when my card will arrive"}'
```

The reply has the intent, its confidence and a `prediction_id` for feedback. Batch, model info, health and feedback calls are in [`docs/api.md`](docs/api.md).

[`vbnet/`](vbnet/README.md) is a VB.NET job that reads support messages from SQL Server, calls the batch endpoint and writes each intent back, with xUnit tests.

## Docker Deployment

```bash
python3 scripts/download_model.py   # first, so Docker does not create the model folder as root
docker compose up --build
```

Predictions need a model in `ml/models/`: the published one above, or your own from training. Without one the API starts but answers predictions with 503. Prometheus and Grafana are optional: `--profile monitoring` adds them.

| Service | URL | Description |
|---------|-----|-------------|
| API | http://localhost:8000 | FastAPI prediction service |
| Redis | localhost:6379 | Prediction caching |
| Dashboard | http://localhost:8501 | Streamlit analytics dashboard |
| Prometheus | http://localhost:9090 | Metrics collection (`monitoring` profile) |
| Grafana | http://localhost:3000 | Monitoring dashboards, admin/admin (`monitoring` profile) |

To run the dashboard alone: `uv run streamlit run dashboard/app.py`. It classifies one message, up to 100 lines, or a `.txt` or `.csv` file (with the API running), takes corrections and downloads its tables as CSV. Without your own reports it shows the published ones from `results/`. Tests: `uv run --extra dev pytest dashboard/tests`.

One process with no API, for a free host: `uv run streamlit run hosted/streamlit_app.py`.

## Training Details

ModernBERT-base with class-weighted cross-entropy for the uneven intents and early stopping on validation F1 macro. Hyperparameters are in [`docs/training.md`](docs/training.md).

## ONNX Export and Benchmarks

The trained PyTorch model is exported to ONNX and quantized to INT8 using dynamic quantization via ONNX Runtime.

| Format | Model size | Time per message | Speedup | Test accuracy |
|--------|-----------|------------------|---------|---------------|
| PyTorch FP32 | 571 MB | 20.2 ms | 1.0x | 93.2% |
| ONNX FP32 | 574 MB | 10.8 ms | 1.9x | 93.2% |
| **ONNX INT8** | **199 MB** | **6.6 ms** | **3.1x** | **92.8%** |

`python -m ml.training.export_onnx` re-runs the export, the timing and the test scoring and writes `ml/models/onnx/benchmark_results.json`. It needs the fine-tuned model in `ml/models/production/`, which `python -m ml.training.train` produces. The training outputs are also tracked with DVC, but the DVC remote is a local folder on my own machine, so `dvc pull` only works there; use the release and `results/` instead.

### What broke

- ONNX export of ModernBERT failed through `optimum` (LayerNorm), so the export calls `torch.onnx.export` directly with opset 18. INT8 quantization then failed on the exported graph until I cleared its `value_info` entries, because the stale shape information broke shape inference.
- The first INT8 model scored 83.1% on the test set, about 10 points under full precision. [Trying settings on the validation split](evidence/int8-layer-sweep.md) traced it to the 22 layers that close each feed forward block, whose inputs have large outliers. They now stay in full precision, which costs 55 MB and keeps INT8 within half a point.
- An earlier split pooled the official train and test files before splitting, so its test rows included training-file messages and its score could not be compared with published Banking77 results. The test set is now the official file.

## Limits

- English only, and only the 77 Banking77 intents.
- There is no "none of these" answer. An answer under 80% sure is marked for review: on the test file that marks 8 messages in 100, and the unmarked answers are right 96.5% of the time. Some messages about something else still pass: "what are your opening hours" reads as `card_delivery_estimate` at 87%.
- A message with two requests gets one answer, often a sure one: "I lost my card and I also want to change my PIN" reads as `change_pin` at 100%.
- Training cut messages at 64 tokens and the API reads up to 512. The test file has almost no long messages, and a request buried in a long unrelated story is often answered wrong.
- Typing mistakes cost accuracy: on the test file the served model scores 92.8% as written, 81.8% with one typo in each message and 67.1% with two (`uv run python -m ml.data.load_data`, then `uv run python -m ml.training.robustness`).
- The model tells capitals apart, so the API lowers each line typed mostly in capitals. That takes a test file typed all in capitals from 38.5% to 91.3%.

## Fine-tuning a small LLM with QLoRA, serving it and testing it against its base model

The Banking77 task again, this time with a chat model that must answer with one of the 77 intent names. `llm/train_qlora.py` trains a LoRA adapter on Qwen2.5-1.5B-Instruct loaded in 4-bit NF4 with bitsandbytes in a plain PyTorch loop, `llm/serve.py` serves it behind a batching FastAPI chat endpoint, `llm/train_unsloth.py` repeats the training through Unsloth, and `llm/evaluate.py` scores every model on 1,963 test rows from a stratified 70/15/15 split of all 13,083 messages (not the official test file above). On the local RTX 5070 Ti (2026-12-19), trained on 1,000 of the 9,158 training rows for one epoch in 396 seconds:

| Model and server | Accuracy | F1 macro | Answers that are not an intent name | Requests per second |
|------------------|----------|----------|-------------------------------------|---------------------|
| Qwen2.5-1.5B-Instruct, base, same prompt, Transformers | 42.1% | 41.6% | 226 of 1,963 | 29.8 |
| Same model, QLoRA adapter merged, Transformers | **70.2%** | **71.0%** | 70 of 1,963 | 31.1 |
| Same merged model, vLLM in Docker | 70.0% | 70.9% | 70 of 1,963 | 328.4 |
| Adapter trained with Unsloth, merged, Transformers | 71.7% | 72.2% | 34 of 1,963 | 33.0 |

The vLLM row answers the same test rows about ten times faster than the Transformers server (32 client threads against 16, so a rough ratio). It is not like for like with ModernBERT's figure above, which uses the official test set and trains on 8,502 messages. I ran the 1.5B model only, not a 7B. The run, the repeat commands and the limits are in [`docs/llm/README.md`](docs/llm/README.md).

Later runs, each written up with its commands and limits in [`docs/llm/more-runs.md`](docs/llm/more-runs.md):

- **DPO:** 42.1% to 62.5% on the base model, but a control without the preference loss scored the same, so the gain came from the right answers and not from DPO.
- **Serving:** SGLang and TensorRT-LLM in Docker; SGLang with fp8 weights used 1.76 GB against 3.03 GB for bf16.
- **Distillation:** a 0.5B student trained only on 2,302 synthetic messages reached 52.5%, against 19.3% untrained. At equal rows and steps real messages still won, 58.3% to 45.7%, and adding 2 real ones per intent to the synthetic set lifted it to 56.2%.
- **Two GPUs:** PyTorch DistributedDataParallel cut the same training from 107 to 57 seconds.
- **Also:** a mixture of experts model (OLMoE) and a vision language model reading receipts (Qwen2-VL).

## More runs

- [GPU inference on RunPod](docs/runpod-inference.md)
- [Experiment tracking, model registry and a Keras baseline](docs/experiment-tracking.md)
- [Why these tools](docs/decisions/)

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
| Monitoring | Prometheus, Grafana, SQLite (metrics), threshold alerts written to a file |
| Orchestration | Dagster |
| Dashboard | Streamlit, Plotly |
| Data Versioning | DVC |
| Containerization | Docker, Docker Compose |
| Linting | Ruff |
| Testing | pytest (more than 200; integration tests run when API_URL names a running API) |
| CI | GitHub Actions: ruff, pytest with coverage, pip-audit, a Docker start that classifies a message |

## Credits

The data is [Banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI ([Casanueva et al., 2020](https://arxiv.org/abs/2003.04807)), licensed CC BY 4.0. The base model is [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base), licensed Apache 2.0. The code here is MIT, in [`LICENSE`](LICENSE).
