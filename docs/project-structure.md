# Project structure

```
areteusml/
├── ml/
│   ├── data/            # Data loading, splitting, processed outputs
│   ├── validation/      # Pandera schemas for data validation
│   ├── training/        # train.py, train_baseline.py, evaluate.py, hyperparameter_search.py
│   ├── models/          # Saved models (production/, onnx/)
│   ├── pipelines/       # Dagster pipeline definitions
│   ├── explainability/  # SHAP on the baselines, attention plots
│   ├── notebooks/       # EDA notebook
│   ├── utils/           # Reproducibility, seed management
│   └── tests/           # ML unit tests
├── backend/
│   └── app/
│       ├── api/routes/  # predict, model, admin, feedback endpoints
│       ├── core/        # Model loader, cache, security
│       ├── services/    # Inference, audit logging
│       └── middleware/  # Rate limiting, security headers
├── dashboard/           # Streamlit dashboard: app.py, one page_*.py per page, shared parts beside them
├── monitoring/          # Performance tracking and threshold alerts
├── infrastructure/      # Prometheus, Grafana configs
├── artifacts/           # Your own training reports (not in git)
├── results/             # Reports of the published run, shown by the dashboard
├── notebooks/           # Kaggle training script
├── scripts/             # Model download, drift reports, prediction generation, run_all
├── llm/                 # QLoRA, DPO, distillation and serving runs
├── hosted/              # Entry point for the hosted demo
├── evidence/            # Write-ups behind a README claim
├── runpod/              # GPU benchmarks on rented pods
├── docs/                # API, training and run notes, model card
├── Makefile             # install, dev, lint, test, train, serve, docker targets
├── docker-compose.yml   # Full stack: API, Redis, Dashboard, Prometheus, Grafana
└── pyproject.toml
```
