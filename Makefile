.PHONY: install dev lint test train train-notebook serve demo clean docker-up docker-down

install:
	uv sync

dev:
	uv sync --extra dev

lint:
	uv run --extra dev ruff check .
	uv run --extra dev ruff format --check .

format:
	uv run --extra dev ruff check --fix .
	uv run --extra dev ruff format .

test:
	uv run --extra dev pytest -v --tb=short

test-cov:
	uv run --extra dev pytest -v --cov=backend --cov=ml --cov-report=html --tb=short

train-baseline:
	uv run python -m ml.training.train_baseline

train:
	uv run python -m ml.training.train

# the one file Kaggle version of the training run, on a local GPU; writes out/notebook/
train-notebook:
	uv run python notebooks/kaggle_train.py

mlops-run:
	uv run --extra tf python -m ml.mlops.run --out docs/mlops/results.json

train-fewshot:
	uv run python -m ml.training.train_fewshot

export-onnx:
	uv run python -m ml.training.export_onnx

serve:
	uv run uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

demo:
	uv run streamlit run dashboard/app.py

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	uv run python scripts/clean.py
