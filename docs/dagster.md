# Dagster

```bash
uv run dagster dev -m ml.pipelines.definitions
```

`scripts/run_all.py` starts the same server on port 3000.

## Monitoring

`monitoring_job` compares two prediction files, so write them first:

```bash
uv run python -m ml.data.load_data        # writes the test split
uv run python scripts/download_model.py  # the published INT8 model
uv run python scripts/generate_reference_predictions.py
uv run python scripts/generate_current_predictions.py
```

## Training

Materialising the training assets downloads Banking77, augments the smaller intents and fine-tunes
ModernBERT for 10 epochs on batches of 2 with no early stopping. It needs a GPU and takes longer than
`python -m ml.training.train`, which is the run that produced the published model.
