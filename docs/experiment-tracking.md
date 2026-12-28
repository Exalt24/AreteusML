# Experiment tracking, model registry and a Keras baseline

`python -m ml.mlops.run` trains three TF-IDF candidates on the saved split, logs each to MLflow (params, metrics, a stamp, the model), registers each as a model version in a local SQLite store, and gives the `champion` alias only to a version that passes a gate. Code: [`ml/mlops/`](../ml/mlops/) and [`ml/training/train_keras_baseline.py`](../ml/training/train_keras_baseline.py).

**The gate** ([`registry.py`](../ml/mlops/registry.py)): with no champion, a candidate must clear a floor on validation macro F1 (0.50). After that it must beat the champion's validation macro F1 by more than 0.005, scored on the same validation rows, or the comparison is refused. Test metrics are logged and never used by the gate. Each decision is written to the version and the run as `gate.*` tags.

**The stamp** ([`stamp.py`](../ml/mlops/stamp.py)): each run records a SHA-256 of the train, validation and test rows (row order ignored), a SHA-256 of the config, row counts and the git commit, as params and tags.

**The Keras baseline**: a `TextVectorization` layer in TF-IDF mode (10,000 uni and bigram features), a 256 unit dense layer, dropout and a 77 way softmax, with early stopping on validation loss. It takes raw strings. TensorFlow is an optional extra (`uv sync --extra tf`, `tensorflow-cpu`).

Measured on 2026-12-28, CPU only, on the repo's split (8,502 training, 1,501 validation and the 3,080 official test messages; seed 42), one run of `python -m ml.mlops.run` ([`docs/mlops/results-2026-12-28.json`](mlops/results-2026-12-28.json)):

| Model | Registry version | Val F1 macro | Test accuracy | Test F1 macro | Train time | Gate |
|-------|------------------|--------------|---------------|---------------|------------|------|
| TF-IDF + LogReg | v1 | 0.8426 | 86.56% | 0.8657 | 1.5 s | promoted (first, over the floor) |
| TF-IDF + LinearSVM | v2 | 0.8702 | 88.96% | 0.8896 | 0.4 s | promoted (0.8702 vs 0.8426) |
| Keras TF-IDF + Dense | v3 | 0.8715 | 88.28% | 0.8834 | 8.1 s | refused (0.8715 vs 0.8702, inside the margin) |

The Keras model scored a little higher than the linear SVM on validation, by less than the margin, so the gate kept v2 as champion. On the test file the SVM is ahead by 0.7 of a point. ModernBERT is not in this table: the run compares the lightweight candidates. A second run gave identical metrics and stamps.

```bash
uv sync --extra dev --extra tf
uv run python -m ml.data.load_data
uv run python -m ml.mlops.run --out docs/mlops/results.json
uv run mlflow ui --backend-store-uri sqlite:///mlops_store/mlflow.db
uv run pytest ml/tests/test_mlops_stamp.py ml/tests/test_mlops_registry.py ml/tests/test_keras_baseline.py
```

The 26 new tests run offline on small synthetic data and pass in 82 seconds on CPU: promote a better model, refuse a worse one, a gain under the margin and a better score on a different validation split, store the hashes, repeat a run exactly, and train Keras to at least 0.90 accuracy on a synthetic set (it reached 1.00). One `slow` test needs the downloaded split and trains Keras on 10 rows per class (54.5% test accuracy against a 45% floor). A gate that always passes turned two tests red.

Limits: the registry is a local SQLite file, with no serving or rollout; promotion only moves an alias. The candidates are small TF-IDF models, so the table says nothing about a larger network. The 0.005 margin is a rule I picked on one validation split and one seed, not a significance test. The figures are from one run on one machine, and the MLflow store is not committed, so the JSON run ids point at a store you rebuild by running the command.
