# Which layers stay in full precision (2026-12-28)

Every variant was scored on the validation split (`ml/data/processed/val.parquet`, 1,501 messages),
so the test set played no part in the choice. Full precision scores 92.0% there.

`uv run python scripts/int8_layer_sweep.py` runs the variants again and writes `results/int8_layer_sweep.json`.
The released row is the size of the current file; the other sizes are from the first run, a few MB higher than the
script prints now that the exporter's stack traces are dropped.

| Variant | Validation accuracy | Size |
|---|---|---|
| Default dynamic INT8 | 82.3% | |
| Per channel | 83.7% | |
| MatMul only | 83.3% | |
| MatMul only, per channel | 83.2% | |
| UInt8, per channel | 82.9% | |
| Embeddings only | 91.7% | 463 MB |
| MatMul weights only | 83.7% | 146 MB |
| 8-bit weights (76 ms a message) | 91.6% | 151 MB |
| **The 22 layers that close each feed forward block kept in full precision (released)** | **91.5%** | **199 MB** |
| The 44 layers that open each block kept in full precision | 83.8% | 368 MB |
