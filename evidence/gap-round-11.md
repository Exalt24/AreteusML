# Dashboard review, round 11 (2026-12-28)

Three fresh reviewers after the round 10 fix. The keyboard and phone review found nothing new. The other two found these.

| Found by | Gap | Fix |
|----------|-----|-----|
| Failures, first use | Under Docker Compose an alert could not be written, so a low confidence prediction logged an error and the alert was lost | Alerts go to `data/alerts.jsonl`, which the API user owns and keeps on a volume |
| First use | `.env.example` pointed the API at the folder above the INT8 model | It names `ml/models/onnx/int8` |
| First use | Training locally left the score cards and curves empty | `train.py` writes `test_metrics.json` and `training_history.csv` |

The same day, a research pass over the whole repository found larger problems than these reviews had: the test set included training rows, the documented training command did not run, and the PyTorch pin had no support for RTX 50 cards. Those fixes are in the same change.
