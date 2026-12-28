# Gap round 15 (2026-12-28)

Three fresh reviewers: first-time use, keyboard and phone, failures and abuse.

| Finding | Harm | Fix |
|---|---|---|
| At phone width the batch table showed neither the message nor the confidence | A visitor could not tell which message each intent belongs to | Intent and message are the first two columns, checked at 390 and 1280 px |
| The README said training used 13,083 samples, which is the whole dataset with the test set | A reader would take the test score as scored on training data | It says 8,502, the training split |
| The MLflow screen read `mlops_store/mlflow.db` while training wrote `mlflow.db` | The runs looked lost | The screen and the pipeline read `mlflow.db` |
| `make test` and `make lint` failed after `make install` | The documented commands did not run | Those targets ask for the dev extra |
| Two diagram boxes shared an id, so `/feedback` disappeared | The front page showed a wrong system | The new box has its own id |

`ml/tests/test_docs.py` holds the last three, and `dashboard/tests/test_dashboard.py` the column order.
