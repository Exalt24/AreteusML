# Gap round 14

Three reviewers, 4 findings, 4 fixed. The keyboard and phone reviewer found nothing new.

1. The Dagster pipeline did not load: imports moved to the installed Evidently API, the drift share is now the share that drifted, and tests load the definitions and run the monitoring job.
2. MLflow refused the `file:./mlruns` store used by the pipeline and `run_all.py`: both use a local SQLite database, and the trained model is now the one evaluated and registered.
3. The Pandera check drawn in the README never ran: the data step runs it on all three splits.
4. The word weights were wrong for a message with line breaks: a word is now cut out of the original text.

Fixed in the same pass, from a wider read of the repo: alerts are judged on the last five minutes instead of one message, batch messages have the single message limits, a cache hit reports its own time, the dashboard opens on the message box, its image installs the locked versions, a validation workflow that could not work is removed, unused dependencies are gone, and the README credits the dataset.
