# Gap round 18 (2026-12-28)

Three fresh reviewers: first-time use, keyboard and phone, failures and abuse.

| Finding | Harm | Fix |
|---|---|---|
| The RunPod benchmark failed on import | A pod was paid for and gave no result | `pandera` is in both install lines |
| On Linux, Docker could create `ml/models` as root | The suggested model download then failed | The download says which `chown` to run |
| The dashboard called the API by the name `localhost` | Each call on Windows waited about two seconds for IPv6 | It uses 127.0.0.1, as does the Redis default |
| A crashing request was not counted | The error rate read zero while requests failed | The middleware counts it as a 500 |
| A damaged tokenizer file gave "Internal Server Error" | Nothing said to fetch the model again | It answers 503, the same as a missing model |
| A locked database stalled the whole API | Health checks waited for one correction | The database runs off the event loop |
| The drift table was cut off on a phone | Which column drifted could not be seen | The table scrolls sideways |

Checked in a browser at 390 px: after Predict the answer is on screen and focused, a CSV download keeps its `ticket` column against the right rows, and the drift verdicts can be scrolled to. The install line was run in a clean environment.

Tests: `backend/tests/test_failures.py`, `dashboard/tests/test_dashboard.py`.
