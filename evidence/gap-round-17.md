# Gap round 17 (2026-12-28)

Three fresh reviewers: first-time use, keyboard and phone, failures and abuse.

| Finding | Harm | Fix |
|---|---|---|
| The dashboard listened on every network interface | Anyone on the same Wi-Fi could save corrections | It listens on this machine only; the container still passes its own address |
| A refused run drew its warning below the screen | Pressing Predict looked like it did nothing | The reason is also shown as a toast |
| The error rate panel counted health checks and scrapes as successes | An outage read as a small error rate, and no errors read as no data | Background requests are left out and no errors reads zero |
| The simulated drift caption vanished once a local report existed | Altered data read as drift in real traffic | The caption shows for both reports |
| Service logs lost normal output when a service was stopped | The request lines were missing from the log | Services run unbuffered |
| `stop` could kill a program that had reused a process number | Unrelated work ended | The PID file records when each process began |
| The Dagster steps failed on a fresh clone | `FileNotFoundError` on the first command | The two steps before them are listed |
| Six LLM tests were skipped everywhere | The green badge did not cover what the doc listed | `peft` is in the `dev` extra |
| Two decision records claimed things the code does not do | A reader would find them false | The claims match the code |

Checked live: MLflow and Dagster ports close after `stop` and after Ctrl+C's path, the error panel reads 0.5 on a temporary Prometheus with half the requests refused, the dashboard binds 127.0.0.1, and the toast was read on a 390 px screen.

Tests: `ml/tests/test_scripts.py`, `dashboard/tests/test_dashboard.py`.
