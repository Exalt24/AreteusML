# Gap round 19 (2026-12-28)

Three fresh reviewers: first-time use (nothing new), keyboard and phone, failures and abuse.

| Finding | Harm | Fix |
|---|---|---|
| The table's own CSV button dropped an uploaded file's columns | Results could not be matched back to customers | The table shows the file's columns, so both buttons export them |
| Negative amounts and `+` phone numbers came back with a leading quote | Amounts stopped adding up and lookups failed | A signed number is left as it is, a formula is still quoted |
| `make serve`, the README command and three model server commands listened on every network interface | Anyone on the same network could call them | They listen on 127.0.0.1 |
| The Linux permission message fixed one of three folders Docker can create as root | Later training and explainability runs failed | It runs `chown` on `ml` and `artifacts` |
| Seven settings in the example config were read by nothing | Changing them did nothing | Removed |

Checked in a browser: both download buttons on a file with a negative amount, a phone number and a formula.

Tests: `dashboard/tests/test_dashboard.py`.
