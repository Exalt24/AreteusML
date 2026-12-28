# Dashboard review, round 7 (2026-12-28)

Three fresh reviewers after the round 6 fix. The first use review found nothing new. The keyboard and phone review and the failure review found gaps, now fixed. The keyboard fix was checked in a browser at 640 px, and the drift check has a test in `monitoring/tests/test_drift.py`.

| Found by | Gap | Fix |
|----------|-----|-----|
| Keyboard | On a narrow screen, focus stayed on the menu after it closed, so the next Down key changed the page | Focus moves to the page when the menu closes |
| Failures | The drift report that ships with the project is a sample and the page did not say so | A caption says what it compares |
| Failures | The drift scripts could not be imported: old import paths, and pandas 3 which the drift library does not support | New import paths, pandas held below 3, and a test |
| Failures | The Kaggle instruction named two of the four result files | It names all four |
| Failures | The word chart was given a legend with one entry per intent | The legend is removed |
| Follow-up check | A drift result listed no column names even when a column had drifted | The names are read from the per column table |
