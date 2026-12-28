# Gap round 12

Three reviewers, 21 findings, 21 fixed.

## Keyboard and phone
1. Tab after "Back to results" jumped to the top: focus now goes to the Prediction heading (checked in a browser).
2. The word chart and attention pictures had no text: the explainability steps save the words and messages, shown as alt text and captions.
3. Dropdown, checkbox and menu circle edges were about 2:1: now #6E7681 (measured).
4. Comparison tabs did not wrap on a phone: fixed for the current Streamlit markup (screenshot at 390px).
5. The tab focus ring was clipped: drawn inside the tab.

## First-time use
1. `uv sync` fails on a Mac: the README says to use Docker there.
2. `python` is missing on stock macOS and Ubuntu: `python3` in the steps.
3. Docker on Linux created mounted folders as root: the download script makes them first.
4. The Grafana confidence panel was always empty: the API records `prediction_confidence`.
5. Wrong intent numbers in the API examples: corrected, with alternatives in the sample reply.
6. The model card snippet failed with the published model: it says it needs a trained model.
7. The ModernBERT card paired one model's score with another's time: the caption says so.
8. "AlertManager" read as Prometheus Alertmanager: reworded.

## Failures and abuse
1. The cache ignored capitals, so one spelling got the other's answer: the key keeps case and follows the model file.
2. A long batch froze the whole API, health check included (20 s): the model runs off the event loop (2 ms during a 19 s batch).
3. The admin password was public: admin is off until `ADMIN_PASSWORD` is set, the signing key is random, tries are limited, ports bind to 127.0.0.1.
4. A click mid-run could show the last message's words: cleared first.
5. A stopped unzip left a half model: the model is moved in last, and a damaged one answers 503.
6. Every made up address stayed in memory as a metric label: unknown routes share one.
7. Corrections had no size limits: limits added, and the name follows the number.
8. Half an emoji returned a 500: replaced, and error replies no longer echo input.
