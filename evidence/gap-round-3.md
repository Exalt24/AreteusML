# Dashboard review, round 3 (2026-12-28)

Three fresh reviewers after the round 2 fixes. The keyboard and phone review found nothing new. The other two found four gaps, and the browser check of those fixes found a fifth. All five are fixed, covered by `dashboard/tests/test_dashboard.py` or checked in a headless browser at 1280 and 390 px.

| Found by | Gap | Fix |
|----------|-----|-----|
| Failures | A second click while a correction was saving stored it twice | Recorded before the spinner closes |
| Failures | The drift report used a component Streamlit has marked for removal | `st.iframe` |
| First use | A ticked row did not say what the model had answered without scrolling sideways | The intent and confidence are shown under the message |
| First use | "Back to results" landed at the top of the page | It lands on the results |
| Browser check | The page arrival script failed from the second page change on, so scrolling to the top and closing the phone menu stopped working | The script keeps its names in its own block |
