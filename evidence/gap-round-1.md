# Dashboard review, round 1 (2026-12-28)

Three reviewers, each with one angle, read the dashboard code, its tests and screenshots. 34 findings came in; four were the same gap seen from two angles, which leaves 30. All 30 are fixed, covered by `dashboard/tests/test_dashboard.py` where a test can see them and checked in a headless browser at 1280 and 390 px where it cannot.

## First-time use

| Gap | Fix |
|-----|-----|
| The correct intent was pre-filled, so Submit could save a wrong correction | No default; Submit asks for one |
| Intent and comment reset after visiting another page | Both are kept |
| The Feedback page showed only an ID | It shows the message and what the model said |
| The container image lacked the intent names | The Dockerfile copies `ml/training/labels.py` |
| Predict sat below the fold | It sits under the box; the file controls fold away |
| Correcting one row of a batch meant copying an ID | Tick the row, then "Correct this one" |
| The ModernBERT card called the PyTorch accuracy INT8 | Relabelled, with a note on which figure is which |
| Batch results lost their original order | A `row` column |
| A single result did not show its message | It does |
| A pasted list with the line box unticked became one message | A note says so |
| No direct way from a wrong result to fixing it | "Wrong intent? Correct it" |
| Searching "card arrival" found nothing | Spaces match underscores |

## Keyboard and phone

| Gap | Fix |
|-----|-----|
| Focus ring invisible on navigation and checkbox | Ring on the focused label |
| The answer appeared off screen with no announcement | A toast with intent and confidence |
| Metric names and values cut off | They wrap |
| Low contrast text on the confidence bar | Dark backing behind the text |
| The menu stayed open over the page on a phone | It closes on a page change, and the page starts at its top |
| Charts caught finger swipes | Zoom and drag off |
| "needs review" off screen at 390 px | First column |
| Extra Tab stops on every heading | Heading links off |
| Template download between the box and Predict | Moved below |
| Small menu touch targets | 44 px on phones |
| Metric cards outlined on hover as if clickable | Removed |
| One tab title for every page | Named per page |

## Failures and bad input

| Gap | Fix |
|-----|-----|
| Unquoted commas in a CSV cut text and dropped rows | Refused with the way to fix it |
| Semicolon or tab files sent as whole lines | Refused |
| Empty states named a command that does not write those files | They name the Kaggle notebook |
| Any string was accepted as a prediction ID | Must look like one |
| Baseline accuracy stayed at the published figure | Read from the saved report |
| An unexpected API reply gave a traceback or a partial result | One plain sentence, nothing partial |
| Unticking the line box cut a long paste | The paste is never cut |
| Report files of the wrong shape crashed or showed zeros | Named on screen |
| An old result stayed under a refused input | Labelled as the last successful run |
