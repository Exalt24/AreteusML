# Dashboard review, round 2 (2026-12-28)

Three fresh reviewers, one angle each, after the round 1 fixes. 22 findings, 19 once the same gap seen from two angles is counted once. All 19 are fixed, covered by `dashboard/tests/test_dashboard.py` or checked in a headless browser at 1280 and 390 px.

| Angle | Gap | Fix |
|-------|-----|-----|
| Failures, first use | A second, shorter batch kept the old tick and crashed or pointed at another message | A new table key per run |
| Failures | Every rerun added another log file handler | The log is set up once per process |
| Failures | Pasting the ID erased an intent already chosen | Cleared only when the ID changes to another one |
| Failures | "Wrong intent?" pressed twice erased the draft | Same rule |
| Failures, first use | Downloaded CSVs garbled accents and currency signs in Excel | Written with a byte order mark |
| Failures | A CSV headed "query" or similar had its heading classified | Common headings are read as headings |
| Failures | An example button replaced typed text | It says to clear the box first |
| Failures | Cells reading None or N/A were dropped | Kept as text |
| First use | Searching an intent with spaces found nothing | Both spellings are in each option |
| First use | No way back after saving, repeats possible | "Back to results", a corrected column, every saved correction remembered |
| First use | The model's own answer could be saved as a correction | Refused with the reason |
| First use | An empty file asked for a message to be typed | It names the file |
| First use, phone | The ticked message was cut off | Message column second, and the text repeated above the button |
| Keyboard | Charts and pictures had no name for a screen reader | Alt text, and the curve numbers as a table |
| Keyboard | No hint how to tick a row from the keyboard | The caption says Shift+Space |
| Keyboard | Tables, toolbar buttons and the main area showed no focus ring | Rings added |
| Keyboard | Input and button edges were nearly invisible | Lighter border |
| Keyboard | A button that changes page left focus nowhere | Focus moves to the page |
| Keyboard, phone | Batch columns hid the message on a phone | Column order |
