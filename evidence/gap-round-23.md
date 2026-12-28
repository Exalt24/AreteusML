# Gap round 23

Three reviewers, each with one angle, ran the live dashboard and API. Fourteen findings, all fixed.

## First use and wishes

1. The README clip still showed the screens from before rounds 21 and 22. Recorded again.
2. A near certain answer read >99.9% in the figure and 100.0% in the bar below it. The bar, its spoken label and
   the many message table no longer say 100.
3. Ctrl+Enter applied the text but did not predict, so the last answer stayed up for new text. It predicts now.
4. "Numbers behind the curves" was the raw training log, mostly empty cells. It is one row an epoch.
5. The intent pickers started on "Refund not showing up" because of its capital letter. They are alphabetical.
6. Tables had code names as headings. They read as words.
7. The loss chart had no x-axis title.

## Failures and abuse

8. In the one process demo, explaining a long message held the model for dozens of runs. It takes turns per run.
9. Past 30 explanations a minute the words section vanished without a word. The result now says why.
10. The one process demo accepted a made up prediction ID. It takes only IDs it gave out on this visit.
11. A stalled model download had no timeout.
12. An uploaded file name with underscores was read as formatting.

## Keyboard and phone

13. Correcting to one intent, then another, then back was refused as already saved. Going back is a change.
14. On a phone, a menu opened by keyboard stayed over the page when focus left it. It closes, however it was opened.

## Checked in a browser

Ctrl+Enter and the confidence text in both modes; the correction path and a made up ID in the one process mode;
chart titles, the history table and the picker order; the menu's position at 390 and 700 wide after opening it by
keyboard and tabbing out, and after picking a page with the mouse.
