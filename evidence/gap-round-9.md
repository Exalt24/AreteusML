# Dashboard review, round 9 (2026-12-28)

Three fresh reviewers after the round 8 fix. Each found gaps, all fixed and covered by tests; the menu width was checked in a browser at 700 px.

| Found by | Gap | Fix |
|----------|-----|-----|
| First use | With no trained model, predictions failed with "try again", which could never work | The API answers 503 and the page says which two commands make a model; the README says so too |
| First use | The README's setup commands ran outside the project environment | They use `uv run` |
| Keyboard | Between 641 and 767 px the menu stayed over the page after a pick | The menu closes below 768 px, where it lies over the page |
| Failures | A correction on a repeated message could not be traced to the message, since the cached answer's new ID was never logged | Cached answers are logged too |
| Failures | Message text in a downloaded CSV could run as a spreadsheet formula | Such cells get a leading quote |
