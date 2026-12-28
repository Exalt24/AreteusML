# Dashboard review, round 8 (2026-12-28)

Three fresh reviewers after the round 7 fix. All three found gaps, several of them in the API the dashboard calls. Each is fixed; the keyboard fixes were checked in a browser with a keyboard, a mouse and touch.

| Found by | Gap | Fix |
|----------|-----|-----|
| Keyboard | The closed menu could still be reached with Tab and read by a screen reader | It is hidden while closed |
| Keyboard | On a narrow screen the first arrow press closed the menu, so a page two steps away was hard to reach | A keyboard pick leaves the menu open until focus leaves it |
| First use, failures | Under Docker Compose a correction showed as saved and was lost: the app user could not write its data folder and the error was swallowed | The folder belongs to the app user and is a volume, and a failed save or count is an error |
| First use | With no Redis running, every cache call waited 4 seconds, so a batch of 15 or more timed out | Short timeouts, and the cache is left alone for a minute after a failure |
| Failures | The attention pictures command always crashed: the default attention code returns no weights | The model is loaded with eager attention |
| Failures | The commands on an empty page failed on a fresh checkout because the data step was missing | Each block runs the whole chain, data first |
| Follow-up check | The accuracy chart's empty state named a script that never writes that file | It names the notebook that does |
| Follow-up check | Postgres was never used: the database library looked for a driver that is not installed | The address names the installed driver |
