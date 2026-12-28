# Gap round 20 (2026-12-28)

Three fresh reviewers: first-time use (nothing new), keyboard and phone, failures and abuse.

| Finding | Harm | Fix |
|---|---|---|
| A lone carriage return in an uploaded cell split the row in the table's CSV export | The second half could run as a spreadsheet formula | Line breaks are turned into plain newlines |
| A click during the word explanation left the last file's columns in place | A ticket ID could appear beside the wrong message | A run's details are kept before the explanation starts |
| The replies to Submit Feedback sat below a 720 pixel screen | A refused or failed correction looked like nothing happened | Each reply is also a toast |
| Uploaded columns put the Correct button many Tab presses away | A keyboard user walked the whole row | The caption gives the short way: End, Tab, Tab |
| Phone numbers written with spaces came back with a leading quote | Matching them back failed | A spaced signed number is left as it is |

A spreadsheet opens a spaced number such as `+63 917 123 4563` as text and runs nothing, checked with LibreOffice with formula evaluation on.

Tests: `dashboard/tests/test_dashboard.py`.
