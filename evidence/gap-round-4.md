# Dashboard review, round 4 (2026-12-28)

Three fresh reviewers after the round 3 fixes. The failure review and the keyboard and phone review found nothing new. The first use review found one gap, now fixed and covered by `dashboard/tests/test_dashboard.py`.

| Found by | Gap | Fix |
|----------|-----|-----|
| First use | The CSV template had no byte order mark, so a copy filled in with Excel could be saved in an encoding the upload refused | The template is downloaded with the mark, which the upload already strips |
