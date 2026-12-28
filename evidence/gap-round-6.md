# Dashboard review, round 6 (2026-12-28)

Three fresh reviewers after the round 5 fix. The first use review and the keyboard and phone review found nothing new. The failure review found one gap, now fixed and covered by `dashboard/tests/test_dashboard.py`.

| Found by | Gap | Fix |
|----------|-----|-----|
| Failures | The per class word list showed intent numbers when the SHAP step had no names in its data | Numbers are turned into intent names |
| Follow-up check | The baseline trainer labelled its confusion matrix pictures, which the dashboard shows, with numbers | The trainer uses the intent names |
