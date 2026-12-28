# Gap round 16 (2026-12-28)

Three fresh reviewers: first-time use, keyboard and phone, failures and abuse.

| Finding | Harm | Fix |
|---|---|---|
| A capitals message with a lowercase "thanks" or phone signature stayed in capitals | Wrong queue, sometimes unmarked | Capitals are judged line by line, once per message |
| A 65% answer said "Low confidence" beside "65.0% (medium)" | Two readings of one answer | The warning says "Not sure enough" |
| `run_all.py` threw away the output of the services it said to check | The cause of a failure was lost | Each service writes `logs/<name>.log` |
| The robustness script ended in a traceback without the INT8 model or the test file | The README's command looked broken | It says which command to run first, and the README lists both |
| The project tree called the Kaggle script folder the analysis notebooks | The data analysis was not found | Both folders are named |
| A cut-off intent name in the batch table had no visible way to be read | The answer was unreadable | The table says ticking a row reads it in full |
| At 390 px the per-intent table cut two weak intents to the same text | Could not tell which was weakest | A wider name column with the score beside it |
| A regenerated model card would drop the typo and capitals limits | The limits would disappear | The generator writes them |

Tests: `backend/tests/test_explain.py`, `ml/tests/test_docs.py`, `ml/tests/test_robustness.py`.
