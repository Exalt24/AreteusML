# Feature standard ledger

_The interface is the Streamlit dashboard in `dashboard/`. One line per standard, filled from the source, then a gap sweep until a round finds nothing._

FEATURE intake | USED | dashboard/app.py | message box, example buttons, .txt and .csv upload, CSV template, everything checked before a request | tested: dashboard/tests/test_dashboard.py
FEATURE intake_shapes | USED | dashboard/app.py | paste one message, many lines as a batch, or a text or CSV file, with a refusal that says how to fix it | tested: dashboard/tests/test_dashboard.py
FEATURE intake_feedback | USED | dashboard/app.py | the result, warning or error appears under the button, and a saved correction also shows a toast | tested: dashboard/tests/test_dashboard.py
FEATURE undo | NA | the dashboard reads saved reports and only adds correction records; it never replaces or deletes anything
FEATURE empty_state | USED | dashboard/app.py | every missing report says what is missing and the command that makes it | tested: dashboard/tests/test_dashboard.py
FEATURE loading_state | USED | dashboard/app.py | a spinner with stage words for predictions, saving and statistics | tested: dashboard/tests/test_dashboard.py
FEATURE error_state | USED | dashboard/app.py | API and damaged-file failures are one plain sentence with the fix, and the typed text stays | tested: dashboard/tests/test_dashboard.py
FEATURE progress_cancel | NA | every action is a single request of at most 100 messages with a 60 second limit, so there is no long job to stop
FEATURE wait_feedback | USED | dashboard/app.py | spinners show the elapsed time while a request is waiting | tested: dashboard/tests/test_dashboard.py
FEATURE export | USED | dashboard/app.py | download of predictions, per-intent scores, comparison, top words, corrections and the drift report | tested: dashboard/tests/test_dashboard.py
FEATURE filter_sort | USED | dashboard/app.py | per-intent table is searchable with the weakest first, batch results list the least sure first | tested: dashboard/tests/test_dashboard.py
FEATURE persistence | USED | dashboard/app.py, backend/app/services/audit.py | the page is kept in the address, typed text across pages, corrections in the database | tested: dashboard/tests/test_dashboard.py
FEATURE first_run | USED | dashboard/app.py | three numbered steps and example messages on the Inference page | tested: dashboard/tests/test_dashboard.py
FEATURE limits_stated | USED | dashboard/app.py, dashboard/.streamlit/config.toml | character, message, comment and file size limits shown before they are hit | tested: dashboard/tests/test_dashboard.py
FEATURE recovery | USED | dashboard/app.py | the last results and typed text are kept, with a press to try again | tested: dashboard/tests/test_dashboard.py
FEATURE keyboard | USED | dashboard/css/custom.css, dashboard/app.py | every action is a native control with a visible focus ring, files can be chosen with a button | tested: dashboard/tests/test_dashboard.py
FEATURE labels_a11y | USED | dashboard/app.py | every control is labelled, pictures are captioned, confidence is said in words beside the colour | tested: dashboard/tests/test_dashboard.py
FEATURE responsive | USED | dashboard/css/custom.css | checked at 390 and 1280 px with no sideways scroll, tabs wrap on a phone | tested: dashboard/tests/test_dashboard.py
FEATURE presenter_fallback | USED | dashboard/app.py | report pages read saved files and work with the API off, with sample messages for live use | tested: dashboard/tests/test_dashboard.py
FEATURE copy_plain | USED | dashboard/app.py | plain sentences with no stack traces or local paths on screen | tested: dashboard/tests/test_dashboard.py
FEATURE consistency | USED | dashboard/css/custom.css, dashboard/.streamlit/config.toml | one set of colour tokens and one theme | tested: dashboard/tests/test_dashboard.py
FEATURE input_safety | USED | backend/app/api/routes/predict.py, backend/app/api/routes/feedback.py | the API caps text, batch and comment sizes with pydantic | tested: dashboard/tests/test_dashboard.py

GAP_ROUND 1 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=30 | fixed=30 | report=evidence/gap-round-1.md
GAP_ROUND 2 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=19 | fixed=19 | report=evidence/gap-round-2.md
GAP_ROUND 3 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=5 | fixed=5 | report=evidence/gap-round-3.md
GAP_ROUND 4 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=1 | fixed=1 | report=evidence/gap-round-4.md
GAP_ROUND 5 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=1 | fixed=1 | report=evidence/gap-round-5.md
GAP_ROUND 6 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=2 | fixed=2 | report=evidence/gap-round-6.md
GAP_ROUND 7 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=6 | fixed=6 | report=evidence/gap-round-7.md
GAP_ROUND 8 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=8 | fixed=8 | report=evidence/gap-round-8.md
GAP_ROUND 9 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=5 | fixed=5 | report=evidence/gap-round-9.md
GAP_ROUND 10 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=2 | fixed=2 | report=evidence/gap-round-10.md
GAP_ROUND 11 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=3 | fixed=3 | report=evidence/gap-round-11.md
GAP_ROUND 12 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=21 | fixed=21 | report=evidence/gap-round-12.md
GAP_ROUND 13 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=7 | fixed=7 | report=evidence/gap-round-13.md
GAP_ROUND 14 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=4 | fixed=4 | report=evidence/gap-round-14.md
GAP_ROUND 15 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=5 | fixed=5 | report=evidence/gap-round-15.md
GAP_ROUND 16 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=8 | fixed=8 | report=evidence/gap-round-16.md
GAP_ROUND 17 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=9 | fixed=9 | report=evidence/gap-round-17.md
GAP_ROUND 18 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=7 | fixed=7 | report=evidence/gap-round-18.md
GAP_ROUND 19 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=5 | fixed=5 | report=evidence/gap-round-19.md
GAP_ROUND 20 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=5 | fixed=5 | report=evidence/gap-round-20.md
GAP_ROUND 21 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=13 | fixed=13 | report=evidence/gap-round-21.md
GAP_ROUND 22 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=12 | fixed=12 | report=evidence/gap-round-22.md
GAP_ROUND 23 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=14 | fixed=14 | report=evidence/gap-round-23.md
GAP_ROUND 24 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=5 | fixed=5 | report=evidence/gap-round-24.md
GAP_ROUND 25 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=7 | fixed=7 | report=evidence/gap-round-25.md
GAP_ROUND 26 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=2 | fixed=2 | report=evidence/gap-round-26.md
GAP_ROUND 27 | agents=4 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=9 | fixed=9 | report=evidence/gap-round-27.md
GAP_ROUND 28 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=3 | fixed=3 | report=evidence/gap-round-28.md
GAP_ROUND 29 | agents=3 | angles=first-time-use,keyboard-and-phone,failures-and-abuse | found=8 | fixed=8 | report=evidence/gap-round-29.md
