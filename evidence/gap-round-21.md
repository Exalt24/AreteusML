# Gap round 21

Three reviewers, each with one angle, ran the live dashboard and API. Thirteen findings, all fixed.

## First use and wishes

1. The dashboard never showed where the served model is weak or what "review" means. Overview now has a
   Limits section read from `results/robustness.json`, the Inference page states the review threshold,
   and a marked answer says what one typing mistake costs.
2. The confusion matrix cannot be read cell by cell, and nothing showed a real wrong answer.
   `ml.training.robustness` now saves the ten commonest mix ups with one test message each, and Overview
   lists them.
3. No link to the source, the model card or the API docs. The sidebar has them.
4. The Feedback page suggested the model learns from corrections, and its table was named "Most
   Corrected Intents" while it counts the intent chosen as correct. Both now say what happens.
5. A made-up prediction ID was saved and counted. The API now refuses an ID it never gave out.
6. Predict was cut off on a 1280 by 720 screen. The message box is shorter.
7. The toast said "100% sure" beside a result of 99.9%. Both show one decimal.

## Failures and abuse

8. Fixing a mistyped prediction ID erased the chosen intent and the comment.
9. A failed Predict removed the word explanation from the previous answer.
10. The API accepted an empty prediction ID.

## Keyboard and phone

11. On a phone a long message pushed the answer off the screen. The intent and confidence now come first.
12. Focus was sometimes lost after "Wrong intent? Correct it".
13. The copy button beside the prediction ID had no focus ring.
