# Gap round 26

Three reviewers, each with one angle, ran the local dashboard, API and the hosted demo. Two findings, both fixed.

1. After a second prediction the previous message's words stayed under the new answer, faded, until its own arrived
   (all three reviewers saw it, up to seven seconds with long messages). The wait now takes over that space.
2. Coming back to Inference while the words were being found left the other page's tail below it, such as the whole
   drift report from Explainability. The space below the page is cleared before the wait.

The failures reviewer also tried a second prediction while words were pending, a refused explanation and two tabs,
and found nothing that blocked a visitor.
