# Gap round 25

Three reviewers, each with one angle, ran the local dashboard, API and the hosted demo. Seven findings, all fixed.

## First use and wishes

1. The attention heatmaps' colour bar said "Attention weight" for figures rescaled to 0 to 1 in each message. It and
   the page say they are scaled.
2. The heatmaps showed the first token's attention, but this model classifies from the mean of every token. They show
   what each word receives, and were made again.
3. The documented feedback call used a made-up ID, which the API now refuses. The docs say to use one from a reply.
4. Model Comparison's time read as the hosted demo's own. It names the processor it was measured on.
5. The code said the word charts came from logistic regression; the saved best baseline is a linear SVM. The
   architecture note about Streamlit claimed a data page and a missing API layer that are not so.

## Keyboard and phone

6. Coming back to Inference while the words were still being found held up the page's scroll and focus, which then
   moved under a visitor already using it. The page is set up first.

## Failures and abuse

7. Each click while the words were being found started the whole explanation again beside the last. An answer's words
   are worked out once, and a later run waits for them.
