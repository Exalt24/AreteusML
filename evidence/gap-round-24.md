# Gap round 24

Three reviewers, each with one angle, ran the local dashboard, API and the hosted demo. Five findings, all fixed.

## First use and wishes

1. The per-intent word table listed common words that argue against the intent ("up" and "top up" for Activate my
   card), because it ranked by size without the sign over a random 200 messages. It lists the words that argue for
   the intent on that intent's own test messages, and the saved lists were made again.
2. The training loss started near 9 on an axis where a random guess costs about 4.3: the run logged two batches
   summed. A line under the chart says so, and the trainer divides by the accumulation steps from now on. The
   published model was not retrained and the saved history is unchanged.

## Keyboard and phone

Nothing new.

## Failures and abuse

3. After new code reached the host, the first model stayed in memory beside a second one. The cache is cleared.
4. Two visitors arriving right after new code could give one of them a traceback. The pass is taken in turn.
5. A long message's answer waited for the word explanation, many seconds on a long one. The answer shows first and
   the words fill in.
