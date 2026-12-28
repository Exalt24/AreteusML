# Gap round 27

Four reviewers ran the dashboard and read the repository: one across all three angles, then one each for keyboard and
phone and for a hiring engineer. None found anything new. The same day's comparison with eight other demos and a
first visit to the hosted copy did find gaps, so this round counts them. All nine are fixed.

1. The hosted demo ran on a processor without VNNI, where the INT8 arithmetic overflows: "where is my card" read
   61.1% where it reads 83.3% elsewhere. The loader turns on the exact kernels there.
2. Sidebar links, the Ctrl+Enter hint and the API address were below 4.5:1 contrast.
3. On a phone, Predict was below the first screen.
4. An example would not replace typed text and there was no button to clear it.
5. The first screen did not name the model or its score.
6. On a phone, the note against typing real account details was inside the closed menu.
7. The hosted demo loaded the model on the first Predict instead of once the page was up.
8. The README gave two 100-message figures that no committed file could reproduce.
9. A heatmap's alt text did not say which words were coloured darkest.

Left as they are: after Predict the message box is above the screen (the result repeats the message, and two columns
would narrow the answer), and a phone's batch table shows the intent and message first (rows to review are sorted to
the top and counted above it).
