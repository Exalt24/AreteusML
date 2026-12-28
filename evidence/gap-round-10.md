# Dashboard review, round 10 (2026-12-28)

Three fresh reviewers after the round 9 fix. The failure review found nothing new. The other two each found one gap, now fixed. The card fix was measured in a browser at 768, 960 and 1280 px.

| Found by | Gap | Fix |
|----------|-----|-----|
| First use | Moving a README section left literal newline characters, which swallowed a heading | The two headings are restored |
| Keyboard | Between about 768 and 1100 px the score cards were squeezed until numbers broke mid-digit | Cards and charts move to a new row instead of shrinking, and the word "accuracy" sits in the card label |
