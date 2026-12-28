# Gap round 22

Three reviewers, each with one angle, ran the live dashboard and API. Twelve findings once the one two of them
shared is counted once, all fixed.

## First use and wishes

1. The message box showed a counter out of a million characters. The counter is gone.
2. The `[CLS]` and `[SEP]` marks took most of the attention, so the word colours were flat, and a long message
   shrank to unreadable type. The pictures now leave those marks out and wrap long messages onto more rows.
3. Intent names showed raw, such as `reverted_card_payment?`. Every place on screen reads them as words. The CSV
   download keeps the model's own labels.
4. The check the spelling line appeared under an off topic message too. It now starts "If this is about banking".
5. A single result never showed that it had been corrected. It now says what you corrected it to.
6. The one process demo still talked about an API and a person who reviews corrections. Those lines now differ there.
7. A confidence just short of certain printed as 100.0%. It prints as >99.9%.
8. The tab had the framework's default icon.

## Failures and abuse

9. In the one process demo a long list held the model until it finished, so every other visitor waited. The lock
   is now taken per message (`dashboard/tests/test_hosted.py`). A download that fails its checksum there now says
   the model could not be loaded instead of naming an API address.

## Keyboard and phone

10. With the phone menu closed, Tab still reached its three links off screen.
11. Opening the menu from the keyboard left focus on the page behind it. It now lands on the current page name.
12. The message box was about two lines tall with one message per line ticked. It is taller then.

## Checked in a browser

Both modes at 1280 wide: box height, the confidence text, the correction path and its mark, the tab icon and the
hosted wording. At 390 wide: the tab order with the menu closed, and where focus goes after opening it with Enter.
