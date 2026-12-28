# Gap round 29

Three reviewers ran the dashboard and read the repository: first-time use, keyboard and phone, failures and docs. They
found eight gaps; all eight are fixed, and the dashboard ones were checked in a browser afterwards.

1. Browser Back changed the address and left the old page on screen. The menu now follows the address, and Forward
   still works.
2. The toolbars over images and tables stayed invisible when a keyboard reached their buttons.
3. Between 769 and 960 px the example buttons cut their names to an ellipsis.
4. At the same widths the ModernBERT confusion matrix tab was scrolled out of sight with nothing to show it was there.
5. At exactly 768 px, opening the menu by keyboard did not move focus into it.
6. `scripts/int8_layer_sweep.py` opened its models without the exact-kernel setting, so on a processor without VNNI it
   would not have reproduced its table.
7. The line between the two training setups had moved down to the size of an 11 GB card. It now sits at 11.5 GiB.
8. The sweep write-up gave 96 ms for the 8-bit variant where the results file says 76 ms.

Also pinned: the pipeline, the LLM runs and the notebook script now read the same dataset commit as the loader.
