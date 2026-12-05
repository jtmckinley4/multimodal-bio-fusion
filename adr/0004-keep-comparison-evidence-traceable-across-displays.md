# 0004. Keep comparison evidence traceable across displays

**Status.** Accepted for notebook tables, figures, and written comparisons that present the same saved evidence.

## Context

Encoder Swaps shows a replacement encoder against the encoder it replaces, fusion against a validation-selected single, and alternative fusion heads against concatenation with the same encoders. Partner Tasks shows absolute scores and differences against different single-partner references. The walkthroughs repeatedly exposed ambiguity when a display omitted a reference or used a value that described a different comparison. Explaining a number in prose helped locally, but each display could still drift if it selected or labeled its evidence independently.

## Decision

Use the selected result set and report to identify each comparison in every view that presents it. Keep the benchmark, split or holdout, predictor, named reference, fitted seeds, metric, and units consistent across its table, figure, and written interpretation. Include the resampling unit when showing a paired interval. In a difference plot, identify the reference behind zero and make clear which direction favors the predictor. Derive displayed values and labels from the selected comparison wherever the display can read them directly.

Keep notebook-specific selection and small tables local, following [ADR 0001](0001-keep-small-displays-in-the-notebook.md). Use the existing report and plotting helpers where they already own shared computation or drawing behavior. Refresh any numerical interpretation that depends on changed evidence as part of the same review. Treat embedded notebook outputs as a record of their last execution, following [ADR 0002](0002-read-saved-evidence-by-default.md).

## Consequences

Readers can follow the same contrast from a figure to its detailed table and understand why two views of the same predictor can give different differences. Display changes need a check against the selected evidence and a reading pass for the explanation next to the output. Tables and figures can serve different purposes while keeping the comparison identifiable.

## Code and checks

- Trace the selected comparison through the [Encoder Swaps comparison views](../Code/stage4/encoder_swaps.ipynb#Compare-encoder-choice-fusion-gain-and-fusion-head), [paired lookup](../Code/stage4/encoder_swaps.ipynb#Inspect-a-paired-comparison), and [plotting helpers](../Code/shared_code/fusion/swap_figures.py).
- Check contrast identity, direction, units, and interval availability using the [Encoder Swaps figure tests](../tests/test_swap_figures.py), [Grouped Stability tests](../tests/test_grouped_stability.py), and [Partner Tasks display tests](../tests/test_partner_tasks_notebook.py). See the [project glossary](../glossary.md#scores-and-uncertainty) for paired intervals and variation across seeds.
