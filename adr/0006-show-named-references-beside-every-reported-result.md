# 0006. Show the named references beside every reported result

**Status.** Accepted for decks, manuscripts, and notebook summaries. Julian proposed this decision on December 6, 2026. It extends [ADR 0004](0004-keep-comparison-evidence-traceable-across-displays.md).

## Context

Mina’s December 2 comments on the December 1 deck asked for the same thing in several places. She asked that the baselines always stay on the slide, which encoder the anchor is, for columns giving the gain and the fusion score beside the anchor correction, and that rows be added to the Coupled Mamba table without changing the rows already there. Each of those slides showed a difference or a new result without the scores it should be read against. Julian has also asked repeatedly that a figure accompany its table and never replace it.

[ADR 0004](0004-keep-comparison-evidence-traceable-across-displays.md) already requires a display to identify its reference. It does not require the reference’s score to be on the same page.

## Decision

Show the predictor’s absolute score and the named reference’s absolute score beside any reported difference. Put the scores in the same display or in a table beside the figure. In a deck, keep them on the same slide. Name the reference encoder and its role when both apply. Use the metric, split, and fitted seeds of the reported comparison.

Use the validation-selected single and same-input concatenation where the benchmark comparison calls for them. For Partner Tasks, show both single-partner models and the training-label baseline. For Anchor Correction, show the fitted anchor alone.

When new fits extend a comparable result set, add rows or columns and retain earlier rows that still answer a question. If earlier results are still useful under a different comparison, label their result set or scope explicitly. Put superseded values and the reasons for the change in the run records, following [ADR 0007](0007-state-current-results-and-keep-history-in-run-records.md).

## Consequences

A reader can check any gain against absolute scores without opening a notebook. Tables get wider and slides denser, so split a slide before dropping a reference. A display has to be updated when its selected reference changes.

## Code and checks

- [ADR 0004](0004-keep-comparison-evidence-traceable-across-displays.md) covers how a comparison is identified. The glossary defines the [references](../glossary.md#references-and-controls).
- No automated check covers decks or manuscripts. Read each results slide for its reference rows before a meeting. Slides 8 to 10 of the [December 9 deck](../docs/notes/Slides/Mina_Progress_2026-12-09.pptx) show the pattern.
