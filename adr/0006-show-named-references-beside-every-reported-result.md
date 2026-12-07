# 0006. Show the named references beside every reported result

**Status.** Proposed by Julian on December 6, 2026 for decks, manuscripts, and notebook summaries. It extends [ADR 0004](0004-keep-comparison-evidence-traceable-across-displays.md). Chase has not reviewed it.

## Context

Mina’s December 2 comments on the December 1 deck asked for the same thing in several places. She asked that the baselines always stay on the slide, which encoder the anchor is, for columns giving the gain and the fusion score beside the anchor correction, and that rows be added to the Coupled Mamba table without changing the rows already there. Each of those slides showed a difference or a new result without the scores it should be read against. Julian has also asked repeatedly that a figure accompany its table and never replace it.

[ADR 0004](0004-keep-comparison-evidence-traceable-across-displays.md) already requires a display to identify its reference. It does not require the reference’s score to be on the same page.

## Decision

Wherever a deck, manuscript, or notebook summary reports a fusion result, show the scores of its named references in the same table or figure. For the benchmark tasks these are the validation-selected single and same-input concatenation. For Partner Tasks they are both single-partner models and the training-label baseline. For Anchor Correction it is the anchor alone. Name the reference encoder as well as its role. When new fits arrive, add rows or columns to the existing table and keep the earlier rows. A figure goes beside its table.

## Consequences

A reader can check any gain against absolute scores without opening a notebook. Tables get wider and slides denser, so split a slide before dropping a reference. A display has to be updated when its selected reference changes.

## Code and checks

- [ADR 0004](0004-keep-comparison-evidence-traceable-across-displays.md) covers how a comparison is identified. The glossary defines the [references](../glossary.md#references-and-controls).
- No automated check covers decks or manuscripts. Read each results slide for its reference rows before a meeting. Slides 8 to 10 of the [December 9 deck](../docs/notes/Slides/Mina_Progress_2026-12-09.pptx) show the pattern.
