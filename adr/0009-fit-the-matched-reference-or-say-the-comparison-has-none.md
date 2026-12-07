# 0009. Fit the matched reference, or say the comparison has none

**Status.** Proposed by Julian on December 7, 2026 for every panel, saved report, deck, and manuscript table that reports a difference. It extends [ADR 0006](0006-show-named-references-beside-every-reported-result.md), which requires a named reference beside a result; this record is about whether that reference was ever fitted. Chase and Mina have not reviewed it.

## Context

A comparison is a subtraction, and a subtraction needs both terms measured the same way. Writing the slide for the queued [GTEx aggregation](../execution/arcc/gtex_mamba/README.md) showed that one of its four rows had no second term. The pilot's published ablation fits six rows: DNA, RNA, protein, DNA with protein, DNA with RNA, and all three. The new aggregation is fitted on four stream sets, one of which is RNA with protein, and the pilot never fitted that row. Three of the four rows could be set beside a pilot fit; the fourth would have been a score with an empty column next to it, which reads at a glance as a result.

The [prediction-head recipe](../execution/arcc/prediction_heads/README.md) has the same shape and happens to be correct: the TextCNN is not refitted, and the plan's $\Delta(H_0)$ comes from completed Newton fits at the same seeds, settings, splits, and caches. That is a property of how those fits were made, not of a rule anyone followed, and had they been at other settings every $I(H)$ in the plan would have been a difference between two experiments.

The failure is quiet. Nothing errors, no test fails, and the missing term shows up only as a blank cell, or as one of our fits silently subtracted from a published number produced under other conditions.

We considered leaving this to the reader, since ADR 0006 already requires the reference to be named. Naming it is not enough: "cross-attention" names a model that was never fitted on those inputs just as well as one that was.

## Decision

A panel that reports a difference fits the reference for every row of that difference, at the same seeds, settings, inputs, and splits, or states in the table and in the recipe that the row has no reference and why.

Call a reference fitted here because the published or pilot panel does not supply one a **matched reference**, declare it in the recipe's own variant list rather than adding it by hand afterward, and record in the recipe's README which rows it covers and which it does not.

A reference carried over from an earlier run is named with the conditions it was fitted under. A published value is never subtracted from one of our fits without saying so in the same sentence.

## Consequences

The GTEx recipe fits the RNA with protein row with the pilot's own aggregator, which takes it from twelve fits to fifteen. One extra fit per missing reference is small beside a comparison that cannot be made.

Tables gain cells that are explicitly empty rather than implicitly so. An empty cell with a reason beside it is evidence about the panel; an empty cell without one is a reader's error waiting to happen.

Reviewers get a cheap check: for every difference in a table, ask which fit the second term came from and under what settings. If the recipe does not answer, the comparison is not ready.

## Code and checks

- [`run_gtex_mamba.variants`](../execution/arcc/gtex_mamba/run_gtex_mamba.py) returns the aggregation's variants and then its matched references, and [`test_arcc_gtex_mamba.py`](../tests/test_arcc_gtex_mamba.py) asserts that the reference builds the pilot's aggregator rather than this recipe's.
- No automated check can tell that a comparison's reference is missing from a panel that never declared it. Read each difference column for the fit behind it before a meeting.
