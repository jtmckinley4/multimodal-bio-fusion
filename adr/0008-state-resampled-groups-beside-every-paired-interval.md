# 0008. State the number of resampled groups beside every paired interval

**Status.** Accepted for reporting the resampling unit and group count in saved reports, decks, manuscripts, and notebook summaries. The proposed 20-group cutoff remains provisional for review with Mina. Julian proposed this decision on December 6, 2026. It extends [ADR 0006](0006-show-named-references-beside-every-reported-result.md).

## Context

The [DAP-seq paired report](../docs/run-records.md#2026-12-06-paired-intervals-for-the-dap-seq-panel) resamples whole groups of test pairs, as the RPI2241 report does. With protein held out, the DAP-seq test pairs come from four transcription-factor families. Drawing four groups with replacement gives 35 distinct unordered combinations. Bilinear minus pooled concatenation has an observed difference of +0.038 AUROC with bounds of +0.030 and +0.053. With both partners held out, the report resamples the same test pairs by either four transcription-factor families or 350 genomic bins. The RPI2241 report uses 61 to 272 groups across its comparisons.

The December 9 deck and December 6 manuscripts use a note beside the table to explain the limited family count. The existing paired report separately withholds bounds when a draw has an undefined AUROC.

## Decision

Wherever a 95% paired interval appears, name the resampling unit and state the number of distinct test groups available for resampling in the same table, caption, or sentence. For example, give the count as “350 genomic bins.” Record the group count separately from the number of requested and valid draws.

### Proposed cutoff for Mina’s review

The proposal would withhold the 95% bounds and any classification based on their position relative to zero when the test set has fewer than 20 resampling groups. The display would show the observed difference, the differences by training seed, and the group count with an explanation that the test set has too few groups for an interval under this rule. Twenty is a candidate reporting convention. Its choice and application are pending Mina’s review.

If the rule is adopted, distinguish a small group count from undefined metric draws and from missing or untrained fits. Each condition answers a different question about the available evidence. Record any change to interval eligibility in a new report version and preserve the saved v1 reports.

## Consequences

The count lets readers see how many groups support an interval. The proposed cutoff would affect 22 of the 44 DAP-seq comparisons across the protein-held-out view and the both-held-out view that resamples families. The both-held-out view using genomic bins would meet the proposed group requirement. Check fit completion separately. The run record flags the DNA-held-out Interleaved Mamba comparisons because two fits did not train.

## Code and checks

- [`partner_reporting._paired_rows`](../Code/shared_code/fusion/partner_reporting.py) records `groups` for each comparison. [`test_partner_reporting.py`](../tests/test_partner_reporting.py) covers how it handles undefined AUROC draws and is the nearest check to extend if a group-count rule is adopted.
- The glossary entry for the [95% paired interval](../glossary.md#scores-and-uncertainty) points here.
- In deck and manuscript reviews, check that every paired interval shows the count and resampling unit together.
