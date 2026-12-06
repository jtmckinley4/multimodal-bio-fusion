# 0008. State the number of resampled groups beside every paired interval

**Status.** Proposed by Julian on December 6, 2026 for saved reports, decks, manuscripts, and notebook summaries. It extends [ADR 0006](0006-show-named-references-beside-every-reported-result.md). Chase has not reviewed it. The floor of 20 groups is a starting value for Chase and Mina to confirm.

## Context

The [DAP-seq paired report](../docs/run-records.md#2026-12-06-paired-intervals-for-the-dap-seq-panel) resamples whole groups of test pairs, as the RPI2241 report does. With protein held out, the DAP-seq test pairs come from 4 transcription-factor families. Four groups can be drawn in only 35 distinct combinations, so the 2.5th and 97.5th percentiles are set by a handful of them. One comparison on that split, bilinear minus pooled concatenation, reads +0.038 with bounds of +0.030 and +0.053, which looks like a resolved gain. The report stores `groups` with every comparison, and neither the calculation nor a display treats a small count differently. RPI2241 resamples 61 to 272 groups. DAVIS, KIBA, and NPInter-matched will go through the same calculation.

We considered leaving this to a sentence beside each table, which is what the December 9 deck and the December 6 manuscripts do. We also considered withholding the bounds in the calculation, as it already does when a draw has an undefined AUROC.

## Decision

Wherever a 95% paired interval appears, state how many groups were resampled and what a group is, in the same table, caption, or sentence.

When fewer than 20 groups were resampled, do not present the bounds as a 95% interval and do not describe the difference as above zero, below zero, or resolved. Show the difference, the differences at each training seed, and the group count, and say that the test set has too few groups for an interval. The saved report keeps what it computed.

The floor is a convention. Twenty is proposed because below it one group is more than 5% of what is resampled, so a single unusual group can move a 2.5% tail by itself.

## Consequences

A reader can tell a wide test set from a narrow one without opening the report. Some held-out splits of the pair tables will have no interval to show, which is the accurate outcome when a split leaves a handful of groups. Displays that predate this record show the 4-family bounds with their group count and a sentence that they are not read as resolved. Marking such rows in the calculation needs a new report version, because a saved report is never replaced.

## Code and checks

- [`partner_reporting._paired_rows`](../Code/shared_code/fusion/partner_reporting.py) records `groups` for each comparison, and [`test_partner_reporting.py`](../tests/test_partner_reporting.py) covers the bounds it withholds for undefined AUROC draws. That check is the nearest one to extend if the calculation starts to mark rows under the floor.
- The glossary entry for the [95% paired interval](../glossary.md#scores-and-uncertainty) points here.
- No automated check covers decks or manuscripts. Read each interval table for its group count before a meeting.
