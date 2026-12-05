# 0002. Read saved evidence by default

**Status.** Accepted for maintained notebooks with a saved-results workflow.

## Context

Readers use the same notebooks to inspect completed experiments and to prepare or run new work. This made it easy for a missing file or a stale switch to send a reader into data preparation, fitting, or recalculation. The November 2 review settled the default as reading saved results and reporting missing work. The [reader change record](../docs/run-records.md#2026-11-02-stage4-read-saved-default-run-all-preserves-completed-evidence) preserves that decision and its checks.

## Decision

Default to `READ_SAVED_RESULTS = True` with the applicable computation switches off. Build displays from available saved records and report missing or incompatible evidence. Keep extraction, fitting, analysis of saved predictions, and result-file writes behind the explicit controls for those operations. When editing source without running the notebook, preserve its saved outputs and execution counts.

## Consequences

Reading a notebook can surface missing coverage without starting compute work. A reader may regenerate a display from existing reports, while updating the report itself requires a separate analysis switch. An earlier display stays in the notebook until a reader runs the display and saves it.

## Code and checks

- Check both the reading flag and the notebook’s analysis switches against the [saved-results runbook](../Code/stage4/RUNBOOK.md#read-saved-results-without-starting-work). Some notebooks can explicitly compute a new comparison from existing predictions while keeping the reading flag on.
- [Saved-results branch tests](../tests/test_stage4_saved_results.py) use synthetic files and block producer and write paths. For source-only edits, compare retained cell outputs and counts before and after.
