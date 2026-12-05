# 0003. Preserve Newton launcher contracts when aligning setup

**Status.** Accepted for the notebook setup standardization.

## Context

Related notebooks had different names, comments, and cell layouts for the same setup work. The user asked for a common pattern while preserving local behavior and Newton execution. Some setup details are programmatic interfaces. For example, the Fusion Studies launcher finds exactly one `fusion-study-settings` cell and inserts job overrides after it. Grouped Stability has its own settings tag and overrides.

## Decision

Use the familiar sequence of imports, project paths, and settings. Within settings, put the run mode, comparison scope, seeds, training settings when applicable, and data, cache, and result locations in predictable places. Reuse names and comments when their meaning matches. Before moving settings, inspect the actual launcher and preserve the identifiers, cell tags or IDs, assignment order, paths, and device behavior it depends on.

## Consequences

Readers can move between notebooks without relearning basic setup. Each experiment retains its own defaults and interface. A change to a launcher-facing setting needs the notebook and launcher checked together, even if local execution would still work.

## Code and checks

- Inspect the settings selection and override placement in the [Fusion Studies launcher](../execution/arcc/fusion_studies/run_fusion_study.py) and the [Grouped Stability launcher](../execution/arcc/grouped_stability/run_grouped_stability.py).
- Check settings tags and injected overrides using the existing [launcher tests](../tests/test_arcc_fusion_studies.py) and the [notebook and shared-code check guide](../tests/README.md#after-editing-a-notebook-or-shared-code).
