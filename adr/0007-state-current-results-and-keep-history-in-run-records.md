# 0007. State current results in reader-facing files and keep change history in run records

**Status.** Accepted for notebook Markdown, decks, manuscripts, and notes. Julian proposed this decision on December 6, 2026.

## Context

Assistant-written notebook text, slides, and notes have repeatedly narrated how a result changed, with wording such as “previously”, “re-run”, or “corrected”, and with numbers from superseded runs. Julian has removed this several times. Someone reading a notebook or a slide needs what the saved evidence shows now. The history already has an owner. The [run records](../docs/run-records.md#apply-the-provenance-workflow) keep earlier interpretations, the reason for a change, and the affected displays.

## Decision

In notebook Markdown, decks, manuscripts, and notes, state the current result and its interpretation. Identify any differences in result set, split, or comparison that the reader needs to interpret the evidence. An earlier comparison that still answers a question can appear under its own scope, such as a seed-0 comparison beside the three-seed comparison. Apply [ADR 0006](0006-show-named-references-beside-every-reported-result.md) to both displays.

Keep superseded values, corrected interpretations, and the history of fixes or reruns in the run records. When a result changes, record the earlier statement, the reason for the change, and the affected displays. A manuscript’s progress section can summarize work since the last meeting with Mina.

## Consequences

Readers see the current evidence with the context they need to interpret it. Contributors tracing a correction can follow the run record back to the earlier statement and forward to the affected displays. Update the display and run record together when the interpretation changes.

## Code and checks

- The [provenance workflow](../docs/run-records.md#apply-the-provenance-workflow) and the [shared-documentation workflow](../.agents/skills/multimodal-bio-shared-documentation/SKILL.md#preserve-decisions-and-interpretations) say where history belongs. [ADR 0002](0002-read-saved-evidence-by-default.md) explains why a saved notebook output can differ from current source until it is refreshed.
- No automated check exists. Searching reader-facing files for “previously”, “re-run”, and “no longer” finds most cases.
