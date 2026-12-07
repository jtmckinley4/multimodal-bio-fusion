# 0007. State current results in reader-facing files and keep change history in run records

**Status.** Proposed by Julian on December 6, 2026 for notebook Markdown, decks, manuscripts, and notes. Chase has not reviewed it.

## Context

Assistant-written notebook text, slides, and notes have repeatedly narrated how a result changed, with wording such as “previously”, “re-run”, or “corrected”, and with numbers from superseded runs. Julian has removed this several times. Someone reading a notebook or a slide needs what the saved evidence shows now. The history already has an owner. The [run records](../docs/run-records.md#apply-the-provenance-workflow) keep earlier interpretations, the reason for a change, and the affected displays.

## Decision

In notebook Markdown, decks, manuscripts, and notes, state the current result and its interpretation. Leave out earlier values, fixed bugs, and reruns. When an interpretation changes, record the earlier statement and the reason in the run record. An earlier comparison that is still valid evidence can appear under its own name, such as a seed-0 comparison beside the three-seed one. A manuscript’s progress section covers work since the last meeting with Mina.

## Consequences

Reader-facing files are shorter and stay consistent with their current outputs. Anyone auditing a change reads the run records. A correction takes two edits: the display and its record.

## Code and checks

- The [provenance workflow](../docs/run-records.md#apply-the-provenance-workflow) and the [shared-documentation workflow](../.agents/skills/multimodal-bio-shared-documentation/SKILL.md#preserve-decisions-and-interpretations) say where history belongs. [ADR 0002](0002-read-saved-evidence-by-default.md) explains why a saved notebook output can differ from current source until it is refreshed.
- No automated check exists. Searching reader-facing files for “previously”, “re-run”, and “no longer” finds most cases.
