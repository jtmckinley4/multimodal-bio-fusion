---
name: multimodal-bio-shared-engineering
description: Design, implement, debug, or review executable research code in this repository with readable boundaries, explicit scientific assumptions, and proportionate checks. Use for Python and notebook code; leave Markdown-only changes to the documentation workflows.
---

# Shared research engineering

Make the path from biological question to inputs, calculation, evaluation, and interpretation easy to follow. Work within [AGENTS.md](../../../AGENTS.md); this workflow does not authorize experiments, model downloads, commits, or publication. This file owns the workflow; the Claude skill is an entry point and requires no personal skill installation.

## Establish the affected behavior

Read the current code, callers, tests, and relevant [method explanation](../../../docs/README.md#understand-the-methods). Distinguish a refactor from a correction to failure behavior, a changed experimental configuration, or a changed scientific method. Identify the observable finish condition and what must remain true. Keep those changes reviewable separately even when they share a file.

When work changes or reviews a code boundary, interface, or default, use the [ADR index](../../../adr/README.md) to find relevant decisions. Follow any replacement link and check the active decision against the current code, callers, and tests. If the implementation or proposed change conflicts with it, identify the discrepancy and the affected behavior before revising the design.

Before naming a project concept in a new or revised file, interface, setting, test, or display, read the relevant [glossary](../../../glossary.md) entries. Search for those terms in nearby code and reuse names that express the same meaning. In review, verify that names and labels match the behavior or evidence they describe. Preserve existing serialized keys and launcher identifiers unless the task changes those contracts.

For relevant data boundaries, state what a row represents, how identities/order stay matched across modalities and targets, array dimensions, sequence/coordinate conventions, transformations, split groups, token limits, pooling, scoring, and seed roles. Apply only the assumptions involved in the task. Equal shapes do not establish biological correspondence. Reject an unsupported scientific option rather than silently selecting another method.

## Choose useful boundaries

Keep dataset/model choices, comparison settings, outputs, and interpretation visible in the experiment notebook. Extract a function when it names a coherent operation, shares a rule, or enables a meaningful independent check; one caller can be sufficient. Use a record for related named data and a class when persistent state or lifecycle justifies it. Avoid arbitrary line limits, one wrapper per action, and speculative frameworks. Use names that identify roles, operations and consequential units or selection criteria; pass important helper inputs explicitly when that clarifies dependencies.

Share code when consumers must follow the same rule, not merely because their text resembles each other. Preserve deliberate differences between datasets, controls, metrics, and published evaluation protocols. Construct fresh estimators when callers need independent fits; do not share fitted state accidentally. Judge simplification by reader effort and maintenance, not file/function counts. [Selected design sources](../../../docs/sources.md#choosing-code-boundaries) explain KISS/YAGNI, DRY, function boundaries, and SOLID's responsibility/interface questions.

Choose function, cell and module boundaries separately. A helper can remain local to the notebook. Group executable cells by reading, editing and execution responsibility, not call relationships alone; a data reader and a rule for selecting baselines can merit separate cells even when short. Keep tightly related small helpers together rather than requiring one function per cell. Separate definitions from inspection, fitting or writing calls when useful, keeping execution modes and scheduling visible.

Use guards, early returns or skipped irrelevant loop items when they make the main path clearer. Retain nesting that expresses required ordering, resource lifetime or error recovery. Keep selection, comparison eligibility and uncertainty calculations identifiable rather than burying them in loading or display code.

In notebooks, use concise comments beside unfamiliar imports, non-obvious operations, units, and consequential implementation choices to explain their role or reason where readers encounter them. Group imports by useful purpose, identifying unfamiliar dependencies locally while preserving required import order. Keep broader biological reasoning, mathematical explanation, relationships between analyses, and result interpretation in adjacent Markdown. Comments should connect the implementation to that explanation without duplicating it or merely restating syntax; familiar imports and obvious assignments usually need no commentary.

Use a familiar setup order in related notebooks. Begin with imports and project path lookup, then show the run mode, comparison and seed settings, and locations for data, caches, and results. Group settings by the decisions they control and keep them visible. Use the same names and comment wording where behavior matches. Preserve experiment-specific path and device rules and any cell IDs, tags, or override order required by launchers. Include an explicit local pilot when establishing a fitting notebook's run modes. Use a bounded selection of fits, an explicitly chosen device, the same scientific settings, and a dedicated output folder.

## Handle resources and recoverable work

For Newton work, start with the [Newton runbook](../../../execution/arcc/README.md) and its guide for the specific experiment. Use those guides for upload verification, GPU preflight, submission, monitoring, retries, and transfers. Check the job logs before retrying and verify the expected fit coverage in the matching workspace before exporting results.

Separate calculation from external input/output or presentation when that boundary helps a current consumer or check. Release owned models and files on success and failure. Preserve the operation's original exception if cleanup also fails; otherwise report a cleanup failure. Reuse a cache only when its actual inputs and computation identity match; a producer's evidence differs from the environment consuming the cache. Report incompatible or damaged caches before expensive recovery.

For affected file producers, validate content before publishing a complete replacement and preserve the last completed artifact on failure. Retry only known recoverable operations with bounded attempts/time and a retained failure cause. Add coordination only for actual competing writers. A hash or file's existence alone does not prove completeness, correctness, or historical provenance.

When repairing code used by a running notebook or process, distinguish the saved implementation from code already loaded in memory. Check automatic reload or other dynamic loading before claiming an edit will leave the current operation unaffected. Preserve the authorized running operation, and state when the change takes effect and which reload, restart, or setup steps are needed; those steps remain subject to the user's execution scope.

## Preserve result provenance

For result-producing work, including analysis of saved predictions or figure export, use the [provenance workflow](../../../docs/run-records.md#apply-the-provenance-workflow). Before computation, identify the authorized operation, upstream evidence, computation identity, existing outputs and intended destination. Inspect the actual writer and reuse checks: a similarly named file or an available cache is not sufficient evidence of compatibility. Reuse verified records where the declared comparison permits it; missing or incompatible evidence does not authorize replacement fits.

Use the shared writers and validators for mechanical metadata, and retain their manifests with the outputs. A manifest that exists only in memory has not been saved. Where capture is incomplete, preserve recoverable evidence within the authorized scope and report the specific gap; do not backfill historical producer fields from the consuming environment or claim a custom path has checks it bypasses. After completion, failure, interruption or reuse, record the observed outcome and link the actual inputs, outputs and checks through the existing guide. A changed selection or uncertainty calculation is a new analysis of saved evidence, not a new model fit.

## Verify the claim and retain the reading route

Use the [existing check procedures](../../../tests/README.md) and the smallest meaningful additions: independent small answers, necessary mathematical properties, comparisons with prior behavior, or controlled failure fixtures. Comparing old and new code can preserve an old defect; synthetic checks do not establish biological validity. Select tolerances from the operation and tested conditions. The [research-software readings](../../../docs/sources.md#organizing-and-checking-research-software) explain these distinctions.

When fixing a recurring defect with an observable failure, use or extend the closest existing check at the affected interface. For example, verify the settings tag and that the launcher applies its overrides in the right order. Use the relevant ADR to explain why the interface matters and to point reviewers to the check.

During a non-result-producing notebook refactor, preserve scientific outputs, saved execution counts, and unrelated metadata. For structural changes, check definition order, mode guards, scheduling, selection and tie handling, and cleanup; update affected tests so coverage follows moved code. Refresh affected implementation-display content only, using an isolated setup namespace without saving new device/setup output. Do not run research bodies merely to update source links. Check affected Markdown, comments, docstrings, headings and status messages against actual branches, data access, units and failure behavior. Distinguish current settings from those established for retained outputs; a refactor does not establish a fresh execution.

Update affected explanations, source influences, and navigation through the [shared-documentation workflow](../multimodal-bio-shared-documentation/SKILL.md), rather than creating another reporting system. State what changed, what was checked, and remaining limits. Resolve scientific or scope-changing uncertainty before dependent work; continue independent authorized work where possible.
