# Architecture decision records

An architecture decision record (ADR) explains why the code is structured a certain way and what later changes need to preserve. Record decisions that affect multiple callers, define a compatibility boundary, or resolve a recurring design problem. A Git diff shows what changed. An ADR explains the trade-off and points to the code and checks that carry it forward.

Use [Run records](../docs/run-records.md#apply-the-provenance-workflow) for what ran, which inputs and settings it used, and the evidence it produced. Link a run record when an execution exposed a problem or verified a decision.

## Decisions

| Record | Status |
| --- | --- |
| [0001. Keep small displays in the notebook](0001-keep-small-displays-in-the-notebook.md) | Accepted |
| [0002. Read saved evidence by default](0002-read-saved-evidence-by-default.md) | Accepted |
| [0003. Preserve Newton launcher contracts when aligning setup](0003-preserve-newton-launcher-contracts.md) | Accepted |
| [0004. Keep comparison evidence traceable across displays](0004-keep-comparison-evidence-traceable-across-displays.md) | Accepted |
| [0005. Keep a presented deck or manuscript draft as its own dated file](0005-keep-presented-decks-and-drafts-as-dated-files.md) | Accepted |
| [0006. Show the named references beside every reported result](0006-show-named-references-beside-every-reported-result.md) | Accepted |
| [0007. State current results in reader-facing files and keep change history in run records](0007-state-current-results-and-keep-history-in-run-records.md) | Accepted |
| [0008. State the number of resampled groups beside every paired interval](0008-state-resampled-groups-beside-every-paired-interval.md) | Group unit and count accepted. Cutoff proposed. |
| [0009. Fit the matched reference, or say the comparison has none](0009-fit-the-matched-reference-or-say-the-comparison-has-none.md) | Proposed |

## Add or update a decision

Before changing or reviewing code covered by an ADR, read the active record and trace the affected behavior through the code, callers, and tests. Use the [project glossary](../glossary.md) when a term changes the meaning of the proposed work. Bring unresolved trade-offs to the people making the decision. For example, changing the Newton settings cell can affect how a submitted job applies its overrides, even when interactive notebook setup still works.

Write an ADR when a real choice about a code boundary, interface, or default is worth explaining to the next contributor. When a recurring mistake has an observable failure, use or extend a regression check. An ADR can explain the design behind that check. A discovery problem can often be fixed by linking the existing decision from the relevant skill or guide. See [Pocock’s guidance on decisions and recurring mistakes](../docs/sources.md#pocock-agent-workflows-for-design-and-review) and [Wilson et al. on regression checks in research software](../docs/sources.md#wilson-et-al-best-practices-for-scientific-computing).

Use one Markdown file per decision. Give it the next number and a short name, such as `0005-describe-the-decision.md`.

- **Status.** Use Proposed while a choice is under review, Accepted once agreed, or Superseded when a later record replaces it. Note the scope and who agreed when that matters.
- **Context.** Describe the problem and the options actually considered.
- **Decision.** State what the code should do and where the decision applies.
- **Consequences.** Explain what the choice makes simpler and what it costs or leaves to callers.
- **Code and checks.** Link the implementation, an applicable regression check, and any run record that informed the choice.

When a decision changes, add a new record and link it from the old one. Keep the old rationale so someone reading older code or saved results can reconstruct the choice. The short format follows [Michael Nygard’s approach](../docs/sources.md#nygard-architecture-decision-records). The use of active records during code review and linking of accepted replacements also follows [AWS’s ADR guide](../docs/sources.md#aws-consulting-and-replacing-architecture-decisions).
