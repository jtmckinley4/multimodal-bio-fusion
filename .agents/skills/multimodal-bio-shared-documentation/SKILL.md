---
name: multimodal-bio-shared-documentation
description: Report or review project findings in chat, slides, manuscripts and notebook Markdown. Maintain shared documentation and research sources. Exclude personal notes, individual paper reviews and executable edits.
---

# Shared research documentation

Use this workflow within the scope defined by [AGENTS.md](../../../AGENTS.md). Maintain shared explanations and useful source context so collaborators can continue without reconstructing a private chat. This repository file owns the workflow; the Claude skill is only an entry point.

## Choose the document and scope

Identify where the team maintains the content before editing a copy. For example, the [Gantt workbook](../../../docs/planning/Research_Project_Plan_Gantt.xlsx) owns the schedule, and the [manuscript README](../../../docs/manuscript/icml2027/README.md) identifies the working draft. Update the source first when authorized, then refresh requested figures or excerpts from it. Link to the source instead of maintaining another editable draft. State when only an export was checked.

For a refinement, identify the requested changes, their necessary consequences and what the user already approved. Preserve unrelated wording, examples, diagrams, emphasis, layout, notes and comments. When removing confidential numbers, keep the supported comparison, reasoning and decision. Check what disappeared as well as what was added. Raise optional redesigns separately.

Read the requested files and the relevant existing explanation. The [root README](../../../README.md) owns the project overview and setup. The [documentation index](../../../docs/README.md) helps readers find methods, sources and supporting material. The [Stage 1 README](../../../Code/stage1/README.md) connects the model panel and findings across stability and GTEx. [Agent context](../../../docs/agent-context.md) records unresolved questions, [selected sources](../../../docs/sources.md) explains why readings matter, and the [paper catalog](../../../docs/literature/papers/README.md) identifies retained files and versions. Link to the [method guides](../../../docs/README.md#understand-the-methods) and [test procedures](../../../tests/README.md) when readers need those details.

Before drafting or reviewing a shared notebook, guide, plan, handoff, or slide, check the relevant [project glossary](../../../glossary.md) entries against the source or implementation. Use the established terms in the title, headings, and explanation as they apply. If a name is ambiguous, check what the code or source calls it and resolve any remaining difference in meaning before recording an agreed recurring term.

When documenting a lasting code design choice, check the [ADR index](../../../adr/README.md) for existing decisions and the replacement process. Use [run records](../../../docs/run-records.md#apply-the-provenance-workflow) for what actually ran and link to the relevant ADR when the design choice explains that execution.

Use the repository's [Markdown-formatting workflow](../multimodal-bio-markdown-formatting/SKILL.md) for layout, equations, and citation placement. [AGENTS.md](../../../AGENTS.md#shared-documentation-and-sources) defines shared-file scope and the exception for individual notes and reviews. When drawing on those materials, preserve attribution and qualify the interpretation without rewriting the original. These shared workflows add no personal-study requirements.

## Write for the reader

Connect experiments through the finding that motivated the next comparison. Introduce the biological or technical background where it affects interpretation. For example, explain why translation loses synonymous codon differences before comparing protein and nucleotide encoders. Let the reasoning guide the narrative without requiring a list of research questions or a chronological account of every run.

- Lead with purpose and concrete meaning. The root README connects the research progression; stage READMEs develop their questions, choices, collective findings, and implications; notebooks connect each analysis to its inputs, calculations, outputs, and interpretation. Each README also provides navigation within its scope. Keep temporary assignments, approval discussion, and review summaries in the task conversation or an explicitly requested task record. Introduce the reading route before an extensive file inventory or results table. Explain unfamiliar file roles by what the reader uses them for, including whether a preparation step is needed to use an already supplied input.
- Match the form to the need: explanation develops understanding; reference supports lookup; instructions support an action. Do not force every page into one template. [Diataxis](../../../docs/sources.md#diataxis-start-here) explains these reader needs.
- Before drafting a workflow guide, outline the reader's actions in the order they need to happen. Identify where each action happens and which earlier step supplies its inputs. Give readers separate entry points when their starting conditions differ, such as setting up for the first time, reconnecting, or updating a workspace. Keep common steps in the shared guide and link to specific instructions where they apply. When a step can reuse an existing file, explain how to get it if it's missing. When a command creates a file or folder, name it there so readers know where to find it later.
- Keep one maintained owner for each shared explanation or rule and link to it. Brief definitions and reminders can stay where readers need them; an earlier mention or a link does not establish understanding. Choose how much context to repeat according to the distance from the earlier explanation, including separate files and likely time between readings. A stage README should make its current question and relevant concepts understandable locally while retaining what was introduced, reused, or changed from earlier stages. Links supply further detail and evidence without replacing that local explanation.
- When ambiguity is possible, identify each quantity's role in the current analysis: prediction target, measured or calculated input, encoder-derived representation, control, prediction, or evaluation metric. Restate the role when it changes; for example, GC content can be a target in one analysis and an input in another. Name the actual method and purpose instead of an unspecified "prediction component".
- Place qualifications beside their claims. Separate published findings, contributor interpretations, notebook outputs, and accepted project decisions. A source can influence a proposal without proving it or making it an adopted requirement.

[Google's tone and table guidance](../../../docs/sources.md#google-tone-and-tables) offers supporting writing advice; the repository's conventions also reflect direct contributor feedback.

## Check the evidence behind a claim

Before carrying a result into a summary, open the saved report or notebook output for that comparison. Check the following where they affect the claim.

- **Comparison.** Could a reader identify the biological target, inputs, encoders, fusion operation, prediction head, what changed and what stayed fixed from the prose, display and caption together? Use the [reference and control definitions](../../../glossary.md#references-and-controls) to explain how the comparator was selected. If the conclusion depends on that choice, show what the other relevant controls establish. For example, on protein-held-out RNA–protein pairs, compare fusion with RNA alone and training-label frequencies before attributing a gain over protein alone to learned interactions.
- **Interpretation.** State the strongest supported result directly. A gain over one encoder supports combining those inputs under the tested conditions. Crediting a particular operation requires a comparison that isolates it. Check the underlying scores when reporting a [change in fusion gain](../../../glossary.md#scores-and-uncertainty). Distinguish observed changes, uncertainty and practical importance.
- **Values.** Match the metric, units, direction of subtraction and reference to the reported values. Reconcile sample counts against the split, exclusion rule, unit and source. Retain separately supported counts with an explanation when the difference cannot be resolved.
- **Coverage.** Check the identities behind each count and use the [evidence status terms](../../../glossary.md#saved-results). Four fit files could cover three seeds of one model and only one seed of the other. Date a queue snapshot separately from saved results.
- **Scope.** Check whether the conclusion holds when the encoder set, prediction head or held-out group changes. If fusion helped with RNA held out but the protein-held-out interval includes zero, name both outcomes. Count datasets separately from configurations. Attach uncertainty to the quantity and groups actually resampled.
- **Implementation.** For claims about missing functionality or fidelity to a paper, follow the [engineering checks](../multimodal-bio-shared-engineering/SKILL.md#establish-the-affected-behavior). Check which revision produced a saved result before using today's code to explain it.
- **Consistency.** Compare the revised statement with the methods, tables, captions and conclusions that describe the same experiment. Check linked drafts or slides within scope. Resolve differences against the underlying evidence, flag conflicts outside the edit scope and say what remains unverified if the evidence is missing.

## Review research reports

For a substantial revision, check the science first using the evidence checks above. Next organize the comparisons around the investigation. Finally replace vague claims with named subjects, concrete observations and their limits. Use only the passes relevant to a smaller edit.

Before adding a display, check whether the existing comparison can absorb the result. Combine comparable rows and separate incompatible protocols. Keep both a figure and a table when each serves a distinct purpose, such as showing a trend and supplying exact scores. In reports, number each display, give it a stable label and an informative caption, and explain its finding in the text. Identify the metric, units, split, reference, uncertainty and visual encodings where relevant. Check exported labels and colors against the glossary and project palette.

In the project-facing Overleaf reports, keep team revisions green and replies blue. Preserve contributor comments verbatim, including spelling, color, formatting and attribution. Mina’s earlier annotations include blue as well as red and orange. Use the surrounding source or history to establish authorship. Compare protected comments before and after editing, including nested and multiline text. If identity or preservation cannot be verified, state the limitation.

Answer the specific question and identify the evidence or change, its location and anything outstanding. If a comment refers to an earlier pilot or table number, identify that comparison before presenting a later study. Distinguish a reply from resolution. Mark a request as addressed, partially addressed, outstanding, deferred with a reason or awaiting clarification as appropriate.

For the final consistency check, include the executive summary and appendices. Follow references to confirm the destination supports the statement, check citations against the bibliography and preserve historical numbering in quoted comments. For an authorized Overleaf revision, compile the intended project, inspect the log and visually check the PDF for clipping, page breaks, legibility and separated comments and replies. Recheck affected pages after fixes. Report what was inspected and any unresolved issues.

## Preserve decisions and interpretations

When explaining an existing analysis, inspect the relevant code for consequential choices about data, transformations, models, settings, and evaluation. Explain what the choice does, its consequences for interpretation, and its documented reason where known. Distinguish requirements from discretionary choices and inherited settings from documented reasons. A commit identifies where wording changed. Attribute the decision, motive or use of AI only when the record supports that attribution.

When recording results or revising a scientific interpretation, follow the [provenance workflow](../../../docs/run-records.md#apply-the-provenance-workflow). Connect the question, consulted evidence, decision, implementation or analysis version, result and interpretation through the existing owning documents and records. Preserve who proposed or interpreted an idea, the alternatives actually considered, the reason for a consequential change, and the human decision where known. Keep an AI proposal, authorization to investigate, an observed result, a software check and scientific acceptance as separate facts.

Retain an earlier interpretation with its evidence and add a linked correction or qualification when the conclusion changes. Identify affected figures, summaries or claims, or state that their dependency review is incomplete; do not silently rewrite history or claim every dependent artifact was checked. Keep reusable explanations in notebooks and execution-specific narrative in run records. Use the existing method, source and planning documents for decisions that belong there, linking the applicable version rather than copying full histories into agent context. The guide defines when an update needs a new analysis record and what routine edits do not need one.

## Select sources worth retaining

Retain a source when it supports or challenges a consequential shared claim or choice, offers an explanation likely to be useful again, or is a promising lead with a specific unanswered question. Keep relevant contrary evidence. Do not equate frequency of retrieval, popularity, or model confidence with importance.

Skip duplicate links, incidental lookups, and search results with no identified future use. Prefer the original paper or official documentation for technical claims; an accessible tutorial may separately be worth keeping for learning. Label an unread lead instead of treating it as assessed evidence.

Use the source index for reusable readings that need a route beyond one paragraph; do not duplicate a complete record in multiple files. Check where and why a retained source is used: link it beside the explanation or decision it supports, directly or through its annotated entry. Further reading and unresolved leads can remain in the index with a clear question; do not force them into evidence citations. When reconciling sources, compare work identity, revisions, and corrections before adding another entry for an alternate URL. Update an existing entry when the same work adds relevant reading scope or a new use.

## Leave enough context to reuse the source

An entry normally needs a descriptive title and exact URL or section, why it is useful, what was actually read, and where it informed the work if applicable. Add author, revision or access date, and important limitations when needed to identify or interpret it. Keep reading status, the source's claim, and the team's decision distinct.

For example, a documentation primer may explain the distinction between reference and explanation. That can inform how a shared page is written; it does not establish a biological claim or require a particular directory structure.

Distinguish a source that supports an existing choice from one that actually informed it. Link the affected artifact or decision when relevant, and identify which recommendations are implemented and which remain options. Do not infer historical influence or team adoption from a later citation.

Keep a dated reading record separate from current project use. If implementation advances after a source review, preserve what was read and unresolved then, and link the current artifact separately. Updating that link does not establish a fresh reading of the external source or resolve its earlier uncertainties.

For a changed or rejected interpretation, preserve the relevant source and briefly record what changed and why. A URL and access date do not preserve the page itself. Link to an existing retained copy where available; do not bulk-copy articles or archive chats as a substitute for a useful annotation.

Do not convert an author's recommendation into a team decision or a contributor's private notes into shared consensus.

## Finish the authorized work

During authorized project research, capture qualifying sources and their annotations before finishing, even if the discussion began in chat. For read-only work or private notes, report suitable shared additions without writing them, following the scope boundaries in AGENTS.md.

After a reorganization, check entry pages and descriptions against the new file roles. A link may resolve while sending readers to an overview where an executable experiment used to be. Update affected reading and execution routes, result locations, and producer labels after their destinations exist.

Before handing over a workflow guide, read each path in order from its stated starting point. At each handoff, check where the reader is working, what they need from the previous step, and what this step produces. Use consistent names for files and folders across sections. Verify commands and paths against the current implementation. When feedback exposes an assumption or a missing step, reread the full guide and check other sections that rely on it.

After replacing a term across a document, by hand or by script, read every sentence the replacement changed. A replacement can leave a phrase that repeats itself, a label that no longer matches its figure, or a reference renamed for a selection rule it did not use, such as a test-selected single called validation-selected. Leave quoted comments and predictions recorded before a result as written. The glossary lists the [replaced labels](../../../glossary.md#replaced-labels).

A meeting deck can be renumbered until it is presented. When a slide is added to or removed from such a deck, search the notes and guides that cite its slide numbers and update them. Run records keep the numbers they recorded, and [ADR 0005](../../../adr/0005-keep-presented-decks-and-drafts-as-dated-files.md) covers a deck after its meeting.

Check supported claims and follow the [documentation checks and reporting guidance](../../../AGENTS.md#checks-and-handoff). A small edit needs only the relevant checks, not a separate report.
