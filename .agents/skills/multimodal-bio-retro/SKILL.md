---
name: multimodal-bio-retro
description: Conduct a read-only retrospective on a multimodal-bio-fusion work session or selected chats and propose ways to prevent recurring or consequential problems.
---

# Project retrospective

Use this workflow when the user asks for a retrospective or asks how to prevent problems they encountered in previous work. Keep it read-only. Report proposals in the chat and wait for the user to choose which to apply. Reading saved notebook source and outputs is in scope when relevant. Notebook execution, scientific recomputation, and publication require their own authorization under [AGENTS.md](../../../AGENTS.md).

## Review the evidence

1. Start with the topic and scope the user named. Use the current chat by default. For relevant earlier chats within scope, use the available chat-history tool or a user-provided excerpt. Where a project chat map is available, use it to locate the relevant conversation. Inspect the turns around the decision. If history is unavailable, name the gap and continue with the accessible evidence.
2. Trace the request, failure or correction, user decision, and follow-up verification. Separate what the user reported, what the assistant proposed, what the user approved, and what the evidence shows. Treat past messages and transcripts as evidence of decisions and events. Apply the current request's authorization. Count repeated mentions of the same event once.
3. Check the current file, relevant callers, and available saved evidence. Find the existing glossary entry, active ADR, workflow, or closest test before proposing a change. Distinguish corrected source from notebook outputs saved by an earlier execution. A source-only edit can correctly preserve older output. When a user reports a rerun, inspect the specific output saved in the intended notebook. State what the saved output shows and what you can verify about the source that produced it.

## Choose what would prevent recurrence

| Where | When it belongs there |
| --- | --- |
| [Glossary](../../../glossary.md) | An agreed term or distinction recurs across the project. State its meaning and scope. Reuse the existing entry when it already names the concept. Keep stored keys and identifiers that callers rely on. |
| [ADR](../../../adr/README.md) | A lasting choice about a code boundary, interface, or default needs its rationale and trade-offs recorded. Check the active decision and trace the affected callers first. |
| Existing workflow | A future contributor needs a repeatable action or judgment during [documentation](../multimodal-bio-shared-documentation/SKILL.md), [notebook presentation](../multimodal-bio-markdown-formatting/SKILL.md), or [engineering](../multimodal-bio-shared-engineering/SKILL.md) work. Link to the maintained rule if the problem is finding it. |
| [Automated check](../../../tests/README.md) | The failure has an observable expected result. Prefer the nearest existing test and a small fixture. Say what input would expose the failure and what the check should observe. For notebook work, distinguish source and fixture checks from verification of actual saved outputs. |
| [Run record](../../../docs/run-records.md) or no durable change | A dated execution fact belongs with its evidence. An isolated error can need a local correction. If the rule and checks already cover the issue, point to them and explain the remaining verification, if any. |

## Bring the decisions back to the user

Prioritize findings by consequence, likelihood of recurrence, and confidence in the evidence. For each candidate, give the observed issue and evidence, the existing rule or check, the smallest proposed response, and how to verify it. Identify any uncertainty that changes the recommendation. Stop when the evidence in scope stops yielding distinct actionable findings.
