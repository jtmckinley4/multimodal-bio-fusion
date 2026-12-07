# 0005. Keep a presented deck or manuscript draft as its own dated file

**Status.** Accepted for meeting decks and shared manuscript drafts. Julian proposed this decision on December 6, 2026.

## Context

The December 1 deck changed several times around its meeting. The [run records](../docs/run-records.md#2026-12-01-figures-manuscripts-and-deck-updated-with-the-december-1-newton-returns) name five checksums for it: the first delivery, the update for the Newton recipes, a copy with redrawn figures, a copy with the paired RPI2241 slide, and the copy that holds Mina’s comments. One is committed, one is an uncommitted working copy, and three were delivered outside the repository. A `.pptx` file is binary, so Git cannot merge two people’s edits and a diff cannot show what changed. “The December 1 deck” no longer identifies one file, and Mina’s comments refer to the slide numbers of the version she saw.

We considered continuing to edit the dated file and freezing it at the meeting. For the December 9 meeting Julian asked for a new file and left the December 1 file as it was.

## Decision

After a deck is presented, keep the exact file shown at the meeting and record its checksum in the run record. Save PowerPoint comments in a separately named copy that preserves the slide order and numbering. Record the annotated copy by its own filename and checksum when it is retained as evidence. Put later results, corrections, and answers to comments in the next dated deck. Before a meeting, one person at a time edits the working deck.

Keep the exact manuscript draft shared for review. Give the next shared revision its own dated `.tex` file and keep the prior draft. Use distinct version names when multiple copies are issued on the same date. Working copies can be edited until they are presented or shared.

## Consequences

A comment that cites a slide number keeps pointing at the slide Mina saw. The filename and checksum identify which copy was presented and which carries comments. Record later corrections in the next dated deck and its run record. When both contributors need to change the same working deck, one person owns the file and the other sends slides or figures.

## Code and checks

- Decks are in [`docs/notes/Slides/`](../docs/notes/Slides/). The [December 9 deck record](../docs/run-records.md#2026-12-05-december-9-deck-answering-the-comments-on-the-december-1-deck) shows the pattern: a new file, the earlier file’s checksum unchanged, and the comments answered slide by slide.
- Before committing, use `git status` to review changes to earlier issued files. Check the checksum against the run record if the presented copy is in doubt. Confirm that newly annotated copies have distinct filenames. Use the glossary’s [presentation artifact names](../glossary.md#presentation-artifacts).
