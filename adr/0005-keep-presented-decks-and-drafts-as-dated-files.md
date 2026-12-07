# 0005. Keep a presented deck or manuscript draft as its own dated file

**Status.** Proposed by Julian on December 6, 2026 for meeting decks and manuscript drafts. Chase has not reviewed it.

## Context

The December 1 deck changed several times around its meeting. The [run records](../docs/run-records.md#2026-12-01-figures-manuscripts-and-deck-updated-with-the-december-1-newton-returns) name five checksums for it: the first delivery, the update for the Newton recipes, a copy with redrawn figures, a copy with the paired RPI2241 slide, and the copy that holds Mina’s comments. One is committed, one is an uncommitted working copy, and three were delivered outside the repository. A `.pptx` file is binary, so Git cannot merge two people’s edits and a diff cannot show what changed. “The December 1 deck” no longer identifies one file, and Mina’s comments refer to the slide numbers of the version she saw.

We considered continuing to edit the dated file and freezing it at the meeting. For the December 9 meeting Julian asked for a new file and left the December 1 file as it was.

## Decision

After a deck is presented, keep its file as presented. Comments added in PowerPoint are the one exception. Put later results, corrections, and answers to comments in the next dated deck, built from a copy of the previous one. Before a meeting, one person at a time edits the deck, and the run record gives the checksum of the version that was presented. A manuscript revision likewise gets a new dated `.tex` file, and the earlier draft stays.

## Consequences

A comment that cites a slide number keeps pointing at the slide Mina saw. A record can identify a deck by its date and checksum. A correction found after a meeting does not appear in the old deck, so state it in the next deck and in its run record. When both of us need to change the same deck, one person owns the file and the other sends slides or figures.

## Code and checks

- Decks are in [`docs/notes/Slides/`](../docs/notes/Slides/). The [December 9 deck record](../docs/run-records.md#2026-12-05-december-9-deck-answering-the-comments-on-the-december-1-deck) shows the pattern: a new file, the earlier file’s checksum unchanged, and the comments answered slide by slide.
- No automated check covers this. Before committing, confirm with `git status` that no earlier dated deck is modified, or that its only change is added comments. Use the glossary’s [presentation artifact names](../glossary.md#presentation-artifacts).
