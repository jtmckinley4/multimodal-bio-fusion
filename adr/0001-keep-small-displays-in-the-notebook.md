# 0001. Keep small displays in the notebook

**Status.** Accepted for the related research notebooks.

## Context

Encoder Swaps and Partner Tasks both need a train, validation, and test count table. The split rows come from different data structures, while the display has the same purpose. We considered a shared table helper and agreed to use the same simple pattern in each notebook so readers can follow the data and the display in one place.

## Decision

Keep short presentation code in the notebook. Use the same structure, labels, and comments where the behavior matches. Share computations and display functions when several callers depend on the same rule, such as drawing paired interval plots with a common interpretation.

## Consequences

The split counts can be traced to the inputs beside the table. A change to the shared display convention needs a comparison across the relevant notebooks. Each notebook still owns what its rows count, how its partitions are defined, and what the reader needs to know about that split.

## Code and checks

- Compare [Encoder Swaps split counts](../Code/stage4/encoder_swaps.ipynb#Benchmark-split-counts) and [Partner Tasks splits](../Code/stage4/partner_tasks.ipynb#Table-and-held-out-splits) for the local display pattern. Check that counts still describe the rows or groups used for that experiment.
- [Shared paired-interval drawing code](../Code/shared_code/fusion/paired_figures.py) handles common plotting mechanics. Each caller chooses the comparisons and supplies the labels and units.
