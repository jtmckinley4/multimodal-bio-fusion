# Claims for the ICML 2027 submission

One results subsection per claim, in this order. A claim is written only once the
evidence line beneath it is filled in with a number and a paired interval from a saved
result. If the evidence does not support the claim as worded, the claim is reworded to
what the evidence does support, not the other way round.

Fill in the blanks by hand. The point of the blanks is that the number and the sentence
are written by the same person at the same time.

---

## Claim 1. Fusing three views of one coding sequence rarely beats the best single encoder

Scope: the coding tasks, where DNA, RNA and protein all derive from one sequence.

- Comparison: the fusion head against the single encoder **selected on validation**, not
  against the best single encoder seen on test.
- Evidence needed: per task, the fusion gain with its paired interval, across three seeds.
- Source: `Code/stage4/results/newton_h100_seeds012`, `grouped_stability_v1`
- Figure: `seeds_fusion_grid.pdf`, `fusion_vs_single.pdf`
- What it does **not** show:

> Write the claim here, in one sentence, with the number that carries it.

---

## Claim 2. Where cross-attention wins, the cause is input normalization, not sequence modeling

Scope: the fusion-variant study.

- Comparison: normalized concatenation against raw concatenation, and against
  cross-attention at matched capacity.
- Evidence needed: the normalization effect on its own, and what is left of the
  cross-attention advantage once normalization is controlled.
- Source: fusion-variant returns of 2026-12-09 (normalized concatenation,
  +0.046 CoV-Vac and +0.035 fungal, both resolved)
- Figure: `fusion_architectures.pdf`, `attention_tests.pdf`
- What it does **not** show:

> Write the claim here.

---

## Claim 3. Fusing two different molecules helps only when one partner was seen in training

Scope: the pair tasks.

- Comparison: fusion against each single-partner model and against the training-label
  baseline, on random-pair splits versus partner-held-out splits.
- Evidence needed: the gain under each split, with the resampling unit named.
- Source: `Code/stage4/results/partner_tasks_newton`, `newton_pair_tables`
- Figure: `partner_panel_rpi2241_newton.pdf`, `partner_splits.pdf`
- What it does **not** show: on partner-held-out splits no fusion model resolved against
  pooled concatenation, so this is a claim about what fusion needs, not about which head
  is best.

> Write the claim here.

---

## Claim 4. Correcting a single encoder with the others helps weak anchors and not strong ones

Scope: the anchor-correction study.

- Comparison: the corrected anchor against the same anchor alone, for a weak and a strong
  anchor on the same task.
- Evidence needed: both anchors, both intervals, so the contrast is the claim.
- Source: `Code/stage4/results/anchor_correction`, `anchor_cross_attention_v1`
- Figure: `newton_anchor_correction.pdf`, `newton_anchor_attention.pdf`
- What it does **not** show:

> Write the claim here.

---

## Possible fifth claim, pending the December runs

Selective residual block routing, if the staged pilot resolves. This claim does not exist
until stage 1 is in: A1, A2 and B on one RPI2241 partner-held-out split. Write nothing
here before then. The protocol's own prior is that a well-controlled negative result is
the expected outcome, and that is reportable as a fifth claim too, worded as a negative.

- Source: to be created
- Figure: to be created
