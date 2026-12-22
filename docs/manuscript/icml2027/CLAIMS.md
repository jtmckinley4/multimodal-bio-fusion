# Evidence for the ICML 2027 manuscript

Use these questions to plan Results. Keep only comparisons the authors can support with saved results. Record the dataset, split, named reference, metric, seeds, paired interval and resampling unit alongside each draft sentence. The [figure plan](FIGURES.md) identifies candidate displays.

## 1. When does fusion improve on the strongest individual encoder chosen on validation data?

Scope: the coding tasks, where DNA, RNA and protein all derive from one sequence.

- Comparison: the fusion head against the single encoder **selected on validation**, not
  against the best single encoder seen on test.
- Evidence needed: per task, the fusion gain with its paired interval, across three seeds.
- Source: `Code/stage4/results/newton_h100_seeds012`, `grouped_stability_v1`
- Figure: `seeds_fusion_grid.pdf`, `fusion_vs_single.pdf`
- What it does **not** show:

> Write the claim here, in one sentence, with the number that carries it.

---

## 2. How much of the cross-attention gain remains after matching input normalization?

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

## 3. Does the benefit of fusion depend on which molecular partners were seen in training?

Scope: the pair tasks.

- Comparison: fusion against each single-partner model and against the training-label
  baseline, under each available holdout. Compare random pairs only if matched results exist.
- Evidence needed: the gain under each split, with the resampling unit named.
- Source: `Code/stage4/results/partner_tasks_newton`, `newton_pair_tables`
- Figure: `partner_panel_rpi2241_newton.pdf`, `partner_splits.pdf`
- A comparison against pooled concatenation tests the fusion method. A comparison against each partner alone tests the value of combining inputs.

> Write the claim here.

---

## 4. Does the choice of anchor change the benefit of correction?

Scope: the anchor-correction study.

- Comparison: the corrected anchor against the same anchor alone, for a weak and a strong
  anchor on the same task.
- Evidence needed: both anchors, both intervals, so the contrast is the claim.
- Source: `Code/stage4/results/anchor_correction`, `anchor_cross_attention_v1`
- Figure: `newton_anchor_correction.pdf`, `newton_anchor_attention.pdf`
- What it does **not** show:

> Write the claim here.

---

## 5. Does selective correction help beyond the controls?

Pending. Follow [Gantt and Details](../../planning/Research_Project_Plan_Gantt.xlsx) tasks 60 through 64. Keep the Stage 0 comparison with the frozen anchor separate from the RPI2241 comparison of fusion heads. The RPI2241 controls A1, A2 and B alone cannot show whether selective routing helps. The comparison needs D and the planned controls. Report uncertainty even when the result is inconclusive.

- [Experiment protocol](../../../execution/arcc/selective_correction/README.md)
- Evidence and figure pending review.
