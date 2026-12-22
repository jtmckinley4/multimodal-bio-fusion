# Evidence for the ICML 2027 manuscript

Use these questions to plan Results. Keep only comparisons the authors can support with saved results. Record the dataset, split, named reference, metric, seeds, paired interval and resampling unit alongside each draft sentence. The [figure plan](FIGURES.md) identifies candidate displays.

One results subsection per claim, in this order. A claim is written only once the evidence
line beneath it carries a number and a paired interval from a saved report. Where the
evidence did not support the claim as it was first worded, the claim has been reworded to
what the evidence supports, and the original wording is kept under "What was claimed before"
so the change is visible rather than silent.

The coding benchmarks resample exact nucleotide sequence groups. Partner tables resample the named partner groups. Both use 2,000 draws, with the three
training seeds averaged inside each draw. "Resolved" means the 95% interval excludes zero.
Unresolved is not the same as equal: at these group counts the resampling cannot separate
differences of a few thousandths.

Status as of 2026-12-21: claims 1, 3 and 5 have their evidence, read from saved paired
reports. Claim 2 has one half with intervals and one half with means only. Claim 4 is
unread. Claim 6 does not exist yet.

Every number below was checked against its report on 2026-12-21. Two were wrong in the
previous version of this file and are corrected here: the RPI2241 range, and a claim that
the normalized-concatenation result was resolved when no interval for it exists.

---

## 1. When does fusion improve on the strongest individual encoder chosen on validation data?

Scope: the coding tasks, where DNA, RNA and protein all derive from one sequence.

- Comparison: the fusion head against the single encoder **selected on validation**, never
  against the best single encoder seen on test.
- Source: `newton_coupled_mamba/reports/three-seed-paired-intervals-v1.json`
- Figure: `fusion_vs_single.pdf`, `coupled_mamba.pdf`

**Evidence.** Shared recurrence minus the single encoder chosen on validation data:

| Benchmark | Difference | 95% interval | Resolved |
|---|---|---|---|
| E. coli (accuracy points) | +5.4 | [+2.8, +8.0] | yes |
| CoV-Vac (Spearman) | +0.002 | [−0.022, +0.026] | no |
| Fungal expression | +0.009 | [−0.024, +0.042] | no |
| mRNA stability | +0.004 | [−0.006, +0.014] | no |

> **Claim.** On E. coli protein abundance, a shared state-space recurrence over the three
> codon-aligned streams is resolved above the single encoder chosen on validation data by 5.4
> accuracy points [+2.8, +8.0]. On the other three benchmarks the intervals for shared recurrence include zero.

**What it does not show.** It does not show that fusion fails on the other three. Three of
four intervals include zero, and at 400 to 3,021 groups the resampling cannot separate
differences below roughly 0.02 Spearman. The honest statement is that the gain is resolved
on one benchmark and unresolved on three.

**What was claimed before.** "Fusing three views of one coding sequence rarely beats the
best single encoder." That was written from three-seed means. The E. coli interval does not
support "rarely" as a blanket statement.

---

## 2. How much of the cross-attention gain remains after matching input normalization?

Scope: the fusion-variant study and the Coupled Mamba panel.

- Comparison: each recurrence design against plain concatenation, and the no-recurrence
  control against the recurrences at matched preparation.
- Source: `three-seed-paired-intervals-v1.json`, and the December 9 fusion-variant returns
- Figure: `fusion_architectures.pdf`, `attention_tests.pdf`

**Evidence.** On CoV-Vac and fungal expression all three designs, **including the one with
no recurrence at all**, are resolved above concatenation: +0.048 [+0.030, +0.065] and +0.023
[+0.006, +0.042] for the shared recurrence, with the no-recurrence control sharing the gain.
Normalized concatenation scores 0.8377 on CoV-Vac and 0.8310 on fungal as three-seed means
over two bundles. **These are means with no interval**: no paired report exists for the
variant panel, and the fits live in the untracked `Claude outputs/newton_returns/2026-12-09/`
rather than under `Code/stage4/results/`. Both need fixing before the claim is written.

> **Observation.** On CoV-Vac and fungal expression, the control without recurrence reproduced the
> approximate advantage these designs hold over concatenation (+0.048 [+0.030, +0.065] and
> +0.023 [+0.006, +0.042] for the shared recurrence, matched by the no-recurrence control),
> so these results do not isolate the effect of projection or normalization.

**What it does not show.** The direct test is still missing: a concatenation arm with every
stream projected and normalized, run in the same panel. Until that exists the claim rests on
two designs agreeing rather than on one controlled contrast.

**Still needed.** Three things. The projected-and-normalized concatenation arm, which is
Mina's December 9 comment on slide 17 and is not built. A paired-interval report for the
variant panel. And those 24 variant fits moved into the tracked results tree.

---

## 3. Does the benefit of fusion depend on which molecular partners were seen in training?

Scope: the pair tasks.

- Comparison: each fusion model against the **better** of the two single-partner models,
  under each split.
- Source: `newton_pair_tables/reports/`, `partner_tasks_newton/reports/`
- Figure: `partner_panel_rpi2241_newton.pdf`, `partner_splits.pdf`

**Evidence.** With RNA held out, all four fusion models are resolved above both
single-partner models on NPInter-matched (+0.213 to +0.236 against the better single, protein
only) and RPI2241 (+0.121 to +0.161 against the better single, RNA only). With
both partners held out, no fusion model is resolved above the better single-partner model on any of
the three tables, and on DAP-seq concatenation and bilinear are resolved **below** the
DNA-only model when resampling 350 DNA groups at −0.069 [−0.124, −0.019] and −0.069 [−0.129, −0.013].

> **Claim.** All four methods improved on both individual models with RNA held out in NPInter-matched and RPI2241. With protein held out in NPInter-matched, protein alone scored higher on average than all four. With both partners held out, no gain over the stronger individual model was established on these three datasets.

Compare each partner separately. A comparison with pooled concatenation tests the fusion method. Random pairs require a matched split. On DAP-seq with both partners held out, the bilinear interval includes zero when resampling the four protein groups.

**What it does not show.** On NPInter-matched and RPI2241 with both held out the fusion
models are unresolved rather than beaten; only DAP-seq shows a resolved loss. The claim is
about the absence of a demonstrated gain, not about a demonstrated harm.

**A caveat that must be printed.** The grouping unit changes the power by two orders of
magnitude between splits of the same table: DAP-seq with the protein held out has four
groups, the same table with DNA held out has 1,786. Every interval needs its group count
beside it.

---

## 4. Does the choice of anchor change the benefit of correction?

Scope: the anchor-correction study.

- Comparison: the corrected anchor against the same anchor alone, for a weak and a strong
  anchor on the same task.
- Source: `anchor_correction`, `anchor_cross_attention_v1`
- Figure: `newton_anchor_correction.pdf`, `newton_anchor_attention.pdf`

**Evidence.** Not yet read as intervals. The December 9 drafts report +0.013 to +0.043 where
the interval is above zero, and nothing resolved for the mRNA-FM anchor. The reports under
`anchor_cross_attention_v1/reports/` have not been opened.

> Write the claim here, after reading those reports.

---

## 5. The measured fusion gain depends on the prediction head, so a gain reported without its head is not interpretable

Scope: the prediction-head panel, four tasks.

- Comparison: for each head H, the fusion gain under H minus the fusion gain under the
  TextCNN, on the same test rows.
- Source: the four reports under `newton_prediction_heads/reports/`
- Figure: to be created, `head_gain_shift.pdf`

**Evidence.** On CoV-Vac, cross-attention against the single encoder chosen on validation data is **−0.0024
under the TextCNN** and **+0.0995 under attention pooling**. The change in the gain is +0.1020
[+0.0633, +0.1421]. All four non-reference heads shift the gain by a resolved amount on that
task. The mechanism is in the component scores: moving to attention pooling costs
cross-attention 0.025 and costs the single RNA encoder 0.127. On E. coli the direction
reverses, the TextCNN giving the largest gain at +0.0623 and two heads lowering it by a
resolved amount. The head shifts the measured gain by a resolved amount on three of four
tasks.

> **Claim.** The fusion gain measured on these benchmarks is a function of the readout head
> as much as of the fusion mechanism: on CoV-Vac it moves from −0.002 to +0.099 across five
> heads, a shift of +0.102 [+0.063, +0.142], because a weaker readout costs the
> single-encoder baseline more than it costs the fusion model.

**Why this is the strongest claim in the paper.** It is the only one that generalizes beyond
our own architectures. It says a published fusion gain measured against a baseline under a
weak shared head may be an artefact of the head, and it is measured rather than argued.

**What it does not show.** It does not say the other heads are bad, and it does not say
published gains are wrong. It says the head is a variable that must be held fixed and
reported.

---

## 6. Selective residual block routing

Pending. Follow [Gantt and Details](../../planning/Research_Project_Plan_Gantt.xlsx) tasks 60 through 64. Keep the Stage 0 comparison with the frozen anchor separate from the RPI2241 comparison of fusion heads. The RPI2241 controls A1, A2 and B alone cannot show whether selective routing helps. The comparison needs D and the planned controls. Report uncertainty even when the result is inconclusive.

- [Experiment protocol](../../../execution/arcc/selective_correction/README.md)
- Evidence and figure pending review.

Open questions from the December 21 draft concern the T0 anchor and the E. coli objective. The existing E. coli benchmark uses classification.

---

## What the paper does not claim

- That these fusion mechanisms beat single encoders in general. Claim 1 is one benchmark of
  four.
- That coupling the recurrence helps. Shared state beats separate state on mRNA stability
  alone, +0.004 [+0.0001, +0.008], and runs the other way unresolved on CoV-Vac. This is the
  part of the design that is ours, and it is supported on one benchmark of four.
- That the no-recurrence control is a neutral floor. On E. coli it is resolved below plain
  concatenation at −2.9 accuracy points.
- Anything from the fungal expression gate fits. They have three-seed means and no interval
  report.
