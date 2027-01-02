# Evidence for the ICML 2027 manuscript

The [cross-experiment evidence table](EVIDENCE.md) separates the benefit of adding encoders from the benefit of a particular fusion operation. It includes the proposed architecture and its controls.

Use these questions to plan Results. Keep only comparisons the authors can support with saved results. Record the dataset, split, named reference, metric, seeds, paired interval and resampling unit alongside each draft sentence. The [figure plan](FIGURES.md) identifies candidate displays.

**December 27, 2026 evidence snapshot.** Questions 1–5 cover test comparisons. Questions 6–7 cover validation only. The verification record below identifies later results for questions 6–7. See [Gantt and Details](../../planning/Research_Project_Plan_Gantt.xlsx), task 39, and the [run records](../../run-records.md). Paths to saved panels below start in [Stage 4 results](../../../Code/stage4/results/).

## Claim verification and AI disclosure

OpenAI Codex assisted with experimental design, implementation and optimization, analysis of saved predictions, interpretation, literature review, figures and drafting. Julian also reported using Claude. Before submission, each author should confirm which tools contributed to the work included in the paper, what they contributed and how the authors checked the output. Use that account for the AI disclosure.

The middle column records available evidence and gaps. A saved interval establishes what the analysis reported. A successful replay checks reproducibility. Neither establishes that the comparison supports the proposed wording.

| Claim | Automated checks or saved evidence | Human review needed |
|---|---|---|
| 1. Fusion versus one encoder | Three-seed paired report in §1. | Check the validation selection for each benchmark and limit the accuracy claim to E. coli. |
| 2. Normalization and projection width | 24 width fits verified. The normalization intervals still need their underlying report. | Check which comparisons used matched predictions. Keep the historical 128 and normalized means separate. |
| 3. Held-out partners | Split-specific reports in §3. DAP-seq has only four held-out protein groups. | Identify which partner alone scored higher for each split and investigate the Interleaved Mamba seed spread before citing that result. |
| 4. Anchor choice | The skip path has paired intervals. The earlier correction gains still need individual intervals. | Check which head was refitted and whether the encoder set also changed. |
| 5. Prediction head | Four saved reports include two E. coli encoder configurations. | Check both component scores and distinguish a larger fusion gain from a higher absolute score. |
| 6. E. coli selective correction | Replay reproduced class decisions with one block discrepancy. | Compare the trained shuffled control with the fixed-weight replay. Decide what each supports about position selection. |
| 6. RPI2241 | All 18 model hashes matched and three cutoffs were recomputed. The [six-model validation report](../../../Code/stage4/results/selective/rpi-protein/P1/paired-validation-20261229.json) supersedes the pilot for advancement decisions. | Check D against A1 and E, the timing of the decision rule and sensitivity to resampling both partners. |
| 7. Grouped mRNA stability | [Three seed receipts](../../../Code/stage4/results/regbn_diagnostics/1334822_2/verification.json) identify the same cohort. Use the [three-seed validation comparison](../../../Code/stage4/results/regbn_diagnostics/1334822_2/validation.json) in place of the seed 0 estimate for R2 versus R1. | Check the +0.010 criterion and separate final-batch sensitivity from evidence about the momentum-weighted update. |

**Human decisions.** No author decisions are recorded here yet. For each claim under consideration, add a row after an author checks the exact sentence against the cited evidence. Record any independent calculation or source check actually performed. If the evidence or wording changes, revisit the affected decision.

| Claim and proposed sentence | AI contribution and tool | Reviewer and date | Evidence version and what the reviewer checked | Decision and reason (include, qualify or defer) |
|---|---|---|---|---|

Unless stated otherwise, paired 95% intervals use 2,000 draws with differences averaged across training seeds 0–2 within each draw. Resample exact nucleotide sequence groups for coding tasks and the named partner groups for pair tasks. These intervals describe uncertainty across sampled groups conditional on fitted models. An interval spanning zero leaves the direction uncertain. Accuracy differences are percentage points.

## 1. When does fusion improve on the strongest individual encoder chosen on validation data?

The coding tasks use DNA, RNA and protein derived from one sequence.

- Comparison: the fusion head against the single encoder **selected on validation**, never
  against the best single encoder seen on test.
- Source: `newton_coupled_mamba/reports/three-seed-paired-intervals-v1.json`
- Figure: `fusion_vs_single.pdf`, `coupled_mamba.pdf`

**Evidence.** Shared recurrence minus the single encoder chosen on validation data:

| Benchmark | Encoder selected on validation | Difference | 95% interval |
|---|---|---:|---:|
| E. coli protein abundance, accuracy | ESM-2 8M | +5.4 | [+2.8, +8.0] |
| CoV-Vac, Spearman | RNA-FM | +0.002 | [−0.022, +0.026] |
| Fungal expression, Spearman | NT v2 100M | +0.009 | [−0.024, +0.042] |
| mRNA stability, Spearman | RNA-FM | +0.004 | [−0.006, +0.014] |

> **Claim.** On E. coli, the project’s Shared recurrence improved accuracy over ESM-2 8M by 5.4 points [+2.8, +8.0]. The other three intervals include zero. This comparison uses the codon-aligned adaptation of Coupled Mamba.

**What was claimed before.** "Fusing three views of one coding sequence rarely beats the
best single encoder." That was written from three-seed means. The E. coli interval does not
support "rarely" as a blanket statement.

---

## 2. Do normalization and wider projections explain the gains over plain concatenation?

**Normalization.** The [December 9 fusion-variant record](../../run-records.md) reports normalized minus plain concatenation of +0.046 Spearman [+0.027, +0.065] on CoV-Vac and +0.035 [+0.020, +0.052] on fungal expression. The same record reports no clear difference between normalized concatenation and cross-attention on either task. The intervals are recorded in the research log. Locate the underlying paired report before citing them in the paper.

**Recurrence.** On those tasks Shared recurrence gained +0.048 [+0.030, +0.065] and +0.023 [+0.006, +0.042] over plain concatenation. The No recurrence control also improved on plain concatenation. A gain over plain concatenation alone cannot establish a benefit from recurrence.

### Projection width, task 59

All 24 new fits are verified. Each row gives three-seed test means and paired differences against plain concatenation. E. coli uses accuracy and all other tasks use Spearman. The two historical columns are December 9 Table 49 means. The new [paired reports](../../../Code/stage4/results/newton_projection_widths/) compare 512, 600 and plain concatenation only.

| Dataset (groups) | Plain | 128, historical | Normalized, historical | 512 | 600 |
|---|---:|---:|---:|---:|---:|
| E. coli (712) | 58.43% | 56.6% | 56.9% | 57.63% | 58.01% |
| CoV-Vac (400) | 0.7919 | 0.781 | 0.838 | 0.7905 | 0.7867 |
| Fungal expression (430) | 0.7956 | 0.771 | 0.831 | 0.7852 | 0.7769 |
| mRNA stability (3,021) | 0.5598 | 0.556 | 0.552 | 0.5536 | 0.5509 |

| Dataset | 512 minus plain [95%] | 600 minus plain [95%] |
|---|---:|---:|
| E. coli | −0.80 [−2.53, +0.98] | −0.42 [−2.11, +1.31] |
| CoV-Vac | −0.00136 [−0.00767, +0.00462] | −0.00517 [−0.01344, +0.00260] |
| Fungal expression | −0.01039 [−0.02128, +0.00011] | −0.01865 [−0.03148, −0.00618] |
| mRNA stability | −0.00617 [−0.01130, −0.00122] | −0.00895 [−0.01455, −0.00312] |

> **Claim.** Neither wider projection improved on plain concatenation. Both widths reduced mRNA stability Spearman and width 600 reduced fungal expression Spearman. The remaining intervals span zero.

Width also changes parameter count. The experiment does not isolate compression from model capacity or test projection combined with normalization. Avoid pairing the historical means with the new fits.

---

## 3. Does the benefit of fusion depend on which molecular partners were seen in training?

These test results cover NPInter-matched, RPI2241 and DAP-seq.

- Comparison: each fusion model against the stronger of the two individual predictors,
  under each split.
- Source: `newton_pair_tables/reports/`, `partner_tasks_newton/reports/`
- Figure: `partner_panel_rpi2241_newton.pdf`, `partner_splits.pdf`

**Evidence.** With RNA held out, all four fusion models are resolved above both
models using one partner alone on NPInter-matched (+0.213 to +0.236 against the stronger individual model, protein
only) and RPI2241 (+0.121 to +0.161 against the stronger individual model, RNA only). With
both partners held out, no fusion model is resolved above the stronger model using one partner alone on any of
the three tables, and on DAP-seq concatenation and bilinear are resolved **below** the
DNA-only model when resampling 350 DNA groups at −0.069 [−0.124, −0.019] and −0.069 [−0.129, −0.013].

> **Claim.** All four methods improved on both individual models with RNA held out in NPInter-matched and RPI2241. With protein held out in NPInter-matched, protein alone scored higher on average than all four. With both partners held out, no gain over the stronger individual model was established on these three datasets.

Compare each partner separately. A comparison with pooled concatenation tests the fusion method. Random pairs require a matched split. On DAP-seq with both partners held out, the bilinear interval includes zero when resampling the four protein groups.

**What it does not show.** On NPInter-matched and RPI2241 with both held out the fusion
models are unresolved rather than beaten; only DAP-seq shows a resolved loss. The claim is
about the absence of a demonstrated gain, not about a demonstrated harm.

**A caveat that must be printed.** The number of groups available for resampling varies by split. DAP-seq has four protein groups with protein held out and 1,786 DNA groups with DNA held out. Every interval needs its group count
beside it.

---

## 4. Does the choice of anchor change the benefit of correction?

**Anchor Correction.** The [December 9 run record](../../run-records.md) reports E. coli gains of 2.2–2.9 accuracy points over ESM-2 8M (52.2%). No improvement was established over the refitted mRNA-FM predictor (59.0%). Both corrected predictors remained below their matched concatenation controls. Retain this as historical context until the individual intervals are attached. The [regression comparisons](../../../Code/stage4/results/anchor_correction/) are separate.

**Anchor Cross-Attention.** Here the anchor supplies queries and the prediction head is refitted. The skip path carries the anchor representation around the attention update. The [three-seed report](../../../Code/stage4/results/anchor_cross_attention_v1/reports/three-seed-comparison-v3.json) compares that model with the same projected anchor alone on E. coli test data.

| E. coli encoder set | Validation-selected anchor | Skip path minus anchor alone, accuracy points [95%] |
|---|---|---:|
| BioLangFusion encoder set | ESM-2 8M | +3.84 [+1.31, +6.46] |
| mRNA-FM replaces RNA-FM | mRNA-FM | −1.54 [−4.82, +1.64] |

The benefit differed across configurations. Both the available embeddings and the selected anchor changed. These intervals do not isolate anchor strength. Question 6 instead keeps a fitted predictor frozen.

---

## 5. How does the prediction head affect the measured fusion gain?

The four reports cover three datasets. Two E. coli configurations use concatenation. CoV-Vac and fungal expression use cross-attention.

- Comparison: for each head H, the fusion gain under H minus the fusion gain under the
  TextCNN, on the same test rows.
- Source: the four reports under `newton_prediction_heads/reports/`
- Figure: to be created, `head_gain_shift.pdf`

**Evidence.** On CoV-Vac, cross-attention against RNA-FM is **−0.0024
under the TextCNN** and **+0.0995 under attention pooling**. The change in the gain is +0.1020
[+0.0633, +0.1421]. All four non-reference heads shift the gain by a resolved amount on that
task. The mechanism is in the component scores: moving to attention pooling costs
cross-attention 0.025 and costs RNA-FM 0.127. On E. coli the direction
reverses, the TextCNN giving the largest gain at +0.0623 and two heads lowering it by a
resolved amount. The head shifts the measured gain by a resolved amount in three of the four configurations.

> **Claim.** On CoV-Vac, switching from TextCNN to attention pooling increased the measured advantage of cross-attention over RNA-FM by 0.1020 Spearman [+0.0633, +0.1421]. Both scores fell. RNA-FM declined more.

Report both component scores under each head. This finding alone cannot explain gains in other published studies.

---

## 6. Does learned block selection improve validation performance?

### Stage 0 on E. coli, tasks 60–62

The [18 initial fits and supplementary controls](../../../Code/stage4/results/selective/ecoli-protein/P1/) use ESM-2 8M as the frozen protein predictor (T0). The 33 supplementary fits include 15 fold-specific predictors, six constant corrections and 12 corrections trained on out-of-fold predictions. Each training sequence group received a prediction from a predictor fitted without that group.

Across seeds 0–2, selective correction (T3) reached 55.49% validation accuracy versus 53.62% for T0. It fixed 131 errors and introduced 90 across 2,184 decisions. The constant out-of-fold correction changed no decisions. The [paired differences](../../../Code/stage4/results/selective/ecoli-protein/P1/anchor-controls/paired-validation.json) use unrounded predictions and 728 validation groups.

| Out-of-fold T3 minus reference | Accuracy points [95%] |
|---|---:|
| T0 frozen predictor | +1.88 [+0.46, +3.34] |
| T2 global correction | +1.24 [−0.18, +2.61] |
| T4 separately trained shuffled control | +0.14 [−1.24, +1.51] |
| T5 dense correction | +1.33 [−0.09, +2.70] |

**What changed when the inputs changed?** In the [fixed-weight replay](../../../Code/stage4/results/selective/ecoli-protein/P1/anchor-controls/routing-replay.json), T3 minus shuffled positions after encoding was −0.02 points [−0.49, +0.44]. Replacing DNA and RNA together with another sequence’s embeddings at matched protein block count cost 2.31 points [1.39, 3.23]. Each comparison used 12 permutations. Replay matched all saved class decisions, with one additional DNA block selected for seed 2 on CPU.

The auxiliary sequence mattered in this replay. Useful position selection remains unproven. The mean gain missed the 2.5-point target and the comparison with T4 spans zero. Task 62 remains conditional.

### RPI2241 with protein held out, tasks 63–64

This exploratory pilot proceeded independently of task 62. The [nine validation fits](../../../Code/stage4/results/selective/rpi-protein/P1/) use RiNALMo Mega (150M) and ESM-2 150M on 712 pairs (399 positives).

| Model | Validation AUROC, mean ± seed SD |
|---|---:|
| A1 normalized concatenation | 0.88162 ± 0.00891 |
| A2 separate residual networks | 0.90335 ± 0.00306 |
| B dense cross-attention | 0.86986 ± 0.00986 |

| Difference | Primary 95% interval, 272 protein groups | Sensitivity, also resampling 227 RNA groups |
|---|---:|---:|
| A2 − A1, +0.02173 | [+0.00433, +0.03922] | [−0.00796, +0.05506] |
| B − A1, −0.01176 | [−0.02654, +0.00300] | [−0.03807, +0.01697] |
| B − A2, −0.03349 | [−0.05214, −0.01510] | [−0.06708, −0.00294] |

A2 led the pilot. Its advantage over A1 is sensitive to how partners are resampled. The [decision recorded after the pilot and before viewing D, E or S](../../run-records.md#2026-12-27-rpi2241-validation-decision-for-tasks-63-and-64) makes learned selection (D) versus A1 and random selection (E) primary. For task 64, D must gain at least 0.030 AUROC over **each** of A1, E, A2 and soft selection (S), with every lower paired 95% bound above zero. Apply Holm adjustment at 0.05 for confirmatory claims. B is secondary. D, E and S await verified results.

**Partitioning, task 65.** No results yet. If advanced, compare transcript regions (P3) with uniform blocks (P1) for human mRNA half-life. Require +0.010 mean validation Spearman and a positive lower paired bound. Check costs and randomized boundaries before attributing a gain to biology.

## 7. Does removing information predictable from RNA improve grouped mRNA stability?

**Task 66, validation seed 0 only.** On 3,493 rows in 1,662 groups, mRNA-FM alone (R0) scored 0.39217 Spearman. Concatenating unchanged streams (R1) scored 0.39192. Subtracting RNA-predicted components from DNA and protein (R2) scored 0.39120. [R2 minus R1](../../../Code/stage4/results/regbn_diagnostics/1334821_0/seed0-validation.json) was −0.00072 [−0.00770, +0.00624]. The +0.010 minimum applies only to this comparison. All 27,560 penalty checks passed.

**Final batch sensitivity.** Reconstructing the projection from the final 12 examples reproduced local predictions within 0.000001. With the head fixed, [24 paired batch replacements](../../../Code/stage4/results/regbn_diagnostics/1334821_0/batch-sensitivity/sensitivity.json) increased mean validation Spearman from 0.38816 for 12 examples to 0.38975 for 32. Twenty pairs improved, but only three batches of 32 exceeded R1. These are perturbations of one checkpoint. They cannot establish the effect of retraining or changing the update rule.

Defer conclusions until the matched random subtraction control (R3), other seeds and alternative projection update have been checked. Keep E. coli separate.

---

## What the paper does not claim

- That these fusion mechanisms beat single encoders in general. Claim 1 is one benchmark of
  four.
- That coupling the recurrence helps. Shared state beats separate state on mRNA stability
  alone, +0.004 [+0.0001, +0.008], and runs the other way unresolved on CoV-Vac. This is the
  part of the design that is ours, and it is supported on one benchmark of four.
- That the no-recurrence control is a neutral floor. On E. coli it is resolved below plain
  concatenation at −2.9 accuracy points.
- Anything from the fungal expression gate fits. Review the paired evidence before drafting a claim.
