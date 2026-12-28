# Figure plan

**December 27, 2026 · [Gantt and Details](../../planning/Research_Project_Plan_Gantt.xlsx), task 39.** The [evidence questions](CLAIMS.md) give the comparisons and limits for each display. The tables below distinguish available source scripts from proposed figures. No figure is approved for submission yet.

## Test results and methods

Use the existing scripts as starting points. Check the plotted reference and split against the paired report before reusing an export. Paths below are relative to [Stage 4 results](../../../Code/stage4/results/).

| Question | Candidate display and source | Evidence to show |
|---|---|---|
| Methods | [Fusion architectures](../figure-sources/make_fusion_heads_figure.py) · `fusion_architectures.pdf` | Label frozen encoders, fusion and prediction separately. Identify the project’s recurrence adaptation. |
| 1 | [Shared recurrence](../figure-sources/make_coupled_mamba_figure.py) · `coupled_mamba.pdf` | Use `newton_coupled_mamba/reports/`. Name the encoder selected on validation for each test contrast. E. coli gained 5.4 accuracy points over ESM-2 8M. Separate accuracy from Spearman. |
| 2 · task 59 | Proposed projection-width table from [four paired reports](../../../Code/stage4/results/newton_projection_widths/) | Plot 512 and 600 minus plain concatenation about zero. Both stability intervals and the fungal 600 interval fall below zero. Place historical 128 and normalized Table 49 means in separate columns without paired bars. |
| 3 | [Partner comparisons](../figure-sources/make_partner_figures.py) · `partner_panel_rpi2241_newton.pdf` | Use `partner_tasks_newton/reports/` for RPI2241. Separate RNA held out, protein held out and both held out. Label each resampling unit and count. Keep this test panel separate from the validation pilot. |
| 4 | [Anchor studies](../figure-sources/make_newton_figures.py) · `newton_anchor_correction.pdf` and `newton_anchor_attention.pdf` | Separate `anchor_correction/` from `anchor_cross_attention_v1/reports/`. For the latter, show the skip path against the projected anchor alone. Check the reference in the script before reuse. |
| 5 · task 50 | Proposed `head_gain_shift.pdf` from `newton_prediction_heads/reports/` | Show CoV-Vac RNA-FM and cross-attention scores under each head alongside the paired change in gain versus TextCNN. Both scores fell with attention pooling despite a +0.1020 shift in gain. |

## Validation results under review

These are proposed displays. The available results support a progress update. Keep pending comparisons out of the plotted data.

| Question and source | Available now | What remains open |
|---|---|---|
| 6 · Stage 0, task 61 · [paired controls](../../../Code/stage4/results/selective/ecoli-protein/P1/anchor-controls/paired-validation.json) | Show out-of-fold T3 minus T0, T2, T4 and T5 across 728 groups. Mark the 2.5-point target only for T0. T3 fixed 131 decisions and introduced 90 errors across seeds. | The +1.88 points over T0 and +0.14 over T4 answer different questions. The comparison with T4 includes zero. |
| 6 · [Routing replay](../../../Code/stage4/results/selective/ecoli-protein/P1/anchor-controls/routing-replay.json) | Plot unmodified minus perturbed accuracy for shuffled positions (−0.02 points), matched donors (+2.31) and unrestricted donors (+2.26). Show the 12 permutations per condition as repeats within seeds. | Separate fixed-weight perturbations from retraining T4. A donor effect cannot identify a biological site. |
| 6 · RPI2241, tasks 63–64 · [pilot fits](../../../Code/stage4/results/selective/rpi-protein/P1/) | With protein held out, show AUROC for A1, A2 and B and paired differences. A2 minus A1 is +0.02173. Its interval spans zero only when also resampling RNA. | Add D, E and S after verification. Mark +0.030 only for the advancement comparisons in [Part 6](../../../Code/stage4/selective_block_attention.ipynb). |
| 7 · RegBN, task 66 · [grouped stability](../../../Code/stage4/results/regbn_diagnostics/1334821_0/seed0-validation.json) | Label seed 0 throughout. Show R0–R2 and R2 minus R1, −0.00072 Spearman [−0.00770, +0.00624]. Mark +0.010 only on this contrast. | Await R3, additional seeds and the alternative projection update. Keep the [24 paired batch replacements](../../../Code/stage4/results/regbn_diagnostics/1334821_0/batch-sensitivity/sensitivity.json) in a separate diagnostic panel for one fixed checkpoint. |

**Conditional display, task 65.** No partition results yet. If the study advances, show human mRNA half-life P3 minus P1, with a +0.010 validation Spearman target. Include randomized boundaries and cost before interpreting biological relevance.

## Appendix figures

| Figure | From |
|--------|------|
| `partner_splits.pdf` | split construction, schematic |
| `seed_protocol.pdf` | protocol, schematic |
| `newton_grouped_stability.pdf` | `Code/stage4/results/grouped_stability_v1` |
| `attention_tests.pdf` | fusion-variant returns |
| [Three-seed grid](../figure-sources/make_three_seed_figures.py) · `seeds_fusion_grid.pdf` | `newton_h100_seeds012/` |
| `fig4_layerwise_agreement.pdf` | encoder agreement study |
| `fig5_gain_vs_alignment.pdf` | encoder agreement study |
| `task_coverage.pdf` | schematic |

## Before submission

Show individual seeds separately from paired 95% intervals. State the held-out entity, sample size, group count and resampling unit in the caption. Use a zero line for differences and distinguish methods by markers as well as color.

Some saved figures bake wording into the image that the text no longer uses, "disjoint"
and "degree baseline" among them. Those images need regenerating from their sources so the
figure and the caption agree.

Every figure in the main body must be legible in grayscale at one column width, which is
about 3.25 inches. Check each one at that size rather than at the size it was drawn.
