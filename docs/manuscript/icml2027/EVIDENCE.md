# When do additional encoders improve prediction?

January 2 discussion · Evidence at `6e0ff56` · [Gantt and Details](../../planning/Research_Project_Plan_Gantt.xlsx), task 39 · [Claim-specific checks](CLAIMS.md)

**Choose the individual predictor first. Then ask what additional inputs buy, and finally what the interaction buys over using those inputs more simply.** The clearest example is human half-life. Adding protein to RNA-FM helped, yet the more elaborate region-aware models did not establish a further gain over concatenation with a coding-region indicator.

## Evidence for the design

| Setting | What helped? | What interaction did the comparison justify? |
|---|---|---|
| E. coli expression | With ESM-2 8M as reference, shared recurrence gained 5.38 accuracy points. With mRNA-FM available, concatenation gained 2.29 points over mRNA-FM with an interval spanning zero. | Preserve direct concatenation. Shared recurrence did not beat it convincingly. The available encoder set changes how much remains to gain. |
| CoV-Vac | Cross-attention beat concatenation in all eight swaps. Only the RiNALMo Mega comparison also clearly beat that configuration’s individual reference. | Test attention against normalized concatenation and the strongest individual alternative across configurations. This result alone cannot isolate attention from normalization. |
| Fungal expression | Replacing RNA-FM with mRNA-FM alone gained 0.1333 Spearman. Adding DNA and protein by concatenation then changed the score by +0.0004. | Prioritize encoder choice. The ProtBERT configuration benefited from fusion relative to ProtBERT, a different reference. |
| mRNA stability | On the grouped split, mRNA-FM beat RNA-FM. Neither concatenation nor cross-attention clearly improved on mRNA-FM. | Retain an unchanged individual prediction as an option. Keep grouped and published splits separate. |
| Human half-life | With RNA-FM at nucleotide positions, adding ESM-2 8M through concatenation gained 0.0646 Spearman over RNA alone. | Simple fusion captured a gain. Correct placement of the coding region mattered within attention. This does not establish a benefit from learned block selection. |
| Human translation efficiency | Pooled RNA and protein showed a higher mean than protein alone in the earlier probes. | Repeat with matched assignments before using this as evidence for a specific interaction. |
| NPInter-matched and RPI2241 | With RNA held out, pooled concatenation beat both individual models on both datasets. With both partners held out, neither dataset showed a clear gain over protein alone. | One vector per partner was sufficient for a demonstrated gain on unseen RNA. Generalization to two unseen partners remains open. |
| DAP-seq | With DNA held out, bilinear fusion beat pooled concatenation by 0.015 AUROC. With both held out, concatenation trailed DNA alone. | Test interactions between pooled features before token-level attention. The four protein groups limit inference. |

**Interpretation.** A lower-complexity model that improves on the reference demonstrates sufficiency for that gain. An interval spanning zero cannot establish equivalence. Concatenation can still learn interactions through the prediction head. Adding two streams together cannot identify which one helped. Changing an encoder can also change tokenization, coverage, width and optimization. The comparisons do not identify pretraining organism diversity as the cause.

## Coding sequences

The BioLangFusion encoder set uses NT v2 100M, RNA-FM and ESM-2 8M. Differences below are test accuracy **percentage points** for E. coli and test **Spearman correlation** elsewhere. Brackets are paired 95% intervals across exact nucleotide sequence groups, conditional on fits at seeds 0–2. Differences use unrounded scores. The four group counts in the substitution summary apply to the coding tables unless stated otherwise.

### Unchanged encoder set

[Codon-aligned Coupled Mamba comparisons](../../../Code/stage4/results/newton_coupled_mamba/reports/three-seed-paired-intervals-v1.json) use shared recurrence as the first model in each difference. The separate recurrence control retains sequence modeling within each stream. The no-recurrence control retains projections and normalization.

| Test benchmark | Individual reference | Shared − individual | Shared − concatenation | Shared − separate recurrence | Shared − no recurrence |
| --- | --- | --- | --- | --- | --- |
| CoV-Vac | RNA-FM | +0.0023 [−0.0218, +0.0261] | +0.0477 [+0.0305, +0.0655] | −0.0023 [−0.0058, +0.0009] | +0.0001 [−0.0091, +0.0094] |
| E. coli | ESM-2 8M | +5.38 [+2.76, +8.01] | −0.84 [−2.90, +1.17] | +0.89 [−0.37, +2.20] | +2.06 [+0.37, +3.70] |
| Fungal expression | NT v2 100M | +0.0086 [−0.0244, +0.0420] | +0.0233 [+0.0055, +0.0420] | −0.0010 [−0.0037, +0.0016] | −0.0022 [−0.0089, +0.0045] |
| mRNA stability | RNA-FM | +0.0040 [−0.0055, +0.0144] | −0.0036 [−0.0103, +0.0032] | +0.0040 [+0.0001, +0.0079] | +0.0020 [−0.0034, +0.0075] |

### Replacing RNA-FM with mRNA-FM

The first column of differences changes the RNA encoder alone. The next two add NT v2 100M and ESM-2 8M to mRNA-FM. The final column holds the three encoders fixed. The mRNA-FM comparison is explicit here. The full tables below name the seed 0 validation choice for each swap. Other panels used different candidates.

| Benchmark | mRNA-FM − RNA-FM alone | Concatenation − mRNA-FM | Cross-attention − mRNA-FM | Cross-attention − concatenation |
| --- | --- | --- | --- | --- |
| CoV-Vac | −0.0256 [−0.0600, +0.0059] | −0.0504 [−0.0822, −0.0177] | +0.0136 [−0.0113, +0.0395] | +0.0640 [+0.0386, +0.0931] |
| E. coli | +8.24 [+4.73, +11.66] | +2.29 [−0.37, +5.20] | −3.28 [−6.55, −0.05] | −5.57 [−7.77, −3.37] |
| Fungal expression | +0.1333 [+0.0927, +0.1760] | +0.0004 [−0.0156, +0.0162] | −0.0014 [−0.0182, +0.0155] | −0.0018 [−0.0105, +0.0071] |
| mRNA stability | +0.0141 [+0.0014, +0.0262] | +0.0014 [−0.0031, +0.0062] | −0.0065 [−0.0135, +0.0009] | −0.0079 [−0.0135, −0.0026] |

The [E. coli follow-up](../../../Code/stage4/results/newton_h100_seeds012/local_analyses/ecoli-followup-mrnafm-v1/ecoli_proteins__a8edeb68fc6e4834708b.json) instead held mRNA-FM alone fixed as the reference. Concatenation with RNAErnie, ERNIE-RNA or NucleicBERT differed by −1.03, −0.70 and −0.75 points respectively. All three intervals included zero. The report chose mRNA-FM retrospectively by mean test performance. These are descriptive comparisons against an external reference.

### Eight substitutions per benchmark

Each cell counts **interval above zero / interval containing zero / interval below zero**. The same examples recur across substitutions. These are descriptive counts of unadjusted intervals, not independent replications. See the [individual comparisons](#individual-encoder-substitutions) for every reference.

| Test benchmark | Groups | Concatenation over individual | Cross-attention over individual | Cross-attention over concatenation |
| --- | --- | --- | --- | --- |
| CoV-Vac | 400 | 0 / 2 / 6 | 1 / 7 / 0 | 8 / 0 / 0 |
| E. coli | 712 | 5 / 3 / 0 | 1 / 6 / 1 | 0 / 1 / 7 |
| Fungal expression | 430 | 1 / 7 / 0 | 2 / 6 / 0 | 2 / 6 / 0 |
| mRNA stability | 3021 | 1 / 7 / 0 | 1 / 5 / 2 | 0 / 4 / 4 |

**Two checks against overinterpretation.** With RiNALMo Mega (150M) on CoV-Vac, cross-attention gained 0.0273 [0.0094, 0.0457] over RiNALMo and 0.0314 [0.0151, 0.0481] over concatenation. Replacing RNA-FM in the cross-attention model itself gained only 0.0110 [−0.0059, 0.0279]. On E. coli all eight cross-attention means trailed concatenation. Seven intervals lay below zero and the ProtBERT interval included zero.

### Prediction heads and controls

Gain equals fusion minus the named individual predictor under the same head. The interval is for the **change in gain** relative to TextCNN. Selection was repeated by head at seed 0 in these reports. In particular, the fungal reference changes between heads and differs from the recurrence panel.

| Test benchmark | Fusion | TextCNN reference and gain | Attention pooling reference and gain | Change in gain [95% interval] |
| --- | --- | --- | --- | --- |
| [CoV-Vac](../../../Code/stage4/results/newton_prediction_heads/reports/cov_vac_degradation-fusion-gain-v1.json) | Cross-attention | RNA-FM -0.0024 | RNA-FM +0.0995 | +0.1020 [+0.0633, +0.1421] |
| [E. coli with RNA-FM](../../../Code/stage4/results/newton_prediction_heads/reports/ecoli_proteins-fusion-gain-v1.json) | Concatenation | ESM-2 8M +6.23 | ESM-2 8M +1.17 | −5.06 [−7.73, −2.48] |
| [E. coli with mRNA-FM](../../../Code/stage4/results/newton_prediction_heads/reports/ecoli_proteins_mrnafm-fusion-gain-v1.json) | Concatenation | mRNA-FM +2.29 | mRNA-FM +0.56 | −1.73 [−4.73, +1.08] |
| [Fungal expression](../../../Code/stage4/results/newton_prediction_heads/reports/fungal_expression-fusion-gain-v1.json) | Cross-attention | ESM-2 8M +0.1198 | RNA-FM +0.0704 | −0.0494 [−0.1067, +0.0080] |

On CoV-Vac both absolute scores declined with attention pooling. RNA-FM lost more. Always show the component scores when comparing heads.

| Control | Recorded result | Consequence |
|---|---|---|
| [Normalization](../../run-records.md#2026-12-09-the-last-december-7-returns-the-e-coli-anchor-correction-and-the-fusion-variants-read-into-the-deck-and-both-drafts) | Normalized minus plain concatenation gained 0.046 Spearman on CoV-Vac and 0.035 on fungal expression. Neither comparison with cross-attention separated clearly in the log. | Historical evidence. Locate the underlying paired intervals before manuscript use. |
| [Projection widths](CLAIMS.md#2-do-normalization-and-wider-projections-explain-the-gains-over-plain-concatenation) | None of eight 512- or 600-feature means beat plain concatenation. Both widths lowered stability Spearman and 600 lowered fungal expression Spearman with intervals below zero. | Preserve an uncompressed reference. Historical 128 and normalized means have different evidence coverage. |
| [Position-wise gate](../../../Code/stage4/results/gate_diagnostics_v1/reports/three-seed-comparison-v4.json) | Against the residual control, CoV-Vac gained 0.0242 with RNA-FM and 0.0257 with mRNA-FM. Both E. coli intervals included zero. | Test a gate against the same residual path without the gate. This is different from choosing a block. |
| [Anchor cross-attention](../../../Code/stage4/results/anchor_cross_attention_v1/reports/three-seed-comparison-v3.json) | On E. coli the skip path comparison gained 4.68 points over ESM-2 8M and lost 1.69 against mRNA-FM in the replacement set, by mean. | The anchor and the available embeddings both changed. The prediction head was refitted. |
| [Earlier anchor correction](../../run-records.md) | On E. coli, correction raised ESM-2 8M from 52.2% to 55.1%. No clear gain over mRNA-FM. | Separate possible improvement over a particular predictor from beating fusion. Do not pool these test results with Stage 0 validation. |
| [Grouped stability](../../../Code/stage4/results/grouped_stability_v1/reports/mrna_stability__0c3daa636261f77c1f10.json) | Across 1,687 groups, mRNA-FM minus RNA-FM was +0.0626 [0.0279, 0.0960]. Relative to mRNA-FM, concatenation gave −0.0003 [−0.0111, 0.0115] and cross-attention −0.0093 [−0.0263, 0.0077]. | A strong RNA predictor is a credible fallback here. |

## Full transcripts and partner benchmarks

[Human half-life, 1,933 test transcripts in 1,369 groups](../../../Code/stage4/results/region_aware_half_life_matched/rnahl-human/reports/three_seed_half_life_focused_v1.json). Three-seed Spearman differences use matching test groups.

| Comparison | Difference [95% interval] | What changed? |
|---|---|---|
| RNA and protein concatenation − RNA alone | +0.0646 [+0.0386, +0.0908] | Protein information and prediction capacity |
| Concatenation with coding-region mask − concatenation | +0.0032 [−0.0006, +0.0071] | Explicit region indicator |
| Position-wise gate − concatenation with mask | −0.0026 [−0.0058, +0.0006] | Gating |
| Coding-region attention − position-wise gate | −0.0066 [−0.0221, +0.0079] | Interaction mechanism |
| Attention with correct mask − attention with permuted mask | +0.0147 [+0.0052, +0.0230] | Mask placement within the same architecture |

The [seed 0 recurrence comparison](../../../Code/stage4/results/region_mamba_newton/reports/paired-seed0-v1.json) also favored the recorded mask over a permuted mask (+0.0200), while shared minus separate recurrence was −0.0008 [−0.0071, +0.0053]. This is a different model on the same cohort. A mask and a block boundary are different interventions.

NPInter-matched and RPI2241 pair RiNALMo Mega (150M) with ESM-2 150M. DAP-seq pairs HyenaDNA with ESM-2 150M.

Partner tables show **test AUROC differences** for seeds 0–2. Each comparison uses the same pairs within a split. With both held out, the two rows resample different groups on the same predictions. They are separate one-way intervals. All three datasets include sampled negatives. Score differences between splits also reflect different test populations.

### [NPInter-matched](../../../Code/stage4/results/newton_pair_tables/reports/npinter-matched-paired-auroc-v1.json)

| Held out | Resampled groups | Pooled concatenation − RNA alone | Pooled concatenation − protein alone | Bilinear − pooled concatenation | Cross-attention − pooled concatenation | Interleaved Mamba − pooled concatenation |
| --- | --- | --- | --- | --- | --- | --- |
| RNA | 922 RNA | +0.304 [+0.282, +0.324] | +0.235 [+0.203, +0.270] | −0.004 [−0.011, +0.004] | −0.022 [−0.036, −0.009] | ≈0 [−0.010, +0.010] |
| Protein | 49 protein | +0.133 [+0.062, +0.176] | −0.025 [−0.168, +0.191] | +0.004 [−0.015, +0.049] | −0.056 [−0.111, +0.009] | −0.008 [−0.060, +0.023] |
| Both | 272 RNA | +0.200 [+0.140, +0.255] | +0.031 [−0.028, +0.088] | +0.029 [−0.003, +0.060] | −0.024 [−0.052, +0.003] | +0.030 [−0.004, +0.066] |
| Both | 17 protein | +0.200 [+0.084, +0.221] | +0.031 [−0.045, +0.276] | +0.029 [+0.006, +0.099] | −0.024 [−0.129, −0.015] | +0.030 [−0.012, +0.077] |

### [RPI2241](../../../Code/stage4/results/partner_tasks_newton/reports/rpi2241-paired-auroc-v1.json)

| Held out | Resampled groups | Pooled concatenation − RNA alone | Pooled concatenation − protein alone | Bilinear − pooled concatenation | Cross-attention − pooled concatenation | Interleaved Mamba − pooled concatenation |
| --- | --- | --- | --- | --- | --- | --- |
| RNA | 120 RNA | +0.140 [+0.087, +0.215] | +0.197 [+0.118, +0.276] | +0.012 [−0.024, +0.049] | +0.021 [−0.003, +0.049] | −0.019 [−0.056, +0.013] |
| Protein | 272 protein | +0.049 [+0.012, +0.084] | +0.287 [+0.240, +0.341] | −0.012 [−0.028, +0.003] | −0.008 [−0.028, +0.012] | +0.007 [−0.012, +0.029] |
| Both | 61 RNA | +0.096 [+0.046, +0.165] | +0.063 [−0.128, +0.228] | +0.008 [−0.046, +0.071] | −0.012 [−0.044, +0.022] | +0.018 [−0.046, +0.078] |
| Both | 106 protein | +0.096 [+0.051, +0.144] | +0.063 [−0.058, +0.196] | +0.008 [−0.029, +0.051] | −0.012 [−0.039, +0.015] | +0.018 [−0.028, +0.063] |

### [DAP-seq](../../../Code/stage4/results/newton_pair_tables/reports/dapseq-paired-auroc-v1.json)

| Held out | Resampled groups | Pooled concatenation − DNA alone | Pooled concatenation − protein alone | Bilinear − pooled concatenation | Cross-attention − pooled concatenation | Interleaved Mamba − pooled concatenation |
| --- | --- | --- | --- | --- | --- | --- |
| DNA | 1786 DNA | +0.061 [+0.041, +0.080] | +0.296 [+0.273, +0.320] | +0.015 [+0.008, +0.023] | −0.054 [−0.069, −0.041] | −0.054 [−0.074, −0.033] |
| Protein | 4 protein | −0.020 [−0.083, +0.039] | +0.067 [−0.020, +0.208] | +0.038 [+0.030, +0.053] | +0.009 [−0.081, +0.095] | +0.012 [−0.021, +0.050] |
| Both | 350 DNA | −0.069 [−0.124, −0.019] | +0.065 [+0.025, +0.108] | ≈0 [−0.021, +0.020] | +0.036 [−0.012, +0.085] | +0.044 [+0.001, +0.088] |
| Both | 4 protein | −0.069 [−0.078, −0.019] | +0.065 [+0.043, +0.184] | ≈0 [−0.017, +0.033] | +0.036 [−0.027, +0.051] | +0.044 [−0.029, +0.099] |

### Other evidence and limits

| Study | What it contributes |
|---|---|
| [Stability and GTEx composition control](../../figures/composition-audit-20261228/pairs.csv) | RNA-FM and RiNALMo Mega CKA fell from 0.809 to 0.378 on stability and 0.845 to 0.488 on GTEx. Representation similarity does not measure the extra information available for a target. |
| [mRFP](../../../Code/stage1/mrfp_representation_control.ipynb) | Synonymous sequences share a protein. A protein-only predictor cannot distinguish these variants from sequence alone. |
| [LucaOne stability probes](../../../Code/stage4/results/lucaone/mrna_stability_comparisons.csv) | Both streams exceeded pooled concatenation of the three BioLangFusion encoders by 0.0924 Spearman [0.0658, 0.1196] across 3,021 groups. This changes representation family and capacity. It cannot isolate joint pretraining. |
| [Human pooled ridge probes](../../../Code/stage4/results/halflife_te/fusion_gains.csv) | Full transcript plus protein versus protein alone gained 0.0534 Pearson for half-life and 0.0299 for translation efficiency. Historical test selection and unequal assignments make these descriptive. |
| [Interleaved Mamba variants](../../../Code/stage4/results/newton_pair_variants/npinter-matched/reports/paired-auroc-v1.json) | On NPInter-matched with RNA held out, adding cross-attention before recurrence changed AUROC by −0.0173 [−0.0281, −0.0066] over 922 groups. Other holdouts lack complete seed coverage. |
| [GTEx and ROBIN](../../run-records.md) | GTEx model comparisons had uneven seed coverage. On ROBIN with RNA held out, Interleaved Mamba averaged 0.736 average precision for binding hits versus 0.737 for the training-label baseline. The continuous microarray Z-score is a separate outcome. |
| [DAVIS and KIBA](../../../Code/stage4/partner_tasks.ipynb) | Drug affinity uses Spearman. No verified complete paired comparison for these two datasets was located in the reports reviewed here. Exclude from mechanism counts. |

## Validation evidence for Mina’s proposal

| Evaluation | What the evidence supports | What remains open |
|---|---|---|
| [E. coli Stage 0](../../../Code/stage4/results/selective/ecoli-protein/P1/anchor-controls/paired-validation.json), 728 groups, three seeds | Out-of-fold selective correction gained 1.88 accuracy points [0.46, 3.34] over frozen ESM-2 8M. Versus global correction it gained 1.24 [−0.18, 2.61], versus separately trained shuffled inputs 0.14 [−1.24, 1.51] and versus dense correction 1.33 [−0.09, 2.70]. | The mean missed 2.5 points. The [fixed-weight replay](../../../Code/stage4/results/selective/ecoli-protein/P1/anchor-controls/routing-replay.json) supports input identity more clearly than position order after encoding. Contextual embeddings can retain position information. |
| [RPI2241 protein held out](../../run-records.md#2026-12-27-exploratory-rpi2241-validation-results-with-protein-held-out-task-63), 712 validation pairs, three seeds | Separate residual networks scored 0.9034 AUROC, normalized pooled concatenation 0.8816 and dense attention 0.8699. Dense minus separate was −0.0335 [−0.0521, −0.0151]. | No decision on learned routing from these three arms. The earlier test comparison and this validation pilot use different examples and models. |
| [RegBN](../../../Code/stage4/results/regbn_diagnostics/1334821_0/seed0-validation.json), 1,662 groups, seed 0 | Subtracting RNA-predicted components from DNA and protein versus unchanged concatenation gave −0.00072 Spearman [−0.00770, +0.00624]. | Below the +0.010 target on this seed. Check other seeds, random subtraction and projection update sensitivity before generalizing. |

## Can we tell which sequences benefit from fusion?

[Task 39 analysis](../../run-records.md#sequence-opportunity-20261229) · [Per-seed results](sequence-opportunity.json) · [Reproduce from saved predictions](../../../Code/stage4/sequence_opportunity.py)

**Disagreement identifies where concatenation tends to help more. It has yet to show a reliable advantage over choosing one model for the task.** These are exploratory test-set diagnostics. The eight substitutions per task reuse the same rows.

Counts below average seeds 0–2 and round to whole test rows. A win means correcting a classification error or moving closer to the observed rank. A loss means the reverse. Ties count neither way. The final column compares both fusion models with the same individual reference.

| Individual reference | Rows | Concatenation wins / losses vs individual | Attention wins / losses vs concatenation | Both improve / only concatenation / only attention |
| --- | ---: | ---: | ---: | ---: |
| E. coli, mRNA-FM | 712 | 90 / 74 | 49 / 88 | 62 / 28 / 32 |
| CoV-Vac, RiNALMo Mega | 400 | 188 / 202 | 209 / 181 | 138 / 50 / 71 |
| Fungal expression, mRNA-FM | 430 | 198 / 221 | 209 / 207 | 138 / 59 / 61 |
| Grouped stability, mRNA-FM | 3,496 | 1,742 / 1,746 | 1,735 / 1,756 | 1,073 / 668 / 638 |
| Human half-life, RNA-FM | 1,933 | 1,015 / 914 | 973 / 954 | 815 / 200 / 217 |

On E. coli, NT v2 100M or ESM-2 8M correctly classified 149 of the roughly 297 mRNA-FM errors per seed. On 62 rows this happened at every seed. On human half-life, ESM-2 8M alone ranked 739 transcripts closer than RNA-FM at every seed. With the coding-region indicator included in concatenation, attention beat both individual models and concatenation on 138 transcripts at every seed. Concatenation uniquely won on 98. These counts use the answers to identify winners.

**What was observable?** Disagreement meant different predicted classes or an above-median spread between individual predictions ranked within the test cohort. On human half-life, plain concatenation reduced mean absolute rank error by 3.69 percentile points at high disagreement and increased it by 0.45 at low disagreement. The difference was 4.14 points (conditional 95% group interval 2.80–5.55). Attention over concatenation showed no clear analogous pattern (−1.12 to +0.41). Across the 32 substitutions, concatenation helped more at high disagreement in 30. Length and GC content showed mixed directions. CoV-Vac had no above-median length group.

**Could we use that information?** Switching from the individual reference to concatenation at high disagreement beat the highest mean test score of the three fixed options in 7/32 configurations. Only E. coli with ProtBERT (+0.66 accuracy points) and supplied-split stability with mRNA-FM (+0.0014 Spearman) improved at all three seeds. Switching from concatenation to attention instead won in 0/32. On half-life the first rule reached 0.5838 Spearman versus 0.5890 for plain concatenation. These comparisons switch raw outputs, so differences in prediction scale can affect rankings. The best fixed test score is a hindsight benchmark. Neither rule is a trained router.

## Proposed architecture for discussion

The [human mRNA half-life design](../../planning/half-life-routing.md) tests the selection principle first with existing prediction models. It compares expected improvement, winner classification and continuous weighting before introducing a new block mechanism.

**Can a model learn when to retain a strong prediction, when to add whole-sequence information and when a region-specific correction earns its cost?** This is a proposed extension to [Mina’s Sections 1 and 8](../../planning/Selective_Residual_Block_Cross_Attention_v10.docx). No performance or novelty claim follows from this table.

1. **Select a reference for each task and split.** Compare each individual predictor, plain and normalized concatenation and independent residual networks using inner training folds. Include one additional encoder at a time before combining all streams. For paired inputs, group folds by the partner that will be unseen.
2. **Preserve the fitted reference.** Train corrections from group-wise out-of-fold predictions. Give the model three choices per example — keep the reference exactly, add a global correction from pooled embeddings, or add a correction from Mina’s selected blocks. Use class logits for classification and the scalar prediction for regression. A zero correction reproduces the reference on that example. A learned choice can still hurt.
3. **Test whether choosing is useful.** Compare with the best fixed choice selected on validation, a constant weighted average, random routing at matched usage, and a capacity-matched independent model. Keep the readout, information access and tuning budgets comparable. Report paired gains, per-seed variation, route frequencies, changed errors and costs. Claim computational savings only if unused work is actually skipped.
4. **Separate task adaptation from sequence adaptation.** First fit one choice per task. Only a gain over that strategy supports per-example selection. Shared design across independently trained tasks does not establish transfer of learned weights. Demonstrating transfer requires reserved tasks. Since these results informed the design, use untouched data for confirmation.

**Proposed follow-ups.** Task 62 could test grouped stability separately despite the missed E. coli criterion. Task 64 still requires D to gain at least 0.030 validation AUROC over A1, E, A2 and S with positive lower paired bounds for each. For task 65, propose human half-life as primary and human translation efficiency as a second target regardless of the first outcome. Compare uniform, annotated and randomized boundaries at comparable cost against the strongest simple reference. Check annotation coverage and define a separate translation-efficiency criterion before fitting. The +0.010 Spearman rule with a positive lower bound belongs to half-life only. These are proposed exceptions, not completed experiments.

**Prior work to distinguish.** [MFAS, MoVA and I²MoE](../../sources.md#adaptive-fusion-and-expert-selection) already cover architecture search, context-dependent expert selection and combining different interaction experts. The proposed research question is whether choosing the extent of interaction improves prediction beyond the best fixed option under matched biological holdouts.

## Individual encoder substitutions

Each row replaces one member of the BioLangFusion set. The reference maximized seed 0 validation performance within that configuration. “Codon mean” identifies RNA embeddings averaged within each codon. MIL denotes multiple-instance learning. The linked reports contain all three training seeds and paired test intervals. A reference selected within a configuration can be weaker than another available individual encoder.

### [CoV-Vac](../../../Code/stage4/results/newton_h100_seeds012/local_analyses/paired-report-v1/cov_vac_degradation__9712c98ff132634254ff.json) · 400 groups · Spearman

| Replacement | Individual reference | Concatenation − individual | MIL − individual | Cross-attention − individual | Cross-attention − concatenation |
| --- | --- | --- | --- | --- | --- |
| NT 500M human-ref | RNA-FM | −0.0910 [−0.1250, −0.0567] | −0.1324 [−0.1780, −0.0884] | −0.0223 [−0.0515, +0.0092] | +0.0688 [+0.0453, +0.0939] |
| HyenaDNA | RNA-FM | −0.0025 [−0.0204, +0.0172] | −0.0348 [−0.0601, −0.0102] | +0.0198 [−0.0002, +0.0403] | +0.0223 [+0.0083, +0.0377] |
| RiNALMo Mega (150M) | RiNALMo Mega (150M) | −0.0041 [−0.0225, +0.0148] | −0.0161 [−0.0329, +0.0018] | +0.0273 [+0.0094, +0.0457] | +0.0314 [+0.0151, +0.0481] |
| mRNA-FM | mRNA-FM | −0.0504 [−0.0822, −0.0177] | −0.0530 [−0.0843, −0.0208] | +0.0136 [−0.0113, +0.0395] | +0.0640 [+0.0386, +0.0931] |
| CaLM | CaLM | −0.0328 [−0.0569, −0.0089] | −0.0615 [−0.0910, −0.0343] | −0.0057 [−0.0246, +0.0137] | +0.0271 [+0.0081, +0.0470] |
| ESM-2 35M | RNA-FM | −0.0379 [−0.0646, −0.0111] | −0.0571 [−0.0923, −0.0218] | −0.0063 [−0.0306, +0.0179] | +0.0316 [+0.0148, +0.0488] |
| ESM-2 150M | RNA-FM | −0.0315 [−0.0577, −0.0062] | −0.0575 [−0.0936, −0.0228] | −0.0021 [−0.0261, +0.0242] | +0.0294 [+0.0081, +0.0517] |
| ProtBERT | RNA-FM | −0.0484 [−0.0780, −0.0188] | −0.0523 [−0.0865, −0.0179] | +0.0016 [−0.0243, +0.0278] | +0.0500 [+0.0253, +0.0771] |

### [E. coli](../../../Code/stage4/results/newton_h100_seeds012/local_analyses/paired-report-v1/ecoli_proteins__cf51865eb2ed56b6b4e8.json) · 712 groups · accuracy percentage points

| Replacement | Individual reference | Concatenation − individual | MIL − individual | Cross-attention − individual | Cross-attention − concatenation |
| --- | --- | --- | --- | --- | --- |
| NT 500M human-ref | ESM-2 8M | +5.76 [+2.95, +8.57] | +3.00 [+0.51, +5.66] | +2.29 [−0.42, +5.01] | −3.46 [−5.29, −1.45] |
| HyenaDNA | ESM-2 8M | +6.13 [+3.32, +9.04] | +1.45 [−0.28, +3.23] | +2.95 [+0.61, +5.29] | −3.18 [−5.48, −1.03] |
| RiNALMo Mega (150M) | RiNALMo Mega (150M) (codon mean) | +3.79 [+1.64, +5.95] | +2.76 [+0.28, +5.15] | +0.05 [−2.90, +2.95] | −3.75 [−5.76, −1.73] |
| mRNA-FM | mRNA-FM | +2.29 [−0.37, +5.20] | −3.75 [−6.93, −0.56] | −3.28 [−6.55, −0.05] | −5.57 [−7.77, −3.37] |
| CaLM | CaLM | +0.80 [−1.40, +2.90] | +0.75 [−1.40, +2.90] | −1.26 [−3.84, +1.26] | −2.06 [−3.93, −0.23] |
| ESM-2 35M | ESM-2 35M | +4.07 [+1.64, +6.55] | +1.97 [+0.42, +3.42] | +0.66 [−2.11, +3.32] | −3.42 [−6.04, −0.70] |
| ESM-2 150M | ESM-2 150M | +2.48 [+0.19, +4.92] | +1.31 [−0.42, +3.09] | −1.40 [−3.70, +1.08] | −3.89 [−6.32, −1.36] |
| ProtBERT | ProtBERT | +1.64 [−1.50, +4.68] | +3.46 [+0.56, +6.27] | −0.09 [−2.62, +2.48] | −1.73 [−4.03, +0.75] |

### [Fungal expression](../../../Code/stage4/results/newton_h100_seeds012/local_analyses/paired-report-v1/fungal_expression__5dc1468060a1377f0d98.json) · 430 groups · Spearman

| Replacement | Individual reference | Concatenation − individual | MIL − individual | Cross-attention − individual | Cross-attention − concatenation |
| --- | --- | --- | --- | --- | --- |
| NT 500M human-ref | RNA-FM (codon mean) | +0.0127 [−0.0181, +0.0431] | +0.0075 [−0.0277, +0.0421] | +0.0315 [+0.0008, +0.0643] | +0.0188 [+0.0028, +0.0359] |
| HyenaDNA | RNA-FM (codon mean) | +0.0068 [−0.0287, +0.0429] | −0.0096 [−0.0529, +0.0343] | +0.0136 [−0.0236, +0.0495] | +0.0068 [−0.0093, +0.0225] |
| RiNALMo Mega (150M) | RiNALMo Mega (150M) | +0.0035 [−0.0155, +0.0215] | −0.0075 [−0.0263, +0.0101] | −0.0032 [−0.0216, +0.0151] | −0.0068 [−0.0162, +0.0026] |
| mRNA-FM | mRNA-FM | +0.0004 [−0.0156, +0.0162] | −0.0186 [−0.0315, −0.0066] | −0.0014 [−0.0182, +0.0155] | −0.0018 [−0.0105, +0.0071] |
| CaLM | CaLM | −0.0048 [−0.0127, +0.0034] | −0.0012 [−0.0069, +0.0047] | +0.0025 [−0.0091, +0.0125] | +0.0072 [−0.0030, +0.0167] |
| ESM-2 35M | NT v2 100M | −0.0168 [−0.0516, +0.0172] | −0.0306 [−0.0696, +0.0056] | −0.0010 [−0.0357, +0.0323] | +0.0159 [−0.0022, +0.0358] |
| ESM-2 150M | NT v2 100M | −0.0222 [−0.0569, +0.0119] | −0.0378 [−0.0787, +0.0025] | +0.0127 [−0.0239, +0.0487] | +0.0349 [+0.0173, +0.0524] |
| ProtBERT | ProtBERT | +0.0558 [+0.0330, +0.0807] | +0.0517 [+0.0219, +0.0825] | +0.0717 [+0.0492, +0.0969] | +0.0160 [−0.0045, +0.0360] |

### [mRNA stability](../../../Code/stage4/results/newton_h100_seeds012/local_analyses/paired-report-v1/mrna_stability__c807a6c54eea0633a6e2.json) · 3,021 groups · Spearman

| Replacement | Individual reference | Concatenation − individual | MIL − individual | Cross-attention − individual | Cross-attention − concatenation |
| --- | --- | --- | --- | --- | --- |
| NT 500M human-ref | RNA-FM | +0.0019 [−0.0080, +0.0122] | +0.0018 [−0.0094, +0.0132] | −0.0069 [−0.0170, +0.0039] | −0.0088 [−0.0152, −0.0025] |
| HyenaDNA | RNA-FM | +0.0046 [−0.0062, +0.0149] | −0.0089 [−0.0219, +0.0046] | +0.0002 [−0.0111, +0.0111] | −0.0045 [−0.0109, +0.0015] |
| RiNALMo Mega (150M) | RiNALMo Mega (150M) (codon mean) | −0.0015 [−0.0082, +0.0056] | +0.0010 [−0.0056, +0.0076] | −0.0099 [−0.0177, −0.0020] | −0.0085 [−0.0158, −0.0014] |
| mRNA-FM | mRNA-FM | +0.0014 [−0.0031, +0.0062] | −0.0011 [−0.0051, +0.0032] | −0.0065 [−0.0135, +0.0009] | −0.0079 [−0.0135, −0.0026] |
| CaLM | CaLM | +0.0010 [−0.0045, +0.0067] | −0.0030 [−0.0083, +0.0023] | −0.0150 [−0.0224, −0.0075] | −0.0160 [−0.0223, −0.0097] |
| ESM-2 35M | RNA-FM | +0.0041 [−0.0066, +0.0149] | −0.0003 [−0.0124, +0.0115] | −0.0002 [−0.0110, +0.0108] | −0.0042 [−0.0111, +0.0021] |
| ESM-2 150M | RNA-FM | +0.0061 [−0.0042, +0.0172] | −0.0035 [−0.0158, +0.0090] | +0.0034 [−0.0076, +0.0145] | −0.0027 [−0.0096, +0.0042] |
| ProtBERT | ProtBERT | +0.0167 [+0.0052, +0.0278] | +0.0095 [−0.0019, +0.0211] | +0.0143 [+0.0031, +0.0255] | −0.0023 [−0.0106, +0.0062] |
