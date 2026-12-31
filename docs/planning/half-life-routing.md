# Choosing a fusion method for each human mRNA transcript

**Design proposal for discussion.** Can disagreement between RNA-FM and ESM-2 8M help us predict when a transcript benefits from fusion? Does cross-attention add value once the model can choose between RNA alone and concatenation?

This proposal builds on [Gantt and Details](Research_Project_Plan_Gantt.xlsx) tasks 42 (human half-life) and 39 (supported claims). It is a separate investigation from task 65, which holds the architecture fixed while varying block boundaries. No router has been fitted.

## Evidence behind the design

On the [matched human half-life test set](../manuscript/icml2027/EVIDENCE.md#can-we-tell-which-sequences-benefit-from-fusion), adding protein by plain concatenation reduced mean absolute rank error by 3.69 percentile points for high-disagreement transcripts and increased it by 0.45 for low-disagreement transcripts. Switching at the median disagreement reached 0.5838 Spearman versus 0.5890 for always using plain concatenation. The difference in attention benefit between disagreement groups was inconclusive.

The [saved predictions](../manuscript/icml2027/sequence-opportunity.json) give the strongest fixed reference here to concatenation with a coding-region indicator (0.5922 Spearman). Coding-region attention averaged 0.5829, yet ranked 138 of 1,933 transcripts closer to the observed target than either individual model and that concatenation model at all three seeds. These counts require the true labels. Predicting those gains in advance is the open question.

## Prediction paths

Reuse the [existing prediction models](../../Code/shared_code/fusion/region_training.py) and freeze their fitted parameters while training each router. All three routers see the same input features.

```text
Full transcript → frozen RNA-FM   → RNA TextCNN     → RNA prediction
Protein         → frozen ESM-2 8M → protein TextCNN → protein prediction
                                                          │
              Both predictions → training percentiles and disagreement
                                           │
                                         Router
                                           │
                      Choose one path or weight all three
                 ┌─────────────────────────┼────────────────────────┐
                 R                         C                        A
          RNA prediction         RNA + protein with         CDS-restricted gated
          kept unchanged         coding-region indicator    cross-attention with
                                 → TextCNN                  an RNA skip path
                                                            → TextCNN
```

The protein-only prediction informs routing. It is also a baseline. The coding sequence (CDS) identifies where protein information is available. C uses aligned features at RNA nucleotide positions. A uses the existing attention model from Step 6, not the later selective block architecture. Both individual predictions are required even when R is selected.

For each transcript, map each prediction to its percentile among training-derived predictions from that model. Supply RNA percentile, protein percentile and their absolute difference. Retain both percentiles so the router can distinguish which predictor ranks the transcript higher. Freeze the percentile maps before evaluation. A new transcript must be predictable on its own.

## Which biological features should the router receive?

**Start with the three prediction features. Test a five-input version that adds the 3′ untranslated region (UTR) fraction and its GC content.** Keep the prediction-only router as the reference. The biological inputs are candidates for validation. No measured router gain is available yet.

### What changed at similar levels of disagreement?

The [retrospective analysis](../../Code/stage4/half_life_features.py) matched 1,933 transcripts in 1,369 groups across seeds 0–2. Within each fifth of RNA–protein disagreement, compare the highest and lowest quarters of each feature. Average those differences equally across fifths and seeds. Positive values mean that the higher-feature transcripts benefited more from switching models. Units are **percentile points of absolute rank error avoided**, distinct from a change in Spearman correlation.

| Feature | Concatenation over RNA alone | Attention over concatenation |
| --- | ---: | ---: |
| Transcript length | +1.10 | −0.59 |
| Coding fraction | +0.07 | +1.00 |
| 5′ UTR fraction | −0.25 | +0.15 |
| 3′ UTR fraction | −0.39 | −1.31 |
| 5′ UTR GC | −0.31 | +0.72 |
| Coding-region GC | −1.69 | +0.33 |
| 3′ UTR GC | −1.06 | +1.21 |
| GC at third codon positions (GC3) | −1.83 | +0.10 |

The [per-seed results and intervals](../manuscript/icml2027/half-life-features.json) use concatenation with the coding-region indicator. For attention versus concatenation, the 3′ UTR fraction contrast was −1.94, −1.30 and −0.70 across seeds. The GC contrast was +1.58, +0.93 and +1.13. Both directions persisted when grouping by both individual prediction percentiles and when measuring squared error. The features were only weakly correlated (Spearman −0.10). Neither result identifies a regulatory mechanism.

The separate 95% intervals were [−2.49, −0.09] and [+0.06, +2.31]. After accounting for all 16 primary contrasts, the simultaneous intervals widened to [−3.10, +0.47] and [−0.52, +2.94]. **All 16 simultaneous intervals include zero.** These test-set observations motivate comparisons, not routing thresholds. See the [analysis record](../run-records.md#half-life-routing-features-20261229) for assumptions and sensitivity checks.

### Feature comparisons for the first notebook

| Comparison | Purpose |
| --- | --- |
| Three prediction inputs versus those inputs plus both 3′ UTR features | Primary biological feature comparison. Keep the folds, pathways, training budget and router objective fixed. |
| Add each 3′ UTR feature separately | Determine whether either contributes beyond the other. |
| Add GC3 alone to the three prediction inputs | Secondary check for RNA versus concatenation. Its contrast was −1.83 [−3.64, +0.05] before adjustment. Coding-region GC tracked GC3 closely (Spearman 0.93). |
| Replace 3′ UTR fraction with coding fraction | Check whether the result depends on which side of the coding boundary we describe. These fractions correlated at −0.93. |
| Permute the two biological inputs together within disagreement bands, within each partition | Check whether matching the biological features to the transcript matters at the same input width. |

Calculate 3′ UTR fraction as the number of nucleotides after the annotated CDS divided by transcript length. Calculate regional GC as the fraction of those nucleotides that are G or C. Use the [shared coding coordinates](../../Code/shared_code/fusion/region_inputs.py). Two test transcripts lacked a 3′ UTR and were excluded only from its GC analysis. For routing, keep those rows and substitute the training-fold median regional GC when the fraction is zero. GC3 uses every third nucleotide of translated codons, excluding any terminal stop. Keep total length, 5′ UTR features and additional codon statistics out of the initial input set.

Judge the five-input router against the three-input router by paired validation Spearman. Report whether the gain survives removing attention, and compare both with fixed C. If the extra inputs do not improve scores consistently, retain the simpler model. Keep a separate control that gives the biological features directly to a prediction head before attributing a gain to routing. The +0.010 proposal below applies to the fixed-path comparison only.

## Three ways to train the router

Use the same illustrative transcript throughout. Its standardized target is 0.50. The protein-only score is 0.21. Suppose the RNA and protein scores map to 0.85 and 0.47, giving a disagreement of 0.38. These are teaching values, separate from the measured results above.

| Path | Prediction | Squared error | Reduction in error relative to R |
| --- | ---: | ---: | ---: |
| R | 0.80 | 0.0900 | 0 |
| C | 0.55 | 0.0025 | 0.0875 |
| A | 0.52 | 0.0004 | 0.0896 |

### Expected improvement — primary proposal

Train a small network with two outputs to predict the reductions in squared error for C and A relative to R. Minimize the mean squared difference between predicted and observed reductions. At inference choose the largest of zero and the two estimated reductions. Keep R if neither exceeds zero. Prefer C on an exact positive tie.

The targets preserve the small 0.0021 advantage of A over C. The router can learn how much a wrong choice costs. Large errors can dominate training, and reducing squared error need not improve Spearman. Include a sensitivity analysis using reductions in absolute percentile error, with predicted and measured values mapped through their respective training distributions.

### Winner classification — hard selection control

Label each training transcript with the path that has the smallest squared error. Train a three-class classifier with cross-entropy and select the most probable winner. Break ties in R, C, A order. The example receives label A. This directly tests whether winner identity is predictable. Close wins and decisive wins receive the same label.

### Continuous weighting — ensemble control

Convert three network outputs to nonnegative weights summing to one with softmax. Minimize the squared error of the weighted prediction. Weights of 0.10, 0.30 and 0.60 give 0.557 and squared error 0.003249. This permits error cancellation when models fall on opposite sides of the target. Ordinary softmax gives no guaranteed exact fallback. Weights describe a combination and do not identify the best pathway. Compare against a single set of learned weights shared by every transcript.

## Training and evaluation

1. Preserve the [matched split](../../Code/stage4/results/region_aware_half_life_matched/rnahl-human/preparation.json) with 9,023 training, 1,932 validation and 1,933 test transcripts. Keep homology groups together. The saved test predictions informed this design and cannot supply router training labels.
2. Divide training groups into five folds. For each fold fit R, protein alone, C and A on the other groups, with early stopping internal to those groups. Save predictions for the excluded fold. This costs 20 base fits per seed before final fitting. Reuse verified frozen embeddings. All routers share these predictions.
3. Keep predictions in the same target units. Undo any fold-specific target scaling before combining outputs. Build percentile maps from out-of-fold training predictions, excluding each row's group when generating its training features. At inference use the full training maps. Check for shifts after refitting the predictors.
4. Start with one hidden layer of 16 units and the same tuning budget per router. Compare absolute disagreement alone, both percentiles alone and all three inputs. The difference is computable from the percentiles, so this ablation tests the value of providing it explicitly. Use training labels only to construct losses. Select settings by validation Spearman.
5. Fit or verify compatible training-only base models for evaluation. Use seeds 0–2, report per-seed scores, paired differences, standard deviation and range. Resample complete homology groups jointly across models and seeds for paired 95% intervals, recomputing Spearman each draw. Report route frequencies, changes in rank error, inference time and peak memory. Count savings only when execution skips a path.

## What would justify a more complex architecture?

| Decision | Comparison | Interpretation |
| --- | --- | --- |
| Does routing help? | Expected improvement versus the validation-selected fixed path and separately versus C | A useful router should improve on a strong fixed model. |
| Does attention earn its place? | Three-path router versus a separately trained R/C router | A gain supports adding the attention path. Otherwise retain the simpler design. |
| Does the input matter? | Compare with random assignment at matched route frequencies, constant weights and a linear combination of all predictions | Separate useful selection from averaging and extra prediction access. |
| Does the objective matter? | Expected improvement versus winner classification and continuous weighting | Evaluate final Spearman and route costs. A blend winning supports ensembling, without establishing discrete selection. |

**Proposed decision rule for review.** For the primary comparison with the validation-selected fixed path, consider a gain of at least 0.010 Spearman and a positive lower paired 95% bound. This borrows a planning threshold from other half-life work. It has no established biological interpretation. Agree on the threshold and an independent evaluation cohort before confirmation. Treat the remaining comparisons as exploratory and disclose all three seeds. If no untouched cohort is available, limit the claim to exploratory evidence.
