# Selective correction and RegBN

This local implementation follows Mina's December 18 revision of *Selective Residual Block Cross-Attention* (v10), her two Python files and [Gantt and Details tasks 60–66](../../../docs/planning/Research_Project_Plan_Gantt.xlsx). The cases below remain proposals for review. Nothing here submits a job automatically.

| Notebook | Case | Comparisons |
| --- | --- | --- |
| [Stage 0](../../../Code/stage4/anchored_selective_correction.ipynb) | `ecoli-protein`, then `stability`, then `ecoli-rna` | T0 through T5 |
| [Feature corrections](../../../Code/stage4/selective_block_attention.ipynb) | `rpi-rna` or `rpi-protein`, then the other holdout and `ecoli-rna` | A1, A2, B before D, E, S. A0 is the raw baseline and C requires aligned coding blocks. |
| [Partitions](../../../Code/shared_code/fusion/selective/blocks.py) | D on human half-life, translation efficiency or GTEx for P2 or P3. P4 also supports RPI2241 and E. coli. | P1 versus one distinct policy, then randomized boundaries |
| [RegBN](../../../Code/stage4/regbn.ipynb) | `stability` and `ecoli-rna`, then RPI2241 | R0 through R3 independently of routing |

## Local preparation

Prepare two fresh folders from the repository root. Only RegBN needs [the pinned authors' implementation](https://github.com/mogvision/regbn/tree/38db2fa7abb8269f64b0001a087a334e05f7de0f). Its package includes the source and notices for offline use. The legacy adapter checks both Python files when selected.

```powershell
python -B execution/arcc/selective_correction/prepare.py "../ARCC Selective Correction Newton" --workspace selective-correction --central
python -B execution/arcc/selective_correction/prepare.py "../ARCC RegBN Newton" --workspace regbn --regbn "<RegBN checkout>" --central
```

Upload in binary mode under `~/multi-modal-fusion/`. Selective correction uses `execution/selective-correction/` and writes to `results/selective-correction/`. RegBN uses `execution/regbn/` and writes to `results/regbn/`. Keep each package's `workspace.txt` and `SHA256SUMS` at its root. Omit `--central` only for standalone packages.

For packages prepared with `--central`, preview inputs with `python3 -B newton_layout.py` from the package root. From either package root, `sbatch execution/arcc/selective_correction/check_inputs.sbatch` checks the coding and RPI2241 inputs and builds the requested models without fitting. Check `logs/` under the corresponding results directory. The checks cover uniform blocks and the default flattened RegBN grids. They do not run the solver or measure training memory. Transcript regions, motif boundaries and custom grids require separate checks.

For individual selective correction cases on an allocated GPU, use the existing biofusion-arcc environment. The supplied `pilot.sbatch` takes the same case and arguments as the runner. Its default action checks inputs. It uses the array task ID as the seed, defaulting to 0. Supply only seeds 0, 1 and 2. No array or follow-up starts on its own.

```bash
sha256sum --check --quiet SHA256SUMS
python -B execution/arcc/selective_correction/run.py ecoli-protein \
  --action check --arms T0 T1 T2 T3 T4 T5
```

Use the parent of the benchmark folders for coding tasks and the parent of the RPI2241 entity folder for pair tasks. The reader verifies ordered inputs and coding shard hashes. It checks the RPI2241 table, split indices, exact partner isolation, encoder metadata and entity ordering, then records file hashes. The input record also reports nearest training sequence Jaccard similarity over RNA 6-mers or protein 3-mers. This screen can flag related inputs but does not establish homology.

## Benchmark flattened RegBN on Newton

For [task 66](../../../docs/planning/Research_Project_Plan_Gantt.xlsx), prepare the RegBN package above. An existing package's verified `third_party/regbn` directory can also supply the pinned files through `--regbn`. From the uploaded RegBN root, the separate [benchmark launcher](benchmark_regbn.sbatch) requests one H100 for up to one hour. It verifies the package and selects the coding cache. Set `ARCC_CACHE_ROOT` explicitly if two distinct caches exist.

The [benchmark](benchmark_regbn.py) uses seed 0 and the first 12 training batches of 32 for R2 and R3 on E. coli and grouped stability. Each comparison starts a fresh process. The first batch builds the conditioning basis. Later batches include loading, both projections, prediction, backpropagation and the Adam update. GPU synchronization brackets each measurement. A separate inference pass uses the last training batch. The final host copy measures the best-weight copy without writing a checkpoint. No validation or test predictions, fit records or weights are saved.

Each process writes `benchmark-<job>-<case>-<arm>.jsonl` under `results/regbn/logs/` on Newton or `outputs/logs/` in a standalone package. Check all four summaries, batch times, active coefficient rows and fallback counts. Peak allocated and reserved memory refer to PyTorch. Available device memory is a snapshot after each phase. The last four batches give a short timing sample. They cannot establish full-epoch runtime, checkpoint I/O cost or the maximum history workload. A failed job can leave partial logs.

## Run the checked RegBN panel

From the central RegBN package, the [fit launcher](regbn_fit.sbatch) takes one case (`ecoli-rna` or `stability`) and the Slurm array index selects the seed. Submit seed 0 first for each case. Give its own seeds 1–2 an `afterok` dependency on that array and use `--kill-on-invalid-dep=yes`. A failure in one case leaves the other independent. Each seed fits R0–R3 in order using the flattened Section 9 equations and saves validation predictions only.

The [computational checks](regbn_checks.py) require matching inputs, settings, weights and validation rows, finite predictions and losses, a reproducible validation score and a complete training history. Every R2 and R3 batch must have verified DNA and protein penalties with no fallback. The team’s automatic limits are 90% of device memory for peak PyTorch allocation and 151.2 hours for seed 0 (90% of seven days). The time check covers elapsed panel time for the current attempt and accumulated training and validation time across epochs. It cannot predict how many epochs a different seed will need. Predictive improvement is never a condition for continuing.

Each child rechecks the seed 0 files against `checks.json` before training. After interruption, resubmit the same case and seed with the same package. Completed arms are verified and reused. An unfinished arm restores its last complete epoch from `.working-R*/` and repeats any partial epoch. Only after publication are redundant working files removed. If a parent fails, its dependent jobs need new dependencies on a successful retry. Inspect the logs before resubmission.

## Fit and evaluate separately

After review, `--action fit` trains only the listed arms, selecting weights on validation. Fit T0 first for T2–T5 and D first for E. Each seed reuses its own reference. To resume an interrupted arm, list only that arm and add `--resume` with identical settings. Recovery checks source, inputs, arm, reference hashes and device type. Keep the last checkpoint, logs, JSON, weights and package checksums together. A completed fit cannot be overwritten.

Use `--action test` only after selection. It reloads the saved weights and validation offset. Test records have a separate suffix. Each output folder below contains `<case>/<policy>/seed<seed>/`.

| Workspace | Output folder | Comparison |
| --- | --- | --- |
| selective-correction | `../../results/selective-correction/stage0/` | T0–T5 |
| selective-correction | `../../results/selective-correction/selective-attention/` | Coding and partner feature corrections using P1 |
| selective-correction | `../../results/selective-correction/partitioning/` | Transcript studies and alternative partitions. Pass `--out ../../results/selective-correction/partitioning` for their matched coding or partner P1 control. |
| regbn | `../../results/regbn/regbn/` | R0–R3 |

The upload manifest covers every packaged file. Fit compatibility checks cover the runner and shared Python code except the [notebook display helper](../../../Code/shared_code/notebook.py). Keep earlier packages for their own weights and checkpoints because the fingerprint changed.

Return JSON files preserving case, policy and seed folders. Set the notebook results root to the downloaded study folder. Keep different settings in separate folders with `--out`. The checkout and older combined packages retain `outputs/selective/`. The notebooks default to validation and check row order, labels, groups and scores.

Before test scoring, fix the primary RPI2241 holdout, meaningful gain, E. coli non-inferiority margin, and RegBN primary case, conditioning encoder and minimum effect. The [report](../../../Code/shared_code/fusion/selective/report.py) takes `minimum` and `margin` in score units. Accuracy uses fractions. The proposed Holm family is D versus A1 and E. Include S if claiming superiority to summary conditioning. The analysis uses paired group draws with fixed seeds and suppresses intervals below the project's provisional 20-group threshold.

## Check selective block attention before training

For [Gantt and Details task 63](../../../docs/planning/Research_Project_Plan_Gantt.xlsx), the input check constructs models. The separate [D check](check_attention.py) runs forward and backward passes on training rows only. In the prepared selective-correction workspace, the optional launcher is `execution/arcc/selective_correction/check_attention.sbatch` with one explicit argument, `rpi-rna` or `rpi-protein`. It writes only to the job logs. No optimizer step, fit, checkpoint, validation or test scoring occurs.

- On two training pairs, forced NULL and all-NULL routing must exactly reproduce the same head on normalized embeddings. A temporary offset forces active routes for repeated inference and a check with three extra masked positions. The offset is restored afterward.
- Replay seed 0's first shuffled batch of 32 pairs with microbatches of 1, 2, 4 and 8. Each size uses one warm-up and three timed repetitions. Require identical sampled routes, finite nonzero gradient norms for the router, attention and head, and matching logits and gradients relative to size 1 (relative tolerance 0.0001, absolute tolerance 0.00001). The same tolerances apply to padded logits.
- Inspect `attention-check-<job ID>.out` for the final `PASS D`, median forward/backward time including data access, pairs per second and peak allocated and reserved GPU bytes. A failed size stops the check. These measurements cover one batch, not an epoch or a recovered fit. Production D keeps microbatch 1.

Mina’s §4 specifies binary cross-entropy with logits. The project weights positive RPI2241 labels by the training count of negatives divided by positives for all arms. D retains the selected epoch’s validation margins and NULL probabilities. The runner independently reconstructs the expected NULL rate and cutoff before saving the validation JSON. Older records without those arrays cannot establish full verification.

## Choices to check before training

- **Coding inputs.** NT v2 100M tokens contribute by nucleotide overlap. RNA-FM averages three bases per codon. mRNA-FM already supplies a codon vector. ESM-2 8M provides one residue vector. Non-affine LayerNorm precedes the matched normalized comparisons. The earlier Table 49 head also projected DNA and used a final learned map, so its scores cannot substitute for T1 or A1.
- **Stage 0.** The protein control uses RNA-FM as its RNA partner. Strong RNA cases use mRNA-FM. E. coli uses the repository's three-class logits, cross-entropy and accuracy. Stability uses grouped splits, squared error and Spearman correlation. A newly fitted T0 is frozen and cached per split. T2 is Mina's supplied global attention corrector. The older Step 2 TextCNN with out-of-fold predictions is a different experiment. T4 defaults to Mina’s position shuffle. See the comparison below. T5 follows the supplied dense average over candidate blocks.
- **Routing.** During training, the NULL logit adds log J, where J counts valid partner blocks. Calibration uses the expected training-rule NULL probability on validation inputs and Mina's validation quantile. The inference offset replaces log J. E uses only D's training route frequencies. D2 averages up to two partners when a query accepts a correction. Dgate separates the probability of interaction from partner choice. These are conditional alternatives. The default attention width is 128, router width 64 and target block length 32. Parameter counts accompany each fit.
- **E. coli.** Section 4 calls this regression. Section 1.2, the three-logit assertion in Mina’s Python and the benchmark labels support classification. Keep cross-entropy and accuracy for comparability pending clarification.

## Full transcripts

For human half-life and translation efficiency on Newton, the existing selective correction package accepts these explicit arguments. They also work with earlier launchers that expect the data under `fusion-mechanisms/`.

```bash
--data "$HOME/multi-modal-fusion/datasets/full-transcripts" \
--cache "$HOME/multi-modal-fusion/embeddings/full-transcripts"
```

Pass `"${transcript_inputs[@]}"` to the launcher for either human transcript case. The cache path is the parent of the dataset folders. Check each dataset separately. The presence of a source table alone does not establish that its embeddings are available.

Use the [feature notebook](../../../Code/stage4/selective_block_attention.ipynb) and the [transcript adapter](../../../Code/shared_code/fusion/selective/transcripts.py). These are proposed extensions of §8. Full RNA and the translated protein have independent positions. Mean and maximum pooling feed one predictor after fusion. No protein is assigned to an untranslated region.

| Case | Source and partition | Prediction and metric |
| --- | --- | --- |
| `rnahl-human` | Human half-life parquet and homology map | Half-life target, Spearman correlation |
| `translation-efficiency-human` | Human translation efficiency parquet and homology map | Translation efficiency, Spearman correlation |
| `gtex-pilot` | Packaged GTEx CSV, retain supplied test membership and draw 5% of training genes for validation with seed 42 | Tissue expression, mean R² across the 30 tissues |

For mRNABench point `--data` at the directory with `<case>.parquet` and `homology_maps/human_homology_map.csv`. The region study groups by homology, uses gene ID for unmapped genes and splits 70/15/15 with seed 42. GTEx requires a complete transcript assembled from the two UTRs and CDS, plus agreement with the supplied translation. The adapter checks group separation and refuses overlapping groups. Check exclusions and group counts before fitting.

Use `--cache` for the parent of the region token directories. Read mode verifies RNA-FM and ESM-2 8M chunks of up to 1,022 bases or residues. Adjacent chunks restore positions, with encoder context limited to each chunk. Pooled arrays and cropped six-base GTEx inputs cannot supply nucleotide boundaries. Missing token caches require a separate, explicitly authorized `--action extract` without arms. Only GTEx source data ships with this package among the new transcript cases.

For Gantt task 65 hold D fixed. P1 uses uniform blocks. On full RNA-FM transcripts, P2 and P3 split RNA at the annotated CDS start and end before subdividing long regions. P2 also restricts internal CDS cuts to complete codons measured from the annotated start. An annotation inside a token is reported as unresolved and the token stays intact. Protein keeps P1. P2 duplicates P1 on the existing coding grid. Use one alternative first. Check the validation block counts, lengths, candidate cost and selected token pairs before interpreting a difference. The reader requires the same target length and training settings across policies. When warranted, add `--randomized` to the biological policy to shuffle lengths within each sequence. A shuffle that changes no training or validation boundaries is rejected. Unequal attention costs remain a limitation.

## Motif scanning

The [local scanner adapter](../../../Code/shared_code/fusion/selective/motifs.py) calls [FIMO 5](https://meme-suite.org/meme/doc/fimo-tutorial.html) once per selected stream. Install the executable separately on the scanning host. No sequences are sent to a service. Use documented MEME-format matrices and fix the library release, taxon, included identifiers, threshold and rationale before looking at scores. No library is selected automatically.

| Stream | Required alphabet | Choice to review |
| --- | --- | --- |
| RNA | ACGU, forward only | RNA-binding preferences such as [CISBP-RNA](https://cisbp-rna.ccbr.utoronto.ca/), restricted to relevant evidence |
| Protein | Standard 20 amino acids | Documented protein position-specific matrices in MEME format. [PROSITE](https://prosite.expasy.org/scanprosite/scanprosite_doc.html) pattern files require a different scanner. |
| DNA | ACGT, both strands where supported | Consider [JASPAR](https://jaspar.elixir.no/) only for a relevant DNA-binding hypothesis. A promoter motif library needs separate justification on a coding region. |

Use `--action annotate` once without arms, with `--annotations <new.json>`, `--motif R=<rna.meme>` and/or `--motif P=<protein.meme>` or `--motif D=<dna.meme>` for available streams. Supply `--provenance` and a prespecified `--threshold` (default 0.0001 per hit). This is a scanner threshold, not evidence that a site binds in vivo. The scanner records hashes of the executable, libraries and ordered visible sequences. It merges overlapping matches, converts one-based inclusive positions to zero-based half-open spans and keeps no-hit rows. It scans only the retained prefix for truncated partners.

Pass the **same annotation file** to P1 and P4 in a separate output directory. P4 moves a uniform cut to the nearest legal token edge if it would split a motif. Unscanned streams retain P1 and coding vectors still span three nucleotides. A comparison that duplicates P1 on training and validation is refused. The annotation file is an input, so retain it alongside the source manifest.

## RegBN

The [notebook](../../../Code/stage4/regbn.ipynb) and RegBN input check select `--mina-regbn`. This mode implements [Mina’s §9.2](../../../docs/planning/Selective_Residual_Block_Cross_Attention_v10.docx) with [RegBN Equations 2–6](https://arxiv.org/pdf/2310.00641#page=5). Training remains a separate action. The command line without this flag retains the earlier released solver. Keep their output folders separate. The method, source digest, grid and checked cohort identify the fit. A saved projection requires the same frozen training inputs in the same order.

### Flattened features and projection history

The [solver](../../../Code/shared_code/fusion/selective/flat_regbn.py) uses 333 codons for the coding tasks and 1,022 content tokens per RPI2241 stream, unless `--grid` specifies other fixed lengths. Right padding enters LayerNorm. Oversized inputs fail. In row notation, normalized conditioning and target matrices are $G,F$. We solve for $B=(GG^\top+\lambda I)^{-1}F$ in the nonzero eigenspace. The projection is $G^\top B$. As in the adapter, the unnormalized input $X$ supplies the subtraction through $(XG^\top)B$. R3 applies the same signed permutations as the earlier control.

Let $H$ contain normalized frozen conditioning rows for the training set. The stored projection is $H^\top C$. Each batch scales all rows of $C$ by $g_t r_t$ and adds $(1-g_t r_t)B$ to the current rows. This is Equation 5 because those rows of $H$ equal $G$. The code computes the mean absolute difference over **all** projection entries in tiles. It skips only exactly zero coefficient rows. Validation and test use the saved coefficients. Checkpoints retain coefficients, moment estimates, update counts and fallback counts. The verified inputs rebuild $H$.

### Differences and verification limits

- **Penalty.** Following §9.2 and [Equations 7–8](https://arxiv.org/pdf/2310.00641#page=5), L-BFGS starts at 1, 100, 1,000 and the median of earlier batch estimates for that stream, including recorded zeros. Distinct starts use learning rate 1, at most 25 iterations and gradient tolerance $10^{-5}$. The scalar search uses double precision on CPU. The eigenvalue cutoff is the largest eigenvalue times the larger input dimension times double precision machine epsilon. Zero numerical rank stops the run.
- **Fallback.** The [authors’ solver](https://github.com/mogvision/regbn/blob/38db2fa7abb8269f64b0001a087a334e05f7de0f/RegBN.py#L402-L425) accepts the lowest error among finite candidates with $0<\lambda<10^8$ only when the error is below 0.5. Otherwise we count a zero penalty and use the unregularized minimum-norm solution. The bounds come from the release. We evaluate all starts against the absolute deviation of the projection’s Frobenius norm from one. The release uses a different error expression and can skip later starts. Accepted estimates can therefore differ. The full penalty history travels with the training checkpoint.
- **History.** The previous map gets the current optimizer learning rate times the moment ratio, with batch-step bias correction, beta values 0.9 and 0.99 and epsilon $10^{-8}$ inside the square root. The paper defines the change as mean absolute error. The released solver instead weights the new estimate with its momentum rule. These methods can produce different results.
- **Storage.** At 333 positions with mRNA-FM, NT v2 100M and ESM-2 8M, two dense FP32 maps require 439.93 GiB. The basis and coefficients require about 7.89 GiB for 3,010 training examples or 44.38 GiB for 16,940. The best coefficients stay on the host during fitting. `--map-limit-mib` limits one temporary difference tile in this mode. It does not bound total memory. Full checkpoints include both current and best coefficients. The exact absolute difference still visits the entire map each update. GPU peak usage, checkpoint I/O and throughput need measurement before a full run.
- **Numerical verification.** L-BFGS searches in units of the mean retained eigenvalue of $GG^\top$. We divide each starting penalty by that mean and multiply the estimate by it before selection. Bisection independently checks the selected penalty on the same spectrum without changing it. Verification requires absolute norm error at most $10^{-5}$ and penalty agreement within relative tolerance $10^{-5}$ or absolute tolerance $10^{-8}$. Benchmark batches record `penalty_checks` by stream. Training history records `regbn_penalty_checks` by epoch, stream and batch. A missing reference penalty indicates no positive root within the accepted bounds.
- **Checks.** [Synthetic tests](../../../tests/test_selective_flat_regbn.py) compare against explicit dense SVD projections for the same equations, including the fallback, repeated rows, R3, prediction gradients, inference and checkpoint recovery. They do not establish equivalence to the authors’ different update or biological performance.

### Optional projection update comparison

For E. coli with `--mina-regbn`, all four arms keep the shuffled order and split the final 34 training rows into 17+17. The result folders are `P1-17-17/` and `P1-17-17-github-update/`. Earlier 32+2 fits and checkpoints remain separate. Revised E. coli runs and checked coding panels reject an unverified projection before the optimizer step.

For other cases with `--mina-regbn`, the default `--regbn-update mina` keeps the §9.2 rule in `P1/`. For the same case and seeds, use `--mina-regbn --regbn-update github --arms R2 R3` to save the comparison in `P1-github-update/`. Use the same flags for test scoring. R0 and R1 have no stored projection.

The [pinned update](https://github.com/mogvision/regbn/blob/38db2fa7abb8269f64b0001a087a334e05f7de0f/RegBN.py#L173-L188) weights the current map using momentum 0.02, uses the epoch for bias correction and adds epsilon after the square root. Both versions keep the same flattened solver. Part 6 compares the two rules within each arm, requiring three seeds and matching source, inputs, settings and evaluation rows.

### Released solver for earlier comparisons

The [adapter](../../../Code/shared_code/fusion/selective/redundancy.py) uses the [released solver](https://github.com/mogvision/regbn/blob/38db2fa7abb8269f64b0001a087a334e05f7de0f/RegBN.py). Set the conditioning encoder once for R0–R3 and keep the same 32 examples per full batch. R0 uses only that stream. R1 joins the unchanged streams. R2 subtracts the component predicted from the conditioning stream separately from each other stream. R3 randomizes both axes of that map with fixed signed permutations, preserving rank and singular values. This choice tests orientation while retaining the learned spectrum. It does not draw an independent map from scratch.

- **Shape.** The default sequence-mean adaptation estimates one shift per example and stream. For the §9 flattened form use `--grid` with a JSON object giving fixed lengths for every stream, for example `'{"R":12,"P":3}'` for a tiny fixture. Right-pad before the estimator’s LayerNorm and remove padding before prediction. Padding affects normalization. Oversize sequences fail without truncation. For a conditioning width of 640 and partner width of 320, both with 1,024 positions, one FP32 map alone would occupy 800 GiB. The 512 MiB default guard covers map storage only. Never silently substitute the mean version.
- **Estimation.** The upstream code normalizes the inputs to estimate the map, then subtracts the unnormalized conditioning input times that map. Training uses the current batch estimate. Evaluation uses the saved estimate without updates. The adapter checks file hashes, adapts device handling, exposes the current estimate for R3 and records zero-regularization fallbacks.
- **Update.** Section 9 writes the coefficient on the previous map as the learning rate times the moment ratio. The release puts its coefficient on the new estimate and uses its own momentum (0.02), with epoch-based bias correction. It starts the penalty search at 10, 100 and 1,000 and later uses multiples of the recent median. The draft starts at 1, 100 and 1,000 plus the median. Both use beta values 0.9 and 0.99 and up to 25 L-BFGS iterations. We follow the release for both shapes. Confirm this choice before drawing conclusions.

## Checking the supplied correction code

The [model](../../../Code/shared_code/fusion/selective/model.py) follows the supplied Stage 0 implementation. T0 is fitted once per seed then frozen. T2 averages whole-stream attention corrections across auxiliary streams. The older out-of-fold correction model is a different reference. T3 averages over all query blocks, including declined blocks. A small random output weight gives a near-zero initial correction. Forcing NULL gives the exact reference.

T4 uses `--shuffle positions` by default, matching the supplied length-seeded permutation of each auxiliary stream. That retains sequence identity. The separate `--shuffle examples` control moves all auxiliary streams together within a split, testing sequence identity. T5 averages all partner corrections per block as in the code. Forcing an active decision while retaining just the best partner would answer a different question.

The [training loop](../../../Code/shared_code/fusion/selective/training.py) records the sampled training rate and the expected rate under the training rule on validation. It uses the latter for calibration. Ties can prevent an exact match. Test scoring reuses the saved threshold. For a positive target rate r and N validation blocks, take the margin at rank ceil(rN), counting from one. A zero target uses the smallest margin minus one. NULL wins ties. With ten distinct margins and a target of 42%, five queries decline correction. The Stage 0 notebook reports the sum of per-example correction norms divided by the sum of reference norms. Section 4 uses dense candidate evaluation during training and only selected partners at inference. The project keeps its own prediction heads and ordered splits.

The [synthetic checks](../../../tests/test_selective_correction.py) run with `python -B tests/test_selective_correction.py`. Set `REGBN_SOURCE` to the pinned checkout to include the solver. The CUDA test needs a visible GPU. These checks do not validate biological effects or Newton walltime.

## What comes from Mina's implementation

The [supplied Python files](../../../Code/shared_code/fusion/selective_routing_reference/PROVENANCE.md) remain unchanged. The [experiment code](../../../Code/shared_code/fusion/selective/) imports the uniform partition, temperature schedule and Section 4 attention projections. It computes the same validation quantile from batched scores.

| Project choice | Why it remains | Limit |
|---|---|---|
| Mask padding and evaluate several query blocks together | Support variable lengths and reduce per-block Python calls | Speed and memory still need measurement. |
| Pass saved anchor predictions to Stage 0 | Keep the reference prediction fixed across corrections | Check the encoder, split and seed before reuse. |
| Use the project's prediction heads and splits | Compare against existing controls, including three-class E. coli accuracy | These choices require separate verification from the routing equations. |
| Keep D2, Dgate and alternative partitions separate | Test additional hypotheses about partner selection and boundaries | Report each by name and compare it with the corresponding control. |

[Reference checks](../../../tests/test_selective_reference.py) compare T3 and D on synthetic examples with matched weights. They compare validation scores, calibrated routes before and after a checkpoint reload, exact ties and gradients under controlled routing noise. The three-class example checks T2 through T5 with a fixed protein prediction, including the T4 position shuffle. They do not establish agreement for every control, dataset or trained model. Rebuild the Newton package before use. Keep previous thresholds and results associated with their source snapshot.
