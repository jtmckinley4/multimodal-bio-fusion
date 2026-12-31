# Stage 4: comparative and explanatory experiments

Stage 4 asks when combining representations improves biological prediction and what accounts for that improvement. [Stage 1](../stage1/README.md) characterizes representations and controls; [Stage 3](../stage3/README.md) establishes reference methods and baselines, including their validation comparisons and repeats. Here we use those references to investigate encoder choices, sequence context and fusion behavior.

The retained prediction experiments use **frozen encoders**: pretrained weights stay fixed while a predictor, and sometimes fusion layers, learns from their outputs. A baseline is the complete prediction setup used as a reference, including its trained head and evaluation. Comparative results and proposed explanatory interventions belong to the same investigation, but an available implementation, an executed result and an unrun proposal remain different evidence.

## How the experiments connect

Three questions organize the investigation:

- **Representation usefulness:** what can a predictor recover from one encoder?
- **Predictive complementarity:** does combining representations improve on the relevant strong single-encoder predictor?
- **Fusion-method value:** does an interaction such as attention improve on a simpler combination of the same inputs?

A stronger replacement can improve a fused model without establishing complementarity. Likewise, successful concatenation does not establish a benefit from attention or gating. A controlled comparison that finds no gain is still useful evidence; each baseline tests a particular claim.

| Investigation | Question and current role |
| --- | --- |
| [Encoder swaps](encoder_swaps.ipynb) | Does replacing one encoder improve the representation, the combination, or the value of a fusion method? Completed Newton three-seed comparisons, with historical results kept separate. |
| [Grouped Stability](grouped_stability.ipynb) | How do the RNA-FM and mRNA-FM encoder combinations compare on test sequences absent from downstream training and validation? The notebook reads 36 Newton fits on the exact-sequence-grouped split and their paired report. |
| [Half-life and translation efficiency](halflife_translation_efficiency.ipynb) | Does extra RNA context help, and does protein add value once that context is available? Existing pooled comparisons and separately enabled matched follow-ups. |
| [Anchor correction, gates and cross-attention](#proposed-tests-of-fusion-explanations) | Mina’s Steps 2–5 test how auxiliary encoders help a predictor. Three-seed gate and cross-attention comparisons are available for CoV-Vac and E. coli. Anchor correction has its own workflow. |
| [Anchored selective correction](anchored_selective_correction.ipynb) | Can a model choose which blocks should correct a frozen prediction? Stage 0 compares global, selective, shuffled and dense corrections. |
| [Selective block attention](selective_block_attention.ipynb) | Does choosing a partner block improve the encoder features? The follow-up compares attention, nonlinear capacity, routing and biological boundaries. |
| [Biological partitioning](biological_partitioning.ipynb) | Do transcript or motif boundaries improve prediction with model D held fixed? Section 8 remains conditional on the architecture comparison. |
| [RegBN](regbn.ipynb) | Does removing information predictable from another encoder improve prediction? This study runs independently of block selection. |
| [Residual feature gates](residual_feature_gates.ipynb) | Do learned activation curves or neighboring codons improve on residual GELU and full-width masked concatenation? The notebook reads saved results by default. |
| [Human mRNA half-life routing](half_life_routing.ipynb) | Can individual predictions and 3′ UTR features tell us when to retain RNA-FM, concatenate or use coding-region attention? The [design](../../docs/planning/half-life-routing.md) extends Step 6. Read mode separates historical scores from pending router validation. |
| [Region-Aware Fusion](region_aware_fusion.ipynb) | Step 6, Test biological region alignment and position-wise gating, asks whether the region mask and position-wise gate improve prediction. The notebook reads five saved human mRNA half-life fits at training seed 0. |
| [Partner Tasks](#transfer-to-other-molecular-relationships) | Do the models predict RNA–protein binding, protein–small-molecule affinity, or DNA–protein binding? The notebook shows the five tables and their fit coverage. |
| [Prediction heads](#does-the-prediction-head-limit-what-fusion-shows) | Mina’s plan of 2026-12-06: is the TextCNN why fusion rarely passes the strongest single encoder? Four replacement heads on five benchmark sets at three seeds. Submitted to Newton; no fit has been read into a notebook yet. |
| [RiNALMo sizes on E. coli](#does-rinalmos-size-carry-the-e-coli-fusion-score) | Mina’s comment on the December 1 deck: does the E. coli fusion score depend on RiNALMo’s size, and can size stand in for coding-sequence pretraining? Micro and Giga beside the completed Mega fits. Submitted to Newton; no fit has been read into a notebook yet. |

Encoders reading a common coding sequence can expose different predictive patterns without adding an independently measured molecule. Genomic flanks and untranslated regions can instead supply sequence context absent from a translated protein. Neither guarantees a fusion gain. Cross-notebook differences can also change datasets, targets, predictors or evaluation, so they cannot isolate one biological cause.

The BLF benchmark and appendix comparisons, frozen GTEx reference and adapted Coupled Mamba belong to [Stage 3](../stage3/README.md). The mRFP control and LucaOne ridge comparison belong to [Stage 1](../stage1/README.md). Their original result directories and dated run identities are retained.

## Read completed results from the top

Saved notebook outputs can be read without running cells. For a reading-only Run All of the retained experiment notebooks, set `READ_SAVED_RESULTS = True` and leave separate follow-up switches off. This reads available results and refreshes displays; missing or incompatible evidence is reported rather than computed. The [reading instructions](RUNBOOK.md#read-saved-results-without-starting-work) also cover the relocated reference and representation notebooks.

Reading historical records does not recover unknown producer settings or establish that current code reproduces them. For computation, use the [runbook](RUNBOOK.md): encoder swaps have a missing-work continuation route, but setting another notebook's reading flag to false does not guarantee that only missing work will run. Cache recovery, checkpoint identity and repair history remain in the [repair record](RUNBOOK.md#concrete-repair-list).

## The current experiments

### Phase B: changing one encoder at a time

The [swap notebook](encoder_swaps.ipynb) replaces one encoder while retaining the other two and the BioLangFusion comparison recipe. It compares each replacement with the BioLangFusion reference encoders under the same fusion head. It also compares fusion with the validation-selected single and compares MIL gated and cross-attention with same-input concatenation. See the [comparison section](encoder_swaps.ipynb#Compare-models-across-training-seeds).

The Newton cohort contains 504 completed fits across four benchmarks and training seeds 0, 1 and 2. Single-encoder baselines and the inherited MIL penalty (`lambda=0.01`) retain the historical seed-0 validation choices; all scores in the current three-seed reports come from Newton. Swaps test substitutions under that fixed recipe, not the best performance each replacement could achieve after individual tuning. [Result-set separation](RUNBOOK.md#select-a-returned-result-set) and [replacement settings](RUNBOOK.md#complete-the-encoder-swaps-one-seed-at-a-time).

**Focused E. coli comparison.** Newton ran MIL gated and concatenation with RNAErnie and ERNIE-RNA across training seeds 0, 1 and 2, retaining NT v2 100M multi-species and ESM-2 8M. RiNALMo Mega had the highest mean test accuracy under both heads in this comparison. RNAErnie’s two heads finished within 0.05 percentage points of each other. For ERNIE-RNA, concatenation scored higher on all three seeds. [Three-seed table in encoder swaps](encoder_swaps.ipynb#RNA-encoder-swaps-on-E.-coli) · [Verified return](../../docs/run-records.md#2026-11-19-verified-newton-return-for-e-coli-gates-and-attention) · [Execution recipe](../../execution/arcc/encoder_swaps/README.md#focused-e-coli-rna-extension) (Gantt/Details task 24).

#### Newton three-seed findings

The [saved three-seed reports and interpretation](encoder_swaps.ipynb#Four-benchmark-encoder-swap-findings) distinguish differences against the validation-selected single from differences against same-input concatenation. Each mean averages the three seed-specific test scores. The 95% paired bootstrap intervals resample the same test-sequence groups for both predictors, with the fitted seeds fixed. The intervals are unadjusted for multiple comparisons.

| Benchmark | Fusion versus its validation-selected single | Cross-attention versus same-input concatenation |
| --- | --- | --- |
| CoV-Vac degradation | Only RiNALMo Mega cross-attention has an interval entirely above zero against its validation-selected single. | Higher mean in all eight replacements. All eight intervals are entirely above zero. |
| E. coli production | Concatenation improves on its validation-selected single in five of eight replacements. | Lower mean in all eight. Seven intervals are entirely below zero. |
| Fungal expression | The interval for mRNA-FM concatenation versus the mRNA-FM native single includes zero. | Intervals entirely above zero for NT v2 500M and ESM-2 150M, two of eight replacements. |
| mRNA stability | mRNA-FM concatenation remains close to mRNA-FM alone. | Lower mean in all eight; four intervals are entirely below zero. |

No MIL gating versus same-input concatenation interval is entirely above zero across the 32 swap–benchmark pairs. That result concerns the implemented gate and inherited penalty. The validation-selected single is chosen within each encoder combination. A comparison against the validation-selected single across the full panel asks a separate question.

#### RNA-FM and mRNA-FM: connecting pretraining to the fusion question

RNA-FM's noncoding-RNA/nucleotide-token training differs from mRNA-FM's coding-sequence/codon-token training. Corpus, tokenization, capacity and predictor input dimensions change together, so the swap cannot isolate a pretraining mechanism. The notebook's historical fungal example compares native and codon-grid RNA-FM. [Predictor and controls](encoder_swaps.ipynb#Predictor,-fusion-heads,-and-controls)

On fungal expression, the Newton mean concatenation score rises from **0.7956 to 0.8514 test Spearman** after replacing RNA-FM with mRNA-FM. The difference between mRNA-FM concatenation and the mRNA-FM native single is **+0.0004**, with a 95% paired interval of **[−0.0156, 0.0162]**. In the earlier seed-0 fits, concatenation scored about 0.793 with RNA-FM and 0.853 with mRNA-FM. The mRNA-FM native single scored 0.852. The [historical seed-0 fungal contrasts](results/phaseB/analyses/paired-report-v1/fungal_expression__d2173df49ec55ed37414.json) retain that separate comparison.

Both cohorts support investigating the stronger RNA representation while leaving its additional fusion benefit unresolved. The Newton single-encoder ordering favors mRNA-FM over RNA-FM on fungal expression, E. coli and stability, but reverses on CoV-Vac. RNA abundance and chemical degradation are different targets, so this is not a universal encoder ranking.

Together with mRFP, these observations motivate asking what another representation adds beyond a strong task-specific predictor. They do not establish which biological features caused the scores or that other streams contain no useful information.

### Full-transcript half-life and translation efficiency

The [half-life/TE notebook](halflife_translation_efficiency.ipynb) introduces transcript regions absent from the earlier coding-sequence inputs. The 5′ untranslated region can affect translation initiation, while the 3′ untranslated region can contain sites relevant to RNA persistence. Both are absent from the translated protein. This motivates two questions: does extra RNA context improve prediction, and does adding protein help once that context is available?

These are different datasets and target constructions from the earlier stability benchmark. Human half-life is a **consensus stability score**, not hours. Human translation efficiency is an **RNA-abundance-adjusted ribosome-occupancy score**, not direct protein output or a raw ribosome/RNA ratio. The [target guide](../../docs/methods/data-and-targets.md#full-transcript-targets-half-life-and-translation) explains their processing and examples.

The retained human encoder comparisons use pooled frozen embeddings and ridge, not reconstructed Saluki, RiboNN or BLF heads. Long transcripts are encoded in separate windows; pooling their outputs does not model cross-window interactions. The notebook retains the exact region conditions, suitability checks and partition procedure. Inspection of additional tables does not establish completed encoder comparisons on them.

#### Human findings and the limits of their scope

The [historical human results](../../docs/run-records.md#2026-10-22-stage4-human-probes-completed-half-life-translation-efficiency-and-lucaone-results) report mean Pearson improvements of about **0.053 for half-life** and **0.030 for TE** when joining full-transcript and protein representations, relative to a single selected by mean test performance. These are descriptive correlation gains, not percentage increases in lifetime or protein output. The reported standard errors are not paired confidence intervals for the gains.

The split seeds vary which gene groups are held out. Related genes may occur in different partitions, and the reported fits concern human transcripts. The [matched follow-up](halflife_translation_efficiency.ipynb#Part-4:-test-complementarity-with-matched-evaluation) identifies its own reference models and evaluation partitions.

### Does RiNALMo's size carry the E. coli fusion score?

Encoder Swaps fitted RiNALMo Mega on E. coli, the middle of the model's three sizes. Mina's comment on the December 1 deck asks for the other two: Micro in fusion and Giga as a single encoder. The [RiNALMo sizes recipe](../../execution/arcc/rinalmo_sizes/README.md) fits each size alone, MIL gated and concatenated with Nucleotide Transformer v2 100M and ESM-2 8M, at training seeds 0, 1 and 2, under the settings of the Mega fits. That is 18 fits.

| Size | Parameters | What its fits are read for |
| --- | --- | --- |
| Micro | 33M | Fused: whether a much smaller RNA encoder still reaches Mega's fused score |
| Mega | 148M | The completed reference, from Encoder Swaps |
| Giga | 651M | Alone: whether size reaches what mRNA-FM alone reaches |

If Micro fused lands close to Mega fused, the fusion score on E. coli comes mostly from the DNA and protein streams. If it falls well short, RiNALMo's capacity is doing the work. If Giga alone passes mRNA-FM alone, size can stand in for pretraining on coding sequences; if not, the coding-sequence corpus is what matters. Each reading needs a paired interval over the same test rows, and neither has one yet.

Both sizes run all three arms, six fits more than the comment asks for, so each can be read the way Mega is. The DNA and protein embeddings these fits read are a separate extraction from the ones the Mega fits read, with the same registry encoders and revisions. A notebook that reads the returned fits beside Mega's is still to be written.

### Focused comparisons using completed inputs

Three follow-ups make the comparison questions explicit. [Encoder swaps](encoder_swaps.ipynb) compare saved predictions against the BioLangFusion reference encoders under the same head, the validation-selected single and same-input concatenation. [LucaOne](../stage1/lucaone_representation_comparison.ipynb) compares the combined vector with each constituent. [Half-life/TE](halflife_translation_efficiency.ipynb) compares RNA, protein, concatenation and composition on the same partitions.

The latter two use validation-selected ridge penalties and retained test predictions, separately from the historical internal-`RidgeCV` evaluations. Their paired group-resampled intervals condition on the fitted models; they do not repair split overlap or establish family-level generalization. The notebooks report available evidence, while the [focused run instructions](RUNBOOK.md#run-focused-reports-and-cpu-probes) own switches, reuse rules and destinations.

## Reliability and the next comparison

The Newton swap batch uses training seeds 0–2 on the supplied partitions. Variation across fitted seeds describes training variability. The paired intervals describe variability over resampled test-sequence groups with those fits fixed. Exact-sequence overlap in the supplied partitions remains part of that evaluation.

The [Grouped Stability experiment](grouped_stability.ipynb) follows Step 1, Verify reproducibility and eliminate leakage, in [Mina’s protocol](../../docs/planning/Biological_Fusion_Plan.docx). It keeps identical normalized nucleotide sequences together in a fixed 70/15/15 split and compares the RNA-FM and mRNA-FM encoder combinations. Six unique single-encoder controls and three fusion methods for each combination give 12 fits per training seed and 36 across seeds 0–2. The team chose the bounded panel and split seed 42. The [runbook](RUNBOOK.md#run-the-grouped-stability-comparison) explains how to read fit coverage and run the comparison.

The [verified Newton return](../../docs/run-records.md#2026-11-19-verified-newton-return-for-grouped-mrna-stability) covers all 36 fits. The notebook's [paired comparisons](grouped_stability.ipynb#Compare-the-three-seeds-without-mixing-uncertainty-sources) show both the within-combination and full-panel validation-selected singles. Exact-sequence grouping tests generalization to unseen exact nucleotide sequences in downstream evaluation. Related sequences can still cross partitions. The supplied and grouped splits contain different train and test populations, which limits what their score difference can establish about overlap. The panel was informed by existing test findings and remains exploratory.

Unfinished reference repeats remain with their [Stage 3 methods](../stage3/README.md); completed Newton swap comparisons and separately enabled matched half-life/TE comparisons remain with their experiments here. A new question need not wait for every notebook to finish, but it needs the evidence and evaluation relevant to that question. Each new experiment includes matched baselines, training seeds and uncertainty analysis. The [Gantt and Details sheets](../../docs/planning/Research_Project_Plan_Gantt.xlsx) retain tasks 17/24/28 for reference comparisons, swaps and reliability, and 42 for transcript-region work; the Newton reports provide newer swap-repeat evidence than the historical inventory in task 24.

## Proposed tests of fusion explanations

The [protocol map below](#organize-the-preparation-notebooks-around-questions) connects Mina’s steps to the notebooks that implement them. [Gate diagnostics](gate_diagnostics.ipynb) and [anchor cross-attention](anchor_cross_attention.ipynb) read three-seed Newton comparisons for CoV-Vac and E. coli with the RNA-FM and mRNA-FM encoder combinations. [Anchor correction](anchor_correction.ipynb) reads the regression comparisons and [region-aware fusion](region_aware_fusion.ipynb) reads the five half-life fits. The [saved-results settings](RUNBOOK.md#read-saved-results-without-starting-work) explain how to refresh displays from those records.

### Can auxiliary features correct the anchor's errors?

The **anchor** is the strongest eligible single-encoder predictor selected using validation, including its trained head. The comparison asks whether auxiliary representations improve on that complete predictor under matched evaluation, making useful information accessible after the strong individual predictor has been fitted.

Fit auxiliary representations to the anchor's regression errors and add the predicted correction to its output. The prepared panel covers CoV-Vac, fungal expression and grouped stability; classification logit correction remains outside this panel. Obtain training errors from **group-aware out-of-fold predictions**, so each example's group was excluded from the head that predicted it. Validation selects the correction; final test data stay outside selection.

Compare auxiliaries separately and jointly, with shuffled-input and parameter-matched random-feature controls. The [mRFP analysis](../stage1/mrfp_representation_control.ipynb) offers a related precedent starting from calculated controls, not an encoder anchor. Success supports accessible complementarity; failure need not mean that no useful information exists.

[Liang et al.](../../docs/sources.md#liang-et-al-quantifying-and-modeling-multimodal-interactions) provide prior work on task-related redundancy, unique information and synergy, including model selection. Our proposed correction test measures predictive improvement; it does not implement their information decomposition. Connecting representation relationships to fusion choices therefore needs a specific biological contribution beyond that existing idea.

### Do gates preserve useful contributions?

If an auxiliary representation helps under a controlled comparison, a gate should not be assumed to retain that contribution. The existing BLF gate assigns one weight per modality per sequence. Compare its softmax competition with and without entropy regularization, independent sigmoid gates, and mean-plus-max summaries. Record per-example weights alongside prediction: a small weight alone does not establish harmful suppression or biological importance. Control feature-scale changes when comparing gate normalizations.

Step 4 compares sequence-level and position-wise independent sigmoid gates with the same scorers. Both see all projected streams. The team’s position-wise control without gates keeps the full-width half-sum of projected features and adds a rank-2 affine update. Its 5,402 update parameters nearly match the gates’ 5,403. The earlier BioLangFusion scorers are a separate comparison. Keep the encoders, alignment and predictor fixed. The [token-cache route](../stage3/blf_token_embeddings.ipynb) supplies the inputs. Codon pooling changes what the predictor sees, and CoV-Vac’s translated fragment has no established biological reading frame. Gate patterns can motivate perturbation tests of local biological interpretations.

### Should attention retrieve auxiliary information while retaining the anchor?

In Step 5, positions in the anchor query the auxiliary streams. Compare anchor-only, concatenation, ordinary cross-attention, anchor-skip cross-attention, and anchor-skip cross-attention with sequence-level or position-wise gates. A skip passes the projected anchor directly to the predictor alongside the attention updates. The team’s **same-size mixer** keeps the skip and has a similar parameter count to gated cross-attention. It computes the update from the three vectors at the same position, providing a control for whether attention helps.

BLF's joint-context attention is a different computation. A skip retains a representation, not a guaranteed prediction score. After the correction, gate and attention comparisons, an optional experiment could compare raw auxiliary embeddings with their reconstruction residuals and both together. Those feature residuals differ from target errors; they are not necessarily uniquely biological information.

### Does respecting transcript regions improve prediction?

Start with human half-life, then translation efficiency, building on the [region checks and pooled comparisons](halflife_translation_efficiency.ipynb). Keep their [different target meanings](../../docs/methods/data-and-targets.md#full-transcript-targets-half-life-and-translation) explicit. Protein residues correspond to coding-sequence (CDS) nucleotides, with no corresponding translated residue in the untranslated regions (UTRs).

Mina’s Step 6 uses A–E to name the models. The coding sequence (CDS) and the untranslated regions (UTRs) define where protein features are available.

| Model | Mina’s comparison |
| --- | --- |
| A. RNA only | Starting reference |
| B. RNA + zero-filled protein features outside CDS | B − A tests adding protein features. |
| C. B + explicit region mask | C − B tests adding the mask. |
| D. C + position-wise independent sigmoid gate | D − C tests adding the gate. |
| E. CDS-restricted gated cross-attention with an RNA skip path | E − D compares the two complete designs. |

Compare native nucleotide resolution with codon-pooled RNA, and the true region mask with a transcript-permuted region mask. In E, the CDS mask blocks protein attention updates in the UTRs. The earlier whole-transcript pooled probes answer a separate question and have no position-level features.

The gate and anchor designs, their code and their saved results are read side by side in the [gate and anchor walkthrough](gate_and_anchor_walkthrough.ipynb), written for Mina's request of 2026-12-05. It fits nothing: it displays each head from its source, builds each one on CPU to count its parameters, and reads the saved three-seed reports.

Mina asked on 2026-12-05 for the Coupled Mamba recurrence here as well, so three further arms sit beside A–E on the pooled codon grid: the coupled design, its uncoupled ablation and the bottleneck control, each reading the RNA and protein streams and handing the same shared width to the same TextCNN. They answer a question A–E cannot: every one of those designs mixes the two streams at a position without carrying anything from one codon to the next, and the recurrence is what lets an earlier codon change how a later one is read. Coupled against uncoupled isolates the coupling, and uncoupled against the bottleneck isolates the recurrence, which is how the [coding-sequence reference](../stage3/coupled_mamba_reference.ipynb) reads the same three designs over three streams rather than two. They are coupled rather than interleaved because the pooled grid aligns the streams codon by codon, and they are not offered on the native grid, where the scan would be three times longer with no alignment gained. The arms are additional: a run that does not ask for them sees the panel it saw before. [Newton guide](../../execution/arcc/fusion_studies/README.md#add-the-coupled-mamba-arms-mina-asked-for)

The team’s implementation keeps C’s concatenation and predictor in D when adding the gates. The [control plan](../../docs/planning/research-execution-plan.md#control-repairs-before-newton) records the added sequence-level and nongated controls for D and E. Select the strongest single on seed-0 validation across the RNA-only configurations and native protein-only, then hold that choice across training seeds. Model E always uses RNA for the skip path, regardless of which single encoder supplies that comparison.

### Does the prediction head limit what fusion shows?

Every fit in this project ends in the TextCNN that BioLangFusion uses: convolutions, a ReLU and max pooling over positions. Mina's [prediction-head plan](../../docs/planning/Prediction_Head_Research_Plan%20(v4).docx) of 2026-12-06 asks whether that head discards what fusion adds, which would make fusion look no better than a single encoder for a reason that has nothing to do with fusion. The [prediction-head recipe](../../execution/arcc/prediction_heads/README.md) refits five rows of the headline comparison with the TextCNN replaced, at three training seeds.

| Head | Plan item | What it changes |
| --- | --- | --- |
| Attention pooling | H5 | A network per position, four learned queries that each summarize the sequence, and the mean of the input as a skip path |
| TextCNN with mean pooling | H1 | Mean pooling in place of max pooling |
| TextCNN with mean and max | H1 | The mean and the max concatenated |
| Mean readout | H4 | The mean over positions read by one hidden layer, with no convolution |

Each head is fitted on the fused model and on the single encoders of the same benchmark set, so a head that helps fusion can be told apart from a head that helps every input. The plan's quantity is the fusion gain under each head, the fused score minus the reference single's, compared with the same gain under the TextCNN. Four ablations of H5 run on mRNA stability only: one query, no skip path, a plain softmax, and independent sigmoid weights. Each replacement head is sized to the TextCNN's parameter count at the same input width, so a difference is the head's shape and not its capacity.

The plan separates two protocols. In Stage B the fusion and the head train together, which is how every existing fit was made and what the 264 submitted fits are; a head that scores higher there may have changed the fusion with it. In Stage A a trained fusion is held fixed and only the head is trained, which is the comparison the plan puts first. Stage A is implemented in [`frozen_heads.py`](../shared_code/fusion/frozen_heads.py) and needs the saved fusion checkpoints, so it follows the Stage B fits. These two are stages of the plan and are unrelated to Stage 3 and Stage 4 of the project.

The heads are in [`prediction_heads.py`](../shared_code/fusion/prediction_heads.py) and the report that computes the gains with paired intervals is [`prediction_head_report.py`](../shared_code/fusion/prediction_head_report.py). A notebook that reads the returned fits through that report is still to be written.

### Transfer to other molecular relationships

Julian’s [Partner Tasks notebook](partner_tasks.ipynb) covers RNA–protein interactions (Step 7), protein–small-molecule affinity (Step 8), the project’s DNA–protein binding extension, and RNA–small-molecule binding. The six pair tables are under `data/pairs/`. Read the notebook for the split definitions, fit coverage and saved comparisons.

#### Step 7. RNA–protein interactions

In Step 7, Benchmark actual pairwise interactions, each RNA is paired with a separate protein partner. RPI2241 has 4,479 pairs, including 2,238 observed positives and 2,241 source-supplied constructed negatives. NPInter-matched has 22,516 pairs with 11,258 observed positives and 11,258 degree-matched sampled negatives. The training-label baseline scored 0.249 test AUROC with protein groups held out on NPInter-matched. The negative construction changes what can be inferred from each benchmark, so report the results separately.

#### Project extension. DNA–protein binding

Each pair combines a 201 bp DNA window and a transcription factor. The target is a binding label. DAP-seq gives the DNA encoder a role in predicting DNA–protein binding. The retained table has 15,905 pairs, including 7,905 observed positives centered on peak summits and 8,000 sampled negatives. The builder samples negative windows from the same chromosome, matches GC content within 0.05, excludes windows near any recorded peak for the factor and deduplicates the assembled pairs. The 15,384 distinct windows group by 10 kb genomic bin, and the 40 factors group by family. With both partners held out, the test partition contains four of the 15 factor families. The assay measures binding to naked DNA *in vitro*. [DAP-seq table metadata](data/pairs/dapseq/dataset.json)

#### Step 8. Protein–small-molecule affinity

Protein–small-molecule pairs provide another transfer test, and the only one of the three with a continuous label. Two tables taken directly from Harvard Dataverse: `davis` (25,772 measured pKd over 379 proteins and 68 ligands) and `kiba` (117,657 KIBA scores over 229 proteins and 2,068 ligands). Affinity and inhibition measurements are not interchangeable, and neither table pools endpoints. One property of `davis` qualifies every number from it: 18,343 of its values (71.2%) sit at exactly the pKd floor of 5.0, which is the assay's 10,000 nM censoring limit and not a measurement, so a rank correlation there largely separates the censored floor from everything else. `kiba` has no such floor. The ligand side reads through ChemBERTa 77M at a pinned revision, added to the encoder registry for this task.

#### Mina's request. RNA–small-molecule binding

`robin-rna` is the only table here whose negatives were measured. The ROBIN release screened 24,572 compounds against 36 nucleic acid targets on small-molecule microarrays, so a zero is a compound that went onto the array against that target and did not bind. The table holds 6,812 pairs over 25 RNA targets and 4,726 compounds, 3,406 measured hits against 3,406 measured non-hits subsampled one per hit of the same target, because the screen itself is 0.6% positive and a precision score over the whole matrix would sit near that rate whatever a model did. Unscreened cells, of which there are 46,858, are absent from the table rather than read as negatives. Targets group with their own point mutants and alternative constructs, giving 22 groups over 25 targets, and compounds group by exact SMILES. Nothing on either side reaches a token limit. The label is binding on an array to a short synthetic construct folded *in vitro*, which is neither an affinity nor occupancy in a cell. [ROBIN table metadata](data/pairs/robin-rna/dataset.json), [sources](data/robin/README.md)

`robin-rna-signal` reads the same screen as a measurement, which gives the project its one continuous RNA–small-molecule label. Each pair carries `Z_final`, the microarray Z-score the release thresholded at 3 to call its hits. The table holds 219,951 pairs over the same 25 targets in the same 22 groups and 24,427 compounds: every screened pair whose treated-spot coefficient of variation lies from 0 up to 130%.

That criterion is the release's own, not ours, and it is recovered rather than assumed. Every one of the 567,442 RNA calls is reproduced, with no disagreement in either direction, by requiring `Z_final` and the treated-spot Z-score both to reach 3 and the CV to lie from 0 up to 130. So the pairs left out are the ones the release itself would not act on: 215,142 with a negative CV, meaning the mean of the treated spots sat at or below background, and 1,201 with no CV recorded. Because a CV divides by the mean, the criterion removes low-signal pairs more often than high-signal ones, which is selection on the label: the mean label kept is 0.240 and removed -0.153. The same criterion now draws the non-hits of `robin-rna`, so both tables rest on the same measurements, every pair of the hit-call table is in this one, and the hit calls are exactly the pairs here whose two Z-scores both reach 3. The 238 pairs where the two tables still differ are the ones that reach the `Z_final` threshold and fail the treated-spot one.

The label is array signal in standard deviations and not an affinity. Under no binding it is unit-variance noise, and 97.6% of the labels lie within 3 of zero, so a rank correlation on this table has a low ceiling and measures mostly whether the 1.7% of pairs at or above the threshold are ranked above the rest. Which label the comparison should rest on, the call or the signal, is Mina's decision. [Signal table metadata](data/pairs/robin-rna-signal/dataset.json)

#### Evaluation, common to all four

Each split holds out groups on one partner side or both. The RNA–protein evaluation holds out RNA groups, protein groups, or both partners. Holding out both partners discards pairs whose partner groups were assigned to different partitions, leaving 132 to 4,580 test pairs across the tables, 166 on `robin-rna`. The training-label baseline predicts from partner training labels without sequence features. It scores 0.867 test AUROC on RPI2241 with protein groups held out and 0.500 with both partners held out because neither partner in a test pair is seen in training. The separate partner-reassignment control changes pair membership for evaluation. RPI2241 uses exact-sequence groups. DAP-seq uses genomic bins and protein families. ROBIN groups each target with its own variants.

### Organize the preparation notebooks around questions

Use the step names in [Mina’s November protocol](../../docs/planning/Biological_Fusion_Plan.docx) when explaining these experiments. The table connects her names to the repository notebooks. The team’s Phase A and Phase B result labels describe earlier experiment batches. They are separate from Parts A, B and C of the protocol. The [Newton recipe](../../execution/arcc/fusion_studies/README.md) uses the notebook and launcher names to locate and run the experiments.

| Mina’s protocol step | Project notebook or guide | Gantt task |
| --- | --- | --- |
| 1. Verify reproducibility and eliminate leakage | [Encoder Swaps](encoder_swaps.ipynb) and [Grouped Stability](grouped_stability.ipynb) | 24, 28, 41, 42 |
| 2. Measure whether auxiliary encoders help correct the anchor | [Anchor Correction](anchor_correction.ipynb) | 45 |
| 3. Diagnose the sequence-level gate collapse | [Gate Diagnostics](gate_diagnostics.ipynb) | 46 |
| 4. Test position-wise gates explicitly (before introducing residuals) | [Gate Diagnostics](gate_diagnostics.ipynb) | 46 |
| 5. Compare anchor-preserving and position-wise gated cross-attention | [Anchor Cross-Attention](anchor_cross_attention.ipynb) | 25 |
| 6. Test biological region alignment and position-wise gating | [Region-Aware Fusion](region_aware_fusion.ipynb) | 42 |
| 7. Benchmark actual pairwise interactions | [Partner Tasks](partner_tasks.ipynb), RNA–protein interactions | 47 |
| 8. Benchmark protein–small-molecule affinity | [Partner Tasks](partner_tasks.ipynb), protein–ligand interactions | 48 |

The [planning workbook](../../docs/planning/Research_Project_Plan_Gantt.xlsx) gives dependencies and schedules. Its task 42 covers both the earlier whole-transcript pooled comparisons and Step 6.

Mina's later requests are outside the eight steps. Each has a Newton recipe; five do not have a reading notebook yet.

| Mina’s request | Project notebook or guide | Newton recipe |
| --- | --- | --- |
| Prediction-head plan, 2026-12-06 | [Prediction heads](#does-the-prediction-head-limit-what-fusion-shows); notebook to be written | [`prediction_heads`](../../execution/arcc/prediction_heads/README.md) |
| RiNALMo Micro and Giga, December 1 deck | [RiNALMo sizes](#does-rinalmos-size-carry-the-e-coli-fusion-score); notebook to be written | [`rinalmo_sizes`](../../execution/arcc/rinalmo_sizes/README.md) |
| RNA–small-molecule binding, 2026-12-05 | [Partner Tasks](partner_tasks.ipynb), the two ROBIN tables | [`pair_tables`](../../execution/arcc/pair_tables/README.md) |
| Mamba on GTEx, 2026-12-05 | [Interleaved aggregation](../stage3/gtex_interleaved_mamba.ipynb), in Stage 3 | [`gtex_mamba`](../../execution/arcc/gtex_mamba/README.md) |
| Coupled Mamba on half-life and translation efficiency, 2026-12-05 | [Region-Aware Fusion](region_aware_fusion.ipynb) | [`fusion_studies`](../../execution/arcc/fusion_studies/README.md) |
| The gates on fungal expression, December 1 deck | [Gate Diagnostics](gate_diagnostics.ipynb) | [`fusion_studies`](../../execution/arcc/fusion_studies/README.md) |
| The gates on grouped mRNA stability, December 1 deck, slide 6 | [Gate Diagnostics](gate_diagnostics.ipynb), read with `BENCHMARK = "mrna_stability"` | [`fusion_studies`](../../execution/arcc/fusion_studies/README.md) |
| Interleaved Mamba where the RNA is held out, December 1 deck, slide 13 | [Interleaved Mamba variants](../../execution/arcc/pair_variants/README.md) on `npinter-matched`; notebook to be written | [`pair_variants`](../../execution/arcc/pair_variants/README.md) |
| Anchor correction on E. coli, December 1 deck, slide 8 | [Logit correction](../../execution/arcc/logit_correction/README.md), Step 2 in its classification form; notebook to be written | [`logit_correction`](../../execution/arcc/logit_correction/README.md) |
| Coupled Mamba settings, the two concatenation controls and a GELU gate, December 1 deck, slides 10, 12 and 14 | [Fusion variants](../../execution/arcc/fusion_variants/README.md), which lists the saved design each variant is read against; notebook to be written | [`fusion_variants`](../../execution/arcc/fusion_variants/README.md) |

### Keep published references and proposed methods distinct

The [Stage 3 IsoFormer-style reference](../stage3/isoformer_reference.ipynb) shows how DNA reads RNA, then protein, on the BLF codon grid. The [matched comparison plan](../../docs/planning/research-execution-plan.md#isoformer-style-baseline-and-matched-comparisons) describes where this head would be evaluated after reference review. The [deferred GTEx audit](../../docs/run-records.md#2026-11-20-defer-the-gtex-cohort-audit) documents the released cohort's input questions, and the [deferred reproduction preparation](RUNBOOK.md#isoformer-reproduction-specification) tracks integration and training choices.

The [Coupled Mamba reference](../stage3/coupled_mamba_reference.ipynb) supplies an adapted implementation and controls. Its corresponding DNA/RNA/protein codon streams do not by themselves establish a pipeline for separately paired molecules. Further Mamba work is conditional on a measured long-sequence runtime or memory bottleneck (tasks 20/21), not a prerequisite for gate/attention tests. The reference methods remain in Stage 3; using one on a new partner task requires a separate input and evaluation design.

### Decide what the evidence would justify

If true masks help but local gates do not, region information has stronger support than adaptive weighting. If concatenation performs similarly to attention, extra complexity has not established its value. These are possible outcomes, not findings.

Select candidate gains, inputs, grouping rules, controls and tuning budgets before fitting. Existing test results informed these hypotheses; stronger prospective transfer claims need an independent final evaluation. Reusing caches saves extraction, but out-of-fold fits and long token inputs still cost computation. Measure a representative workload before expanding the experiment matrix.

### Source and decision provenance

The [advisor protocol](../../docs/planning/Biological_Fusion_Plan.docx) retains the original equations, controls and dataset candidates; its [source entry](../../docs/sources.md#minas-revised-biological-fusion-protocol) records attribution and reading scope. The [execution plan](../../docs/planning/research-execution-plan.md#control-repairs-before-newton) identifies the selected panels and project-specific controls. Earlier result inventories remain in the [historical runbook](RUNBOOK.md#historical-execution-snapshots); current completed Newton findings are summarized above. Additional datasets and architecture comparisons remain conditional on their own question, inputs and evaluation design.


## Results and supporting files

Small result JSON/CSV files under [results/](results/) retain evidence; the [run records](../../docs/run-records.md#recorded-runs) identify producing settings and limitations. The notebooks provide the route from those files to interpreted tables. A stored score, an available prediction array and a verified repeat are different kinds of evidence.

Large data, embeddings and weights follow the [repository cache policy](../../README.md#results-caches-and-intermediate-files). Compatible frozen caches can be reused, but existence alone does not establish compatibility. Use the [runbook](RUNBOOK.md) for execution and recovery; its dated assignments are not a live report of what is running.

Shared [fusion utilities](../shared_code/fusion/), [LucaOne helpers](../shared_code/lucaone.py), [full-transcript helpers](../shared_code/mrnabench.py) and [pooled-cache handling](../shared_code/matrix_cache.py) support the notebooks. The [test guide](../../tests/README.md) documents their checks. Experimental choices and interpretation remain with the notebooks; reusable background remains in [the method guides](../../docs/README.md#understand-the-methods).
