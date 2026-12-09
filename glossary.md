# Project glossary

Use this glossary when naming inputs, models, comparisons, and results in notebooks, documentation, slides, and discussions. It starts with wording established in the notebook reviews. Use the same names in prose, tables, figures, and legends. Explain unfamiliar terms where the reader first needs them.

When we agree on wording that recurs across the project, add or revise one entry here. Include a short definition and state where it applies. Discuss proposed wording in the relevant review. Keep official model names, saved keys, and experiment labels intact when they identify the implementation or evidence.

- [Inputs and representations](#inputs-and-representations)
- [Splits and training](#splits-and-training)
- [References and controls](#references-and-controls)
- [Scores and uncertainty](#scores-and-uncertainty)
- [Experiment and model names](#experiment-and-model-names)
- [Saved results](#saved-results)
- [Presentation artifacts](#presentation-artifacts)
- [Replaced labels](#replaced-labels)

## Inputs and representations

| Term | Meaning in this project |
| --- | --- |
| Modality | The type of input, such as DNA, RNA, protein, or a small molecule. Its role in a given task can be an input, a partner, or a source of features. Name the prediction target separately. |
| Observation, sequence, and pair | An observation is one dataset row with a target. A sequence can have several observations. In Partner Tasks, a pair consists of two partners with one binding label or numeric target. “132 test pairs” counts test rows, and the number of distinct partners is a separate count. |
| Target, prediction, and evaluation metric | A target is the supplied or derived value the model is fitted to predict. A prediction is the model’s estimate for one observation. An evaluation metric, such as accuracy or Spearman correlation, summarizes predictions against targets. |
| Binding label and label evidence | A binding label is the positive or negative class for a pair. Label evidence records how it was assigned. Name the evidence, such as an **observed positive**, a **source-supplied constructed negative**, or a **sampled negative**. A sampled negative can have unobserved binding. |
| Encoder and predictor | A pretrained encoder turns an input into numerical features. A predictor makes the task prediction from those features. A **frozen encoder** keeps its pretrained weights fixed while the predictor is fitted. |
| Linear probe | A fitted linear predictor used to check how well features from a frozen encoder predict a target. The Stage 1 probes use ridge regression. |
| Native token resolution | The positions defined by the encoder’s tokenizer. A nucleotide encoder may use single bases or tokens that span several bases. A **native single** uses one encoder at its native token resolution. |
| Codon grid and codon pooling | A codon grid places features on one position per codon in the sequence being aligned. Codon pooling combines the nucleotide token features that contribute to each position. A **codon-grid single** uses one encoder after the same codon-grid preparation used for fusion. |
| Pooled representation | One feature vector per sequence after aggregating its token features. A codon grid retains one feature vector per codon. Use **pooled concatenation** when the predictors concatenate whole-input vectors. |
| Left and right partner | Partner Tasks files store the two sides of a pair as `left` and `right`. In RPI2241 and NPInter-matched, left is the RNA and right is the protein. In DAP-seq, left is the DNA window and right is the transcription factor. In DAVIS and KIBA, left is the protein and right is the ligand. The protein is therefore `right` in the RNA and DNA tables and `left` in the affinity tables. In prose, tables, and figures, name the molecule, such as **RNA only** for `left_only` on RPI2241 or **protein held out** for `held_out_right`. Keep the stored key when pointing to a file or report field. |
| Content-token limit and truncated input | The content-token limit is the number of input positions an encoder keeps after its framing tokens. Under the 1,024-token setting, RiNALMo Mega and ESM-2 150M keep 1,022. A longer input is **truncated**, so its features describe the first 1,022 positions only. Beside a result that depends on such inputs, state how many entities exceed the limit. In NPInter-matched, 5,017 of the 6,147 RNAs do. |

For sequence preparation and feature construction, see [From sequences to predictions](docs/methods/sequences-to-predictions.md). For the measured targets and their transformations, see [Data and biological targets](docs/methods/data-and-targets.md).

## Splits and training

| Term | Meaning in this project |
| --- | --- |
| Training, validation, and test splits | Training fits the predictor. Validation guides choices such as the reference model or the epoch to keep. The test split supplies the reported evaluation. Table labels can use **Train**, **Validation**, and **Test**. |
| Supplied split and grouped split | A supplied split uses the partition assignments distributed with the dataset. A grouped split assigns whole groups to partitions. State how the groups were defined. Grouped Stability keeps identical normalized nucleotide sequences together. A homology-group split uses its specified sequence-similarity grouping. |
| Holdout and unseen | **Holdout** names the rule for separating groups across partitions. **Unseen during training** names what the rule lets us test. In Partner Tasks, name the partner held out, such as **protein held out** or **both partners held out**. State whether the groups use exact sequences, genomic bins, or families. |
| Random-pair split and cold split | Terms from the pair-prediction literature. A **random-pair split**, also called a warm split, assigns pairs to partitions at random, so a molecule can appear in both training and test pairs. A **cold split** keeps a molecule out of training. Cold-drug or cold-target corresponds to one partner held out, and both-cold to both partners held out. Use the project’s holdout names for our fits and the source’s term when describing a published score. A score from a random-pair split and a held-out score answer different questions, so report them separately. No Partner Tasks fit uses a random-pair split. |
| Split seed | Controls the assignment to data partitions. In the pooled half-life and translation efficiency study, changing the split seed changes which groups are evaluated. |
| Fold-assignment seed | Controls which groups go in each fold for a cross-validation or out-of-fold analysis. In Anchor Correction, the fold-assignment seed divides the existing training partition into folds. A separate inner seed controls each fold’s stopping subset. |
| Training seed | Controls randomness in fitting a model. In the fixed-split three-seed comparisons, the same training, validation, and test partitions are used across repeats. |
| Selection seed | Identifies the training repeat whose validation scores select a reference, where the study uses that rule. |
| Resampling seed | Controls the draws used to calculate a paired interval. A **resampling unit** identifies what is drawn together, such as all observations in an exact-sequence group. |
| Training settings and early stopping | Training settings include the optimizer, learning rate, batch size, and stopping rule. A **training recipe** is shorthand for these choices together. Early stopping uses validation to select an epoch within a fit. A **hyperparameter search** compares different settings across fits. |
| Fit and pilot run | One fit trains one declared predictor for a benchmark, split, and training seed. A pilot run fits a small subset to check execution and estimate runtime. The scientific comparison states how many training seeds and splits contribute to the result. |
| Stage A and Stage B | From Mina's prediction-head plan. **Stage A** freezes the encoders and the fusion and trains only the prediction head on one fixed fused representation. **Stage B** trains the fusion and the head together, which is what every fit in this project before December 2026 did. The two answer different questions and are never pooled; each saved record carries its stage. |

## References and controls

| Term | Meaning in this project |
| --- | --- |
| Encoder swap | Substitutes one pretrained encoder in a named modality. Its tokenizer, weights, and feature width may change with it. Name the replaced encoder, the replacement, and the prediction head used in the comparison. |
| Reference | The named comparator under a stated evaluation. A predictor-minus-reference difference subtracts its score. A **published reference score** is a value reported by the source study. Identify a local comparison by its actual fitted predictor, such as **mRNA-FM native single**, **RNA-FM with MIL gating**, or **same-input concatenation**. |
| Same-input concatenation | The concatenation reference using the same encoder combination and input preparation as the alternative fusion head. Comparing against it asks how the heads perform on the same inputs. |
| Validation-selected single | The eligible single-encoder predictor selected by validation score. In the relevant Stage 4 three-seed comparisons, validation from training seed 0 fixes the selected configuration. Each repeat uses the reference fit from the corresponding training seed. **Test-selected single** means observed test scores were used for selection and the comparison is exploratory. |
| Within-combination and full-panel references | The within-combination reference is selected from eligible singles for the same encoder combination. The full-panel reference is selected across all eligible singles in the panel. One single can fill both roles. |
| Anchor and skip path | An anchor is the starting point kept when adding auxiliary input. In Anchor Correction it is a fitted single-encoder predictor whose predictions are corrected. In Anchor Cross-Attention it is an encoder stream that queries the auxiliary streams. The skip path passes the projected anchor features directly to the predictor alongside the attention updates. The **projected anchor-only control** is fitted with the same preparation and the anchor as its sole stream. The validation-selected native single uses its own native inputs and fitted predictions. |
| Training-label baseline and partner reassignment | In Partner Tasks, the **training-label baseline** uses partners’ training labels to score a pair. For binding, the **degree baseline** multiplies the partners’ smoothed positive-label rates. For affinity, the baseline averages their smoothed mean training targets. The **partner-reassignment control** keeps one partner fixed, substitutes another partner, and checks how the same fitted model’s score changes. |
| Single-partner model and fusion model | In Partner Tasks, a **single-partner model** reads one side of the pair. Name it by its molecule, such as **RNA only**, **DNA only**, **protein only**, or **ligand only**. The stored keys are `left_only` and `right_only`. A **fusion model** reads both sides: **pooled concatenation** (`concat`), **bilinear** (`bilinear`), **cross-attention** without gates (`cross_attention`), and **interleaved Mamba** (`interleaved_mamba`). **Interleaved Mamba** also names the GTEx aggregation, which reads the pilot's three streams in turn through one recurrence because they share no position. Use **aggregation** for a model that joins streams of unrelated lengths and **fusion head** for one that joins streams on a shared grid. A fusion gain is a fusion model minus a named single-partner model on the same test pairs. Show both single-partner models and the training-label baseline beside it. |
| Matched reference | A reference fitted here because the published or pilot panel does not supply one for that comparison. The GTEx pilot's six-row ablation has no RNA with protein row, so the cross-attention fit for that row is a matched reference, fitted at the same seeds and settings as the model it is subtracted from. Name a reference as matched wherever a comparison would otherwise be read as resting on a published number that does not exist. [ADR 0009](adr/0009-fit-the-matched-reference-or-say-the-comparison-has-none.md) requires it. |

## Scores and uncertainty

| Term | Meaning in this project |
| --- | --- |
| Test score and test score difference | A test score is performance on the test split. A difference states the direction of subtraction, usually **predictor minus reference**. For a higher-is-better metric, a positive difference favors the predictor. |
| Percent and percentage points | An accuracy of 0.58 is **58%**. Compared with 55% accuracy, that is a gain of **3 percentage points (pp)**. Correlation and AUROC differences use their own metric scales. |
| AUROC and AUPRC | AUROC summarizes how well predictions rank positives above negatives. AUPRC summarizes the precision–recall tradeoff. Partner Tasks computes **average precision (AP)** for its AUPRC column. |
| 95% paired interval | The report resamples its specified test units, such as groups of sequences or proteins, and scores both predictors on the same draw. The fitted seeds stay fixed. If the interval includes zero, its bounds leave the direction of the difference unresolved. In a multi-seed comparison, each draw averages the predictor-minus-reference differences across the specified seeds. When reported, `first_wins` is the share of draws with a strictly positive difference. State the number of resampled groups beside the interval. [ADR 0008](adr/0008-state-resampled-groups-beside-every-paired-interval.md) proposes not presenting the bounds as an interval when fewer than 20 groups were resampled. |
| Variation across training seeds | Use **SD of test scores across training seeds** for variation in individual predictor scores and **SD of differences across training seeds** for variation in predictor-minus-reference differences. A **training-seed range (min–max)** spans the lowest and highest observed test scores or differences across the fitted seeds. Label figure whiskers with the quantity they show, such as the training-seed range or a 95% paired interval. The test units and split stay fixed when comparing training seeds. Use **SD across split assignments** when the split seeds change which groups belong to each partition. |
| Head benefit, $\Delta(H)$ and $I(H)$ | From the prediction-head plan. $\Delta(H)$ is the fused score with head $H$ minus its reference single-encoder score on the same test rows. $I(H)$ is $\Delta(H)$ minus the same quantity under the TextCNN, so a positive $I(H)$ says the head, not the fusion, was the limit. The reference single is selected once from saved validation scores and then held fixed, because selecting it inside the bootstrap re-selects the winner in every draw and reports $\Delta$ too large. |

## Experiment and model names

- **Research comparisons.** Use the step number and name from Mina’s protocol. Keep A–E for the models in Step 6. The repository’s Phase A and Phase B identify earlier experiment batches. The protocol’s Parts A, B, and C organize Mina’s proposed studies. See the [Stage 4 protocol map](Code/stage4/README.md#organize-the-preparation-notebooks-around-questions).
- **Encoder names.** Use the checkpoint name and size where they matter. RNA-FM and mRNA-FM are different encoders. Encoder Swaps uses **RiNALMo Mega**, **RNAErnie**, **ERNIE-RNA**, and **NucleicBERT**. The registry and some saved outputs retain **RiNALMo 150M** as a rounded label for the pinned RiNALMo Mega checkpoint. Use a specific label such as **RNA-FM with MIL gating** when the reader needs to know which fit a stored key such as `original` identifies.
- **Fusion heads and gates.** Use the experiment’s names, such as **concatenation**, **MIL gated**, and **cross-attention**. A sequence-level gate uses one weight per stream or update for a sequence. A position-wise gate can vary that weight across positions. Say what is being weighted and use **independent sigmoid gates** for the designs that use them. **MIL gated** is BioLangFusion’s sequence-level gate. A softmax makes the stream weights compete and sum to one, and an entropy term in the loss favors concentrated weights. Independent sigmoid gates give each stream its own weight between 0 and 1 with no competition. **Gate collapse** means the softmax puts nearly all weight on one stream.
- **Coupled Mamba.** Use **No recurrence**, **Separate recurrence**, and **Shared recurrence** for the three designs. These describe what the fusion head carries between codons. **Interleaved Mamba** is the Partner Tasks model name. See [Coupled Mamba](Code/stage3/README.md#coupled-mamba-establish-the-adapted-reference-and-controls) and [Partner Tasks](Code/stage4/partner_tasks.ipynb). The fit keys are `mamba_bottleneck` (No recurrence), `uncoupled_mamba` (Separate recurrence), and `coupled_mamba` (Shared recurrence). The project’s implementation is an **adapted reference**. It differs from the paper’s Coupled Mamba in using a mean for the shared state, a codon-grid time axis, and a smaller state size and layer count. Say **the paper’s Coupled Mamba** for the published model and its reported scores.
- **Alignment.** Name the specific claim. **Biological correspondence** relates inputs, such as a coding sequence and its translation. **Representation agreement** concerns numerical features. **Predictive complementarity** asks whether combining features improves prediction against a named reference under the same evaluation. See the [Stage 2 definition](README.md#stage-2-defining-alignment).

## Saved results

| Term | Meaning in this project |
| --- | --- |
| Embedding cache and cache shard | An embedding cache stores encoder outputs for reuse. A shard is one portion of that cache. A **checkpoint** stores model parameters. |
| Fit coverage and prediction coverage | Fit coverage counts saved fit records against the expected combinations and seeds. Prediction coverage checks which of those fits also contain the predictions needed for the evaluation. State the benchmark and seeds used for the denominator. |
| Result set, saved report, and saved notebook output | A **result set** is a named collection of fit records and associated evidence for a scope such as a benchmark panel and set of seeds. A **saved report** stores comparisons or other analysis derived from those records. A **saved notebook output** is a rendered table, figure, or message retained from its cell’s last execution. Identify the report or result set behind a display when citing evidence. |
| Saved-results mode | A notebook mode that reads existing result files and reports to build its displays. |
| Extraction record | The JSON a recipe writes before its first cache shard, naming the sources, the crops, the GPU, and the package versions, and marked complete only when every shard is written and hashed. Only an extraction matching its own record may resume, and a training job accepts only a completed one. Say **extraction record** for that file and **embedding cache** for what it describes. |

## Presentation artifacts

| Term | Meaning in this project |
| --- | --- |
| Meeting deck | The slide file for one advisor meeting, named by the meeting date, such as `docs/meetings/Mina_Progress_2026-12-09.pptx`. Say **the December 9 deck**. A deck shows the evidence available on its date and is not a live result inventory. Mina’s comments on a deck are stored in the file as PowerPoint comments and refer to its slide numbers. |
| Short and in-depth manuscripts | Two dated LaTeX drafts of the same work in `docs/notes/`. `overleaf_short_YYYY-MM-DD.tex` is the brief version Mina reads. `overleaf_indepth_YYYY-MM-DD.tex` is the full version with the reasoning. Each is copied into its Overleaf project by hand. Name the version and date when citing one. |
| Manuscript figure and slide-size figure | The shared figure set is in `docs/manuscript/figures_overleaf/`. A manuscript figure is exported as PDF and PNG. A slide-size figure is a PNG with the suffix `_slide`. The generator scripts in `docs/manuscript/figure-sources/` draw both from the same saved reports. Reuse this set in a deck before drawing a new figure. |

## Replaced labels

These earlier labels appear in older figures, tables, and notes. Use the current term in new work. The [figure label check](tests/test_figure_labels.py) reads the first column and fails when a figure script in `docs/manuscript/figure-sources/` draws one of them, so keep one label, or several separated by semicolons, in each cell. Keep an earlier label where it quotes a comment, a published name, or a stored key.

| Earlier label | Use instead |
| --- | --- |
| gated head; gated MIL; gated-head | **MIL gated** |
| best single | **validation-selected single**, or **test-selected single** when observed test scores chose it |
| RiNALMo 150M | **RiNALMo Mega** |
| sham; shams | **control**, named by what it changes |
| per-codon gate; per-sequence gate | **position-wise gate**; **sequence-level gate** |
| real gain; real loss; no difference; fusion wins | **interval above zero**; **interval below zero**; **interval includes zero** |
