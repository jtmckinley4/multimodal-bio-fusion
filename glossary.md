# Project glossary

Use this glossary when naming inputs, models, comparisons, and results in notebooks, documentation, slides, and discussions. Use the same wording in chat with collaborators. When a saved key such as `original` is needed for lookup, give the encoder set or fitted model it denotes in that experiment. Use the same names in prose, tables, figures, and legends. Explain unfamiliar terms where the reader first needs them.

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
| ROBIN binding hits and microarray Z-scores | The small-molecule microarray assay supplies two targets for RNA–compound pairs. For the binary task, predict whether the pair was a binding hit and report average precision. For the continuous task, predict the microarray Z-score and report Spearman correlation. |
| Binding label and label evidence | A binding label is the positive or negative class for a pair. Label evidence records how it was assigned. Name the evidence, such as an **observed positive**, a **source-supplied constructed negative**, or a **sampled negative**. A sampled negative can have unobserved binding. |
| Encoder, fusion head, and prediction head | A frozen encoder produces embedding vectors with its pretrained weights held fixed. In BioLangFusion, the fusion head combines the aligned DNA, RNA, and protein vectors. The TextCNN prediction head reads the combined features and produces the task prediction. A single-encoder predictor passes one encoder’s features to the prediction head. |
| Cross-modal multi-head attention and recurrence | In BioLangFusion, cross-modal multi-head attention lets a query at one codon draw on embeddings at other positions and from other modalities. In Coupled Mamba, recurrence carries information forward through a state updated at each codon. Name the operation when explaining how one position can affect another. |
| Linear probe | A fitted linear predictor used to check how well features from a frozen encoder predict a target. The Stage 1 probes use ridge regression. |
| Encoder tokens and embedding vectors | Name the unit the tokenizer reads. RNA-FM produces one embedding vector per nucleotide. mRNA-FM reads a whole codon as one token and produces one vector per codon. When reporting a single encoder’s score, name the encoder and say whether its vectors were pooled if that affects the comparison. |
| Codon grid and codon pooling | A codon grid aligns features by coding-sequence position, with one position per codon. In the RNA-FM region experiment, codon pooling averages the three nucleotide embedding vectors within each coding-region codon, feature by feature. In each untranslated region, it averages groups of up to three nucleotides. A group ends at the region boundary. |
| Pooled representation | State which positions are combined and how. In Partner Tasks, pooled concatenation averages the projected token vectors over valid positions within each partner separately, then joins the two partner vectors side by side. |
| Left and right partner | Partner Tasks files store the two sides of a pair as `left` and `right`. In RPI2241 and NPInter-matched, left is the RNA and right is the protein. In DAP-seq, left is the DNA window and right is the transcription factor. In DAVIS and KIBA, left is the protein and right is the ligand. The protein is therefore `right` in the RNA and DNA tables and `left` in the affinity tables. In prose, tables, and figures, name the molecule, such as **RNA only** for `left_only` on RPI2241 or **protein held out** for `held_out_right`. Keep the stored key when pointing to a file or report field. |
| Input length and truncation | State how many input tokens the model retains after reserving space for special tokens. Under the project's 1,024-token setting, RiNALMo Mega (150M) and ESM-2 150M retain 1,022 sequence tokens. When truncation affects an experiment, report how many inputs exceed the limit. |

For sequence preparation and feature construction, see [From sequences to predictions](docs/methods/sequences-to-predictions.md). For the measured targets and their transformations, see [Data and biological targets](docs/methods/data-and-targets.md).

## Splits and training

| Term | Meaning in this project |
| --- | --- |
| Training, validation, and test sets | Fit the model on the training set, use the validation set to choose the configuration or stopping epoch, and report performance on the test set. In tables, use **Train**, **Validation**, and **Test**. |
| Supplied split and grouped split | A supplied split uses the partition assignments distributed with the dataset. A grouped split assigns whole groups to partitions. State how the groups were defined. Grouped Stability keeps identical normalized nucleotide sequences together. A homology-group split uses its specified sequence-similarity grouping. |
| Held-out examples | State what is unseen during training. In Partner Tasks, use **RNA held out**, **protein held out**, or **both partners held out**. Specify whether the split groups exact sequences, genomic regions, or protein families. |
| Random split of pairs | Pairs are assigned at random, so a molecule can appear with different partners in training and test. When comparing published results, specify whether the paper held out pairs, whole molecules, or groups of related molecules. |
| Random seed | State which operation the seed controls: assigning groups to data splits or cross-validation folds, training the model, or drawing bootstrap samples. Changing a training seed repeats fitting on the same split. Changing a split seed can change the test examples. |
| Hyperparameters and early stopping | Learning rate and batch size are training hyperparameters. A hyperparameter search compares settings using validation performance. With early stopping, validation performance determines when training stops and which epoch's weights are retained. |
| Fit and pilot run | One fit trains one declared predictor for a benchmark, split, and training seed. A pilot run fits a small subset to check execution and estimate runtime. The scientific comparison states how many training seeds and splits contribute to the result. |

## References and controls

| Term | Meaning in this project |
| --- | --- |
| Encoder swap | Name the starting encoders, the replacement, and the components held fixed. For example, the BioLangFusion encoder set uses Nucleotide Transformer v2 100M, RNA-FM, and ESM-2 8M. In the mRNA-FM swap, mRNA-FM replaces RNA-FM while the DNA and protein encoders stay fixed. Group swaps by the modality replaced when presenting several comparisons. |
| Reference | Name both predictors, the benchmark, and the metric when reporting a difference. For example, report the difference in CoV-Vac test Spearman correlation between cross-attention and concatenation using the same three encoders. Distinguish a score reported in a paper from a model fitted in this project. |
| Same-input concatenation | The concatenation reference using the same encoder combination and input preparation as the alternative fusion head. Comparing against it asks how the heads perform on the same inputs. |
| Single encoder selected on validation data | Name the winner and how it was chosen. On CoV-Vac, RNA-FM alone had the highest validation score among the eligible single-encoder predictors for the BioLangFusion encoder set. After RNA-FM was replaced with mRNA-FM, ESM-2 8M alone had the highest validation score. In this three-seed gate comparison, seed-0 validation fixes the choice and each training seed uses its corresponding fit for test scoring. If test scores determined the choice, state that and describe the comparison as exploratory. |
| Single-encoder comparison | State which encoders were eligible during selection: the encoders in one combination or all encoders evaluated for the benchmark. Name the model selected in either case. |
| Anchor and skip path | An anchor is the starting point kept when adding auxiliary input. In Anchor Correction it is a fitted single-encoder predictor whose predictions are corrected. In Anchor Cross-Attention it is an encoder stream that queries the auxiliary streams. The skip path passes the projected anchor features directly to the predictor alongside the attention updates. The **projected anchor-only control** is fitted with the same preparation and the anchor as its sole stream. For the single encoder chosen on validation data, name the encoder and describe the input positions its fitted predictor used. |
| Training-label baseline and partner reassignment | In Partner Tasks, the **training-label baseline** uses partners’ training labels to score a pair. For binding, the **degree baseline** multiplies the partners’ smoothed positive-label rates. For affinity, the baseline averages their smoothed mean training targets. The **partner-reassignment control** keeps one partner fixed, substitutes another partner, and checks how the same fitted model’s score changes. |
| Single-partner model and fusion model | In Partner Tasks, a **single-partner model** reads one side of the pair. Name it by its molecule, such as **RNA only**, **DNA only**, **protein only**, or **ligand only**. The stored keys are `left_only` and `right_only`. A **fusion model** reads both sides: **pooled concatenation** (`concat`), **bilinear** (`bilinear`), **cross-attention** without gates (`cross_attention`), and **interleaved Mamba** (`interleaved_mamba`). **Interleaved Mamba** also names the GTEx aggregation, which reads the pilot's three streams in turn through one recurrence because they share no position. Use **aggregation** for a model that joins streams of unrelated lengths and **fusion head** for one that joins streams on a shared grid. A fusion gain is a fusion model minus a named single-partner model on the same test pairs. Show both single-partner models and the training-label baseline beside it. |
| Matched reference | A reference fitted here because the published or pilot panel does not supply one for that comparison. The GTEx pilot's six-row ablation has no RNA with protein row, so the cross-attention fit for that row is a matched reference, fitted at the same seeds and settings as the model it is subtracted from. Name a reference as matched wherever a comparison would otherwise be read as resting on a published number that does not exist. [ADR 0009](adr/0009-fit-the-matched-reference-or-say-the-comparison-has-none.md) requires it. |

## Scores and uncertainty

| Term | Meaning in this project |
| --- | --- |
| Test score and test score difference | A test score is performance on the test split. A difference states the direction of subtraction, usually **predictor minus reference**. For a higher-is-better metric, a positive difference favors the predictor. |
| Percent and percentage points | An accuracy of 0.58 is **58%**. Compared with 55% accuracy, that is a gain of **3 percentage points (pp)**. Correlation and AUROC differences use their own metric scales. |
| AUROC and AUPRC | AUROC summarizes how well predictions rank positives above negatives. AUPRC summarizes the precision–recall tradeoff. Partner Tasks computes **average precision (AP)** for its AUPRC column. |
| 95% paired bootstrap interval | Resample the test groups with replacement, using the same draw for both fitted models. For each draw, compute the difference in test scores, averaging the differences across training seeds for a multi-seed result. Name both models, the metric, and the number and type of groups resampled. Report whether the interval lies above zero, lies below zero, or includes zero. If it was never calculated, write **interval not computed**. [Group-count reporting](adr/0008-state-resampled-groups-beside-every-paired-interval.md). |
| Variation across training seeds | Use **SD of test scores across training seeds** for variation in individual predictor scores and **SD of differences across training seeds** for variation in predictor-minus-reference differences. A **training-seed range (min–max)** spans the lowest and highest observed test scores or differences across the fitted seeds. Label figure whiskers with the quantity they show, such as the training-seed range or a 95% paired interval. The test units and split stay fixed when comparing training seeds. Use **SD across split assignments** when the split seeds change which groups belong to each partition. |

## Experiment and model names

For experiment steps and their lettered configurations, see [Mina's protocol and the notebook map](Code/stage4/README.md#organize-the-preparation-notebooks-around-questions).

- **Encoder names.** Give the checkpoint name and parameter count together on first mention or in a size comparison. Use **RiNALMo Mega (150M)** for the released Mega checkpoint. The authors call this configuration **RiNALMo-150M** in the paper and report 148 million parameters; 150M is its rounded size. RNA-FM and mRNA-FM are distinct models, as are RNAErnie and ERNIE-RNA. [RiNALMo paper](docs/literature/papers/supporting/RiNALMo.pdf) and [authors' checkpoint list](https://github.com/lbcb-sci/RiNALMo#pre-trained-models).
- **Fusion heads and gates.** Use the experiment’s names, such as **concatenation**, **MIL gated**, and **cross-attention**. A sequence-level gate uses one weight per stream or update for a sequence. A position-wise gate can vary that weight across positions. Say what is being weighted and use **independent sigmoid gates** for the designs that use them. **MIL gated** is BioLangFusion’s sequence-level gate. A softmax makes the stream weights compete and sum to one, and an entropy term in the loss favors concentrated weights. Independent sigmoid gates give each stream its own weight between 0 and 1 with no competition. **Gate collapse** means the softmax puts nearly all weight on one stream.
- **Coupled Mamba.** Use **No recurrence**, **Separate recurrence**, and **Shared recurrence** for the three designs. These describe what the fusion head carries between codons. **Interleaved Mamba** is the Partner Tasks model name. See [Coupled Mamba](Code/stage3/README.md#coupled-mamba-establish-the-adapted-reference-and-controls) and [Partner Tasks](Code/stage4/partner_tasks.ipynb). The fit keys are `mamba_bottleneck` (No recurrence), `uncoupled_mamba` (Separate recurrence), and `coupled_mamba` (Shared recurrence). The project’s implementation is an **adapted reference**. It differs from the paper’s Coupled Mamba in using a mean for the shared state, a codon-grid time axis, and a smaller state size and layer count. Say **the paper’s Coupled Mamba** for the published model and its reported scores.
- **Alignment.** Name the specific claim. **Biological correspondence** relates inputs, such as a coding sequence and its translation. **Representation agreement** concerns numerical features. To test whether the features help when combined, compare fusion with the specified single-encoder model on the same test examples. See the [Stage 2 definition](README.md#stage-2-defining-alignment).

## Saved results

| Term | Meaning in this project |
| --- | --- |
| Embedding cache and cache shard | An embedding cache stores encoder outputs for reuse. A shard is one portion of that cache. A **checkpoint** stores model parameters. |
| Completed fits and saved predictions | Report how many expected model fits have saved results and how many include predictions for individual test examples. State the benchmarks and training seeds counted. |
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
| best single; validation-selected single | Name the encoder, for example **RNA-FM alone**, and state whether validation or test scores determined the choice. |
| native token resolution; native single | Name the encoder and its unit, such as **RNA-FM alone, one embedding vector per nucleotide**. |
| Bottleneck Mamba | **No recurrence** (saved fit key: `mamba_bottleneck`). |
| RiNALMo 150M | **RiNALMo Mega (150M)** for the checkpoint used here. Preserve **RiNALMo-150M** when citing the model by its published name. |
| sham; shams | **control**, named by what it changes |
| per-codon gate; per-sequence gate | **position-wise gate**; **sequence-level gate** |
| real gain; real loss; no difference; fusion wins | **interval above zero**; **interval below zero**; **interval includes zero** |
