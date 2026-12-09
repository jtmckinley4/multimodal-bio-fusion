# Prediction-head fits on Newton

This recipe tests whether the TextCNN prediction head limits what fusion can show. It refits five rows of the headline table with the TextCNN replaced by four other prediction heads, at three training seeds: **216 fits in fifteen training jobs**. It follows Mina Basirat's prediction-head plan of December 6, 2026, kept at [`docs/planning/Prediction_Head_Research_Plan (v4).docx`](../../../docs/planning/Prediction_Head_Research_Plan%20(v4).docx).

Follow the [shared Newton guide](../README.md) for account access, binary file transfer, Conda, Slurm allocation and monitoring. This page gives the experiment-specific inputs and commands. The heads are defined in [`prediction_heads.py`](../../../Code/shared_code/fusion/prediction_heads.py).

## What each job fits

A job is one benchmark set at one training seed. It fits every head on the fused model and on each single encoder, so that a head which helps fusion can be told apart from a head which helps every input.

| Set | Encoders | Fused model | Single encoders fitted | Fits per seed |
| --- | --- | --- | --- | --- |
| `ecoli_proteins` | BioLangFusion's own | Concatenation | DNA, RNA, protein | 16 |
| `ecoli_proteins_mrnafm` | mRNA-FM in the RNA slot | Concatenation | RNA | 8 |
| `cov_vac_degradation` | BioLangFusion's own | Cross-attention | DNA, RNA, protein | 16 |
| `fungal_expression` | BioLangFusion's own | Cross-attention | DNA, RNA, protein | 16 |
| `mrna_stability` | BioLangFusion's own | Concatenation | DNA, RNA, protein | 16 |

The fused model of each set is the fusion head with the highest score in that row of the headline table. The mRNA-FM set shares its DNA and protein encoders with the E. coli set, so those two single-encoder fits are not repeated.

| Head | Launcher name | What it changes |
| --- | --- | --- |
| H5 | `attention_pooling` | A network per position, four learned queries that each summarize the sequence, and the mean of the input as a skip path |
| H1 | `textcnn_mean` | The TextCNN with mean pooling in place of max pooling |
| H1 | `textcnn_mean_max` | The TextCNN with the mean and the max concatenated |
| H4 | `mean_readout` | The mean over positions read by one hidden layer, with no convolution |

Heads are fitted in that order within a job, which is the plan's priority order. The TextCNN itself (H0) is not refitted: its scores are the completed Newton reference fits at the same seeds, under the same settings. Each replacement head is sized to the TextCNN's parameter count at the same input width.

The fusion and the prediction head are trained together, as in every existing fit. The plan's Stage A, a head trained on a frozen and already trained fusion, is a different protocol and is not what this recipe runs.

The fit settings match the completed Newton reference fits: Adam with learning rate `0.00003` and weight decay `0.00001`, batch size 32, early stopping on validation with patience 20, 100 channels, and Equation 1's transposed convolution.

## Inputs on Newton

The upload folder carries the four benchmark CSVs. The token embeddings stay on Newton and are read in place. Point `ARCC_CACHE_ROOT` at the embeddings directory used for the encoder swaps; it needs these thirteen folders:

```text
$ARCC_CACHE_ROOT/
  ecoli_proteins/{ntv2_100m,rnafm,esm2_8m,mrnafm}/
  cov_vac_degradation/{ntv2_100m,rnafm,esm2_8m}/
  fungal_expression/{ntv2_100m,rnafm,esm2_8m}/
  mrna_stability/{ntv2_100m,rnafm,esm2_8m}/
```

If no such directory is readable, the recipe builds one. `--extract` embeds the packaged benchmark rows into `ARCC_CACHE_ROOT`, thirteen caches in one GPU job, through the shared extractor that writes the fingerprint and checksums a fit requires. Stage the four checkpoints in the Hugging Face cache on the login node first, since compute nodes may not reach the network:

```bash
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
hf download InstaDeepAI/nucleotide-transformer-v2-100m-multi-species --revision f34324c6fde36a4f635f0f1f06cac5d25acd6798
hf download multimolecule/rnafm
hf download multimolecule/mrnafm
hf download facebook/esm2_t6_8M_UR50D

export ARCC_CACHE_ROOT="$ARCC_PROJECT_ROOT/inputs/embeddings"
EXTRACT_JOB=$(sbatch --parsable "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --job-name=heads-extract newton_prediction_heads.sbatch --extract)
EXTRACT_JOB=${EXTRACT_JOB%%;*}
```

A complete cache is read back and not rebuilt, and an interrupted extraction resumes from its finished shards, so the job can be submitted again. Add `--dependency="afterok:$EXTRACT_JOB"` to the training array to queue both at once. Caches built here are a fresh extraction, not the ones the reference TextCNN fits read; the launcher checks each against the packaged rows, and the encoders and revisions are the registry's, but the two sets of embeddings were produced by separate runs.

Each cache must carry the ordered-input fingerprint and shard checksums written at extraction. The launcher compares that fingerprint with the rows in the packaged CSV and hashes every shard against its checksum before a fit starts.

## Prepare the local upload folder

On your computer, open a terminal at the repository root. Preview the package by omitting `--destination`, or create a new upload folder beside the repository:

```powershell
python -B execution/arcc/prepare.py prediction_heads --destination "../ARCC Prediction Heads Newton"
```

## Upload and verify on Newton

Upload the folder's contents in binary mode to a new workspace. The example destination is separate from the other workspaces:

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal-fusion/prediction-heads-newton"
export ARCC_CACHE_ROOT="$HOME/multi-modal-fusion/encoder-swaps/Code/stage3/embeddings"
```

Follow [Set up your Newton session](../README.md#set-up-your-newton-session), enter this workspace, and check the uploaded sources:

```bash
cd "$ARCC_PROJECT_ROOT"
python -B run_prediction_heads.py --verify-only
```

Then check the rows and caches through the Slurm wrapper on a compute node. Replace `PARTITION`, `QOS`, `CPUS`, `MEMORY` and `WALLTIME` with the approved values; memory needs units:

```bash
sbatch --partition=PARTITION --qos=QOS --cpus-per-task=CPUS --mem=MEMORY --time=WALLTIME \
  newton_prediction_heads.sbatch --verify-inputs
```

## Train

Start with one small fit to time the recipe, the H5 head on the fused E. coli model at seed 0:

```bash
sbatch --partition=PARTITION --qos=QOS --gres=gpu:1 --cpus-per-task=CPUS --mem=MEMORY --time=WALLTIME \
  newton_prediction_heads.sbatch --set ecoli_proteins --seed 0 --head attention_pooling --arm concat
```

Then submit the fifteen rows of [`batches.tsv`](batches.tsv) as a job array. Rows 0 to 5 are the two E. coli sets, 6 to 8 CoV-Vac, 9 to 11 fungal expression and 12 to 14 mRNA stability, which is the largest:

```bash
sbatch --array=0-14 --partition=PARTITION --qos=QOS --gres=gpu:1 --cpus-per-task=CPUS --mem=MEMORY --time=WALLTIME \
  newton_prediction_heads.sbatch
```

A job that stops can be submitted again: completed fits are read back and not retrained. To run only the first-priority head everywhere, add `--set NAME --seed N --head attention_pooling` in place of the array.

## Outputs

Each set writes to `outputs/prediction-heads-newton/<set>/`: one JSON per fit with its per-row test predictions, a weights file beside it, and `run-inputs.json`, which binds the set's three seed jobs to one source snapshot, dataset and set of caches. A fit file is named for the benchmark, the arm, the head and the seed, such as `ecoli_proteins__concat__head-attention_pooling__lambda0.0__ch100__equation__seed0.json`.

## The plan's ablations of H5

Four of them, each changing one thing against `attention_pooling`: one query instead of four, no mean skip, the plain softmax without the Set Transformer block, and independent sigmoid weights in place of that softmax. The last is the plan's non-competing variant, and it is the one to read first: a softmax makes positions compete for a fixed total weight, and competition over modalities is what collapsed this project's gated head, so the question is whether the same thing happens over positions. All four are matched to the TextCNN's parameter count at the plan's hidden sizes, 260 for one query, 251 without the skip, and 300 for both softmax-free forms.

They run on `mrna_stability` only, not on all five sets. The plan asks for the heads to be prioritized "on one named task with a weak fusion gain", and on the exact-sequence-grouped stability split no head beats its validation-selected single, which is that task. Running them everywhere would take the schedule past 400 fits to answer one question. The set is declared as `ABLATION_SET` in the launcher, and it is Mina's to move.

The ablations come after the plan's four heads inside the job, so a job that runs out of walltime has finished the priority order first and a resubmission reads those fits back rather than repeating them. The three `mrna_stability` rows of `batches.tsv` therefore carry 32 fits each rather than 16, and the schedule totals 264.

## Stage A, the frozen fusion

Every fit this recipe produces is the plan's Stage B: the fusion and the head train together, so a head that scores higher may have pulled the fusion with it. Stage A holds the fusion still and trains each head on one fixed fused representation, which is the comparison the plan puts first. [`frozen_heads.py`](../../../Code/shared_code/fusion/frozen_heads.py) is that code: `representation` returns the vector per position that a prediction head reads, `represent_splits` computes it once for every head to read, and `run_stage_a` writes one result per head in the shape this recipe writes, so the fusion-gain report reads both stages and they can be set side by side.

It needs a trained fusion, which means the `.checkpoint` file a fit writes beside its result JSON. **`.gitignore` excludes `*.checkpoint`, so those files have to be kept and returned from Newton deliberately.** Without them Stage A means refitting the fusion from scratch. Each Stage A result records the checkpoint's name and SHA-256 and carries `stage: "A"`, so it can never be read as a jointly trained fit.

## What the comparison needs afterward

[`prediction_head_report.fusion_gain`](../../../Code/shared_code/fusion/prediction_head_report.py) computes it from the returned fits. For each head it reports Δ(H), the fused score minus the single-input arm, and I(H), that benefit minus the same benefit under the TextCNN, with a 95% interval on I(H) resampled over groups of test rows and the three seeds averaged inside each draw. `gain_rows` flattens the result into one row per head.

Three things about it are worth knowing before reading a number it produces.

The reference single is chosen once, from the saved seed-zero validation scores, and then held fixed. Mina's plan writes Δ with a maximum over the RNA and the protein single and its own code carries the reason: taking that maximum inside the bootstrap re-selects the winner in every draw, because the draw that favors one single is the draw that reports it, and Δ comes out too large. Each head chooses its own reference, and the choice is recorded beside every number that depends on it.

DNA is reported but sits outside the plan's Δ. The plan maximizes over RNA and protein, and these sets fit a DNA single as well, at Julian's request. Both are kept: the primary Δ uses the plan's two candidates and a second one over all three is recorded as exploratory. A fusion gain measured against a weaker reference is a larger number about a weaker claim, so neither stands in for the other.

Nothing partial is averaged. Every head needs every arm at every seed or the report refuses and names what is missing, because a gain selected at one seed can average to a tie.

Two pieces of the plan still need the returned evidence rather than code. Its Stage A freezes the encoders **and the fusion** and trains every head on one cached fused representation; every fit here is its Stage B, which trains them together. Stage A therefore needs the fusion checkpoints, and `.gitignore` excludes `*.checkpoint`, so those weights have to be kept and returned deliberately or Stage A means refitting. The plan also asks for the attention entropy per sequence beside the scores: `AttentionPoolingHead.collect_attention` records it through [`attention_spread`](../../../Code/shared_code/fusion/prediction_heads.py), which needs a diagnostic pass over the returned weights and is not part of a training job.
