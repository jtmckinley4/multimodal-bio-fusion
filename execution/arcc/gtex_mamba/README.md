# GTEx interleaved Mamba fits on Newton

This recipe answers the Overleaf comment asking whether the state-space aggregation that the region-aware benchmarks use also helps the GTEx expression task. It refits the frozen pilot with [`InterleavedMambaAggregator`](../../../Code/shared_code/fusion/isoformer_mamba.py) in place of the pilot's cross-attention aggregator, on four selections of the pilot's three streams at three training seeds, with one matched cross-attention reference: **fifteen fits in fifteen training jobs, after one extraction job**.

Follow the [shared Newton guide](../README.md) for account access, binary file transfer, Conda, Slurm allocation and monitoring. This page gives the experiment-specific inputs and commands.

## Why this aggregation and not the coupled one

The two Mamba designs differ in what they assume about position, and the inputs decide which applies. On the region-aware benchmarks the RNA and protein streams align position by position after codon pooling, so a shared recurrence can read both at one position in one step. The GTEx pilot's streams do not align: the DNA window, the transcript and the protein are three different lengths over three different coordinate systems, and no position of one corresponds to a position of another. Interleaving reads each stream's own sequence in turn and mixes them through the recurrence's state instead of through a shared position, which is what an unaligned set of streams allows.

## What each job fits

A job is one stream selection at one training seed. Every job keeps the pilot's batch schedule: all three streams set the batch cost and the evaluation order even when fewer are materialized, so a score difference is the aggregation and the stream set rather than the batching.

| Variant | Streams read | Fits |
| --- | --- | --- |
| `dna+rna+prot@interleaved_mamba` | DNA, RNA, protein | 3 |
| `dna+rna@interleaved_mamba` | DNA, RNA | 3 |
| `dna+prot@interleaved_mamba` | DNA, protein | 3 |
| `rna+prot@interleaved_mamba` | RNA, protein | 3 |
| `rna+prot` | RNA, protein, through the pilot's cross-attention aggregator | 3 |

The last row is a reference rather than a new design. The pilot's own six-row ablation fitted DNA, RNA, protein, DNA with protein, DNA with RNA and all three, so three of the four stream sets above already have a cross-attention score at these seeds and this one does not. An aggregation comparison without its matched reference is a score with nothing to subtract, so that row is fitted here with the pilot's aggregator, and a variant name with no `@` suffix is what selects it.

The three-stream row comes first because it is the row the pilot's own comparison turns on. The three pairs are what make an aggregation claim readable: an aggregation that only helps when a particular stream is present is a claim about that stream, not about the aggregation.

The fit settings are the pilot's, unchanged: batch size 16 as a ceiling, up to 500 epochs, a 5% validation holdout drawn from the training rows, the 300M-cell batch budget and eight attention heads in the cost model. The cross-attention fits that these are compared against are the completed pilot fits at the same seeds.

## Inputs on Newton

The upload folder carries the published pilot table, `datasets/GTEx_pilot.csv`: 2,000 transcripts and their thirty tissue columns. **It does not carry token caches, because the pilot's caches are not in this repository** (`Code/*/embeddings/` is untracked). The extraction job builds them, which is why this recipe can run on a machine that has never seen the pilot.

Stage the two frozen encoders in the Hugging Face hub cache before submitting; extraction runs offline. Run these on Newton itself, because this hub client keeps downloaded files in a shared `blobs` folder and a `models--*` folder copied from another machine arrives with broken links.

```bash
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
hf download InstaDeepAI/nucleotide-transformer-v2-100m-multi-species \
  --revision f34324c6fde36a4f635f0f1f06cac5d25acd6798 \
  config.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors
hf download facebook/esm2_t30_150M_UR50D --revision a695f6045e2e32885fa60af20c13cb35398ce30c \
  config.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors
```

The nucleotide revision is the one in the encoder registry. The registry pins no revision for ESM-2 150M, so this uses the commit the RPI2241 extraction pinned, which is the same protein weights every other recipe in this folder reads; a GTEx protein stream from different weights would not be comparable with them.

| Stream | Encoder | Crop | Context |
| --- | --- | --- | --- |
| DNA | `ntv2_100m` | kept whole | 2,048 tokens |
| RNA | `ntv2_100m` | 12,000 nt, 3' suffix kept | 2,048 tokens |
| Protein | `esm2_150m` | 1,022 residues, N-terminal prefix kept | 1,022 tokens |

Which end a crop keeps is a decision about the biology, so the crops are the pilot's and are declared in the launcher rather than defaulted in shared code. The token budget is checked before an encoder loads, so a crop too long for its encoder fails in a second rather than an hour into a GPU job.

## Prepare the local upload folder

On your computer, open a terminal at the repository root. Preview the package by omitting `--destination`, or create a new upload folder beside the repository:

```powershell
python -B execution/arcc/prepare.py gtex_mamba --destination "../ARCC GTEx Mamba Newton"
```

## Upload and verify on Newton

Upload the folder's contents in binary mode to a new workspace:

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal-fusion/gtex-mamba-newton"
```

Follow [Set up your Newton session](../README.md#set-up-your-newton-session), enter this workspace, and check the uploaded sources on the login node:

```bash
cd "$ARCC_PROJECT_ROOT"
python -B run_gtex_mamba.py --verify-only
```

## Extract the caches, once

Replace `PARTITION`, `QOS`, `CPUS`, `MEMORY` and `WALLTIME` with the approved values; memory needs units. This job needs the GPU, because it runs both frozen encoders over all 2,000 rows:

```bash
mkdir -p outputs/logs
job_options=(--account="${ARCC_ACCOUNT:?}" --partition=PARTITION --qos=QOS
  --cpus-per-task=CPUS --mem=MEMORY --time=WALLTIME)
EXTRACT_JOB=$(sbatch --parsable "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --job-name=gtex-extract newton_gtex_mamba.sbatch --extract)
EXTRACT_JOB=${EXTRACT_JOB%%;*}
echo "$EXTRACT_JOB"
```

It writes `inputs/gtex_caches/gtex_pilot/{dna_ntv2_100m,rna_ntv2_100m,prot_esm2_150m}/` and records the pilot table's checksum, the crops, the GPU and the package versions in `inputs/gtex_caches/extraction.json`. Extraction is resumable: a job that stops and is submitted again reads the complete shards back rather than re-embedding them, and a second `--extract` after it finishes loads no encoder at all. Only an extraction that matches the recorded sources and runtime may resume, and a training job accepts only a completed one.

Confirm it before training:

```bash
sbatch "${job_options[@]}" --dependency="afterok:${EXTRACT_JOB:?}" \
  --job-name=gtex-verify newton_gtex_mamba.sbatch --verify-inputs
```

## Train

Start with one fit to time the recipe, the three-stream variant at seed 0:

```bash
sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --dependency="afterok:${EXTRACT_JOB:?}" --job-name=gtex-pilot \
  newton_gtex_mamba.sbatch --variant "dna+rna+prot@interleaved_mamba" --seed 0
```

Then submit the fifteen rows of [`batches.tsv`](batches.tsv) as a job array. Rows 0 to 2 are the three-stream variant, 3 to 5 DNA and RNA, 6 to 8 DNA and protein, 9 to 11 RNA and protein, and 12 to 14 the matched cross-attention reference:

Set `GTEX_MAX_CONCURRENT` to the number of H100s this array may hold at once, taking the other recipes' arrays into account.

```bash
sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --dependency="afterok:${EXTRACT_JOB:?}" --array="0-14%${GTEX_MAX_CONCURRENT:?}" \
  --job-name=gtex-train newton_gtex_mamba.sbatch
```

A job that stops can be submitted again: a completed fit is read back and not retrained.

## Outputs

Each fit writes to `outputs/gtex-mamba-newton/`: one JSON with its per-row test predictions, a weights file beside it, and `run-inputs.json`, which binds every job of the run to one source snapshot, one pilot table and one extraction. A fit file is named for the pilot, the variant and the seed, such as `gtex_pilot__dna+rna+prot--interleaved_mamba__budget300M__seed0.json`.

## Reading the result

The claim this recipe can support is narrow, and worth stating before the numbers arrive. The pilot is 2,000 transcripts with a fixed train and test split, so a difference between two aggregations on it is one split's worth of evidence, not a held-out replication. The aggregation changes while the frozen encoders, the crops, the batch schedule and the tissue targets stay fixed, which is what makes the comparison an aggregation comparison; it is also what keeps it from saying anything about whether different encoders or a longer DNA window would matter more.

The local route is [`Code/stage3/gtex_interleaved_mamba.ipynb`](../../../Code/stage3/gtex_interleaved_mamba.ipynb), which reads returned fits by default and calls this same shared code. The notebook and this recipe are two front ends on one implementation, so a number from either can be set beside the other.
