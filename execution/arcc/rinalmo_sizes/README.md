# RiNALMo Micro and Giga on E. coli

This recipe fits the two RiNALMo sizes the project had not used, beside the Mega checkpoint the encoder swaps fitted. Each size runs alone, MIL gated and concatenated with BioLangFusion's DNA and protein encoders, at three training seeds: **18 fits in six training jobs**. It answers Mina Basirat's comment on the December 1 deck: test RiNALMo Micro in fusion, test RiNALMo Giga as a single encoder, then update the E. coli panel with Mega and Giga.

Follow the [shared Newton guide](../README.md) for account access, binary file transfer, Conda, Slurm allocation and monitoring. This page gives the experiment-specific inputs and commands.

## What each job fits

A job is one RiNALMo size at one training seed, and it fits three models.

| Arm | Launcher name | What it reads |
| --- | --- | --- |
| RNA encoder alone | `unimodal:rna` | That RiNALMo size on its own tokens |
| MIL gated | `mil` | Nucleotide Transformer v2 100M, that RiNALMo size and ESM-2 8M |
| Concatenation | `concat` | The same three encoders |

| Size | Registry key | Checkpoint | Parameters | Layers | Width |
| --- | --- | --- | --- | --- | --- |
| Micro | `rinalmo_micro` | `multimolecule/rinalmo-micro` | 33M | 12 | 480 |
| Mega, already fitted | `rinalmo` | `multimolecule/rinalmo-mega` | 148M | 30 | 640 |
| Giga | `rinalmo_giga` | `multimolecule/rinalmo-giga` | 651M | 33 | 1280 |

The sizes are the model cards' figures. All three share one tokenizer and the 1,022-token limit, so the E. coli inputs do not change.

Mina asked for Micro in fusion and Giga alone. Both sizes run all three arms because the three fits of a job share one set of caches, and the full grid lets each size be read the way Mega is.

The fit settings match the Mega fits of the encoder swaps: Adam with learning rate `0.00003` and weight decay `0.00001`, batch size 32, early stopping on validation with patience 20, 100 channels, Equation 1's transposed convolution, and an entropy weight of `0.01` on the MIL gated head only.

## Inputs on Newton

The upload folder carries the E. coli CSV. The token embeddings are built on Newton by this recipe. Stage the four checkpoints in the Hugging Face cache on the login node first, since compute nodes may not reach the network:

```bash
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
hf download InstaDeepAI/nucleotide-transformer-v2-100m-multi-species --revision f34324c6fde36a4f635f0f1f06cac5d25acd6798 --max-workers 1
hf download facebook/esm2_t6_8M_UR50D --max-workers 1
hf download multimolecule/rinalmo-micro --revision ad782877b5a334ebf7b6b9854a76837fabb25deb --max-workers 1
hf download multimolecule/rinalmo-giga --revision 2a71f6f98fb41dd2e6542a5e131d3778111d1468 --max-workers 1
```

`--extract` embeds the packaged E. coli rows into `ARCC_CACHE_ROOT`, four caches in one GPU job, through the shared extractor that writes the fingerprint and checksums a fit requires:

```text
$ARCC_CACHE_ROOT/
  ecoli_proteins/{ntv2_100m,rinalmo_micro,rinalmo_giga,esm2_8m}/
```

A complete cache is read back and not rebuilt, and an interrupted extraction resumes from its finished shards, so the job can be submitted again. The DNA and protein caches built here are a fresh extraction, not the ones the Mega fits read; the encoders and revisions are the registry's, but the two sets of embeddings were produced by separate runs. The Giga cache is the largest, at twice Mega's width; check the storage quota before extraction.

## Prepare the local upload folder

On your computer, open a terminal at the repository root. Preview the package by omitting `--destination`, or create a new upload folder beside the repository:

```bash
python -B execution/arcc/prepare.py rinalmo_sizes --destination "../ARCC RiNALMo Sizes Newton"
```

Upload its contents to `~/multi-modal-fusion/rinalmo-sizes-newton/`. To send a later source change, point `--update` at the same folder with `--apply`, then upload again.

## Verify, extract and train

In the Newton workspace, with the shared environment active:

```bash
cd ~/multi-modal-fusion/rinalmo-sizes-newton && export ARCC_PROJECT_ROOT="$PWD"
export ARCC_CACHE_ROOT="$PWD/inputs/embeddings"
python -B run_rinalmo_sizes.py --verify-only && mkdir -p outputs/logs

job_options=(--account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal
  --cpus-per-task=4 --mem=64G --time=24:00:00 --gres=gpu:nvidia_h100_pcie:1)
EXTRACT_JOB=$(sbatch --parsable "${job_options[@]}" newton_rinalmo_sizes.sbatch --extract)
sbatch "${job_options[@]}" --dependency="afterok:${EXTRACT_JOB%%;*}" --array="0-5" \
  newton_rinalmo_sizes.sbatch
```

The array's task index is a row of [`batches.tsv`](batches.tsv), counted from zero: rows 0 to 2 are Micro at seeds 0 to 2, and rows 3 to 5 are Giga. After extraction, `python -B run_rinalmo_sizes.py --verify-inputs --cache-root "$ARCC_CACHE_ROOT"` checks both sizes' rows and caches without fitting.

A job that stops early can be submitted again with the same options. Completed fits are read back and not repeated, and an interrupted fit resumes from its checkpoint.

## Results

Fits are written to `outputs/rinalmo-sizes-newton/<size>/`, one JSON per fit with its test predictions, beside a `run-inputs.json` that binds the size's three seed jobs to one set of sources, caches and package versions. The file names follow the encoder swaps: `ecoli_proteins__<arm>__lambda<entropy>__ch100__equation__seed<N>.json`.

The comparison Mina asked for reads these beside the Mega fits. Micro fused against Mega fused shows whether the fusion score depends on RiNALMo's size or mostly on the DNA and protein streams. Giga alone against mRNA-FM alone shows whether size can stand in for pretraining on coding sequences. Until the fits return and are read with paired intervals over the same test rows, neither question has an answer.
