# Anchor correction on E. coli, the logit form, on Newton

This recipe runs Step 2 of the Biological Fusion Plan on the one classification benchmark, E. coli protein production: can the other encoders correct the validation-selected single? It covers two encoder sets at three training seeds, **90 fits in six jobs**. Each job fits one final anchor, five out-of-fold anchors and nine correctors.

Follow the [shared Newton guide](../README.md) for account access, binary file transfer, Conda, Slurm allocation and monitoring. This page gives the experiment-specific inputs and commands. Repository-relative links in a copied README refer to the maintained checkout.

## Why E. coli has its own recipe

The regression benchmarks use [Anchor Correction](../../../Code/stage4/anchor_correction.ipynb): a corrector learns the anchor's error and the prediction is the anchor plus that correction. E. coli has three classes, so there is no single error to subtract. Step 2 gives the form to use instead: the anchor's three class logits stay fixed, a corrector that reads only the other encoders outputs three logits, the two are added, and the sum is trained with cross-entropy on the class labels. [`logit_correction.py`](../../../Code/shared_code/fusion/logit_correction.py) implements it.

It is a separate module because every saved regression fit records a hash of the regression code, so extending that file would make the notebook refuse the evidence already reported. It trains its own anchors from the token caches and reads no earlier fit, so it runs from any workspace that has the caches.

## What each job fits

| Fit | Count | What it is |
| --- | --- | --- |
| Final anchor | 1 | The validation-selected single with its TextCNN, fitted on the training split and stopped on validation. Its logits are the fixed part on validation and test rows. |
| Out-of-fold anchors | 5 | The same model fitted on four of five group-aware folds of the training split, predicting the fifth. Identical sequences share a fold. Their logits are the fixed part on training rows, so no corrector learns from an anchor that saw the row. |
| Correctors | 9 | Each of the other two encoders alone, and both together, under three inputs: the real ones, another row's (`shuffle`), and Gaussian features with each feature's training mean and spread (`random`). |

A gain counts only if the real corrector is above the anchor and above both controls.

| Encoder set | Launcher argument | Anchor | Auxiliary encoders |
| --- | --- | --- | --- |
| BioLangFusion's encoders | `original` | ESM-2 8M | Nucleotide Transformer v2 100M, RNA-FM |
| With mRNA-FM for RNA | `mrnafm` | mRNA-FM | Nucleotide Transformer v2 100M, ESM-2 8M |

The anchor of each set is the validation-selected single the gate and anchor studies recorded. It is declared in the launcher and not reselected. The fit settings are the trainer's defaults with 100 channels and Equation 1, as in the reference fits.

## Inputs on Newton

The upload folder carries the E. coli CSV. Point `ARCC_CACHE_ROOT` at an embeddings directory that holds `ecoli_proteins/` with `ntv2_100m`, `rnafm`, `mrnafm` and `esm2_8m`, each with `meta.json` and every recorded shard. The caches the [prediction-head recipe](../prediction_heads/README.md) extracted are these.

## Prepare, upload and check

On your computer, at the repository root:

```bash
python -B execution/arcc/prepare.py logit_correction --destination "../ARCC Logit Correction Newton"
```

Upload that folder to Newton as `~/multi-modal-fusion/logit-correction-newton`. On Newton, with the shared environment active:

```bash
cd ~/multi-modal-fusion/logit-correction-newton && export ARCC_PROJECT_ROOT="$PWD"
export ARCC_CACHE_ROOT="$HOME/multi-modal-fusion/prediction-heads-newton/inputs/embeddings"
mkdir -p outputs/logs
python -B run_logit_correction.py --verify-only
```

## Submit

```bash
job_options=(--account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal --exclude=evc46 \
  --cpus-per-task=4 --mem=64G --time=12:00:00 --gres=gpu:nvidia_h100_pcie:1)
PREFLIGHT_JOB=$(sbatch --parsable "${job_options[@]}" newton_logit_correction.sbatch --verify-inputs)
sbatch "${job_options[@]}" --dependency="afterok:${PREFLIGHT_JOB%%;*}" --array="0-5%3" \
  newton_logit_correction.sbatch
```

Rows 0 to 2 are the original set at seeds 0 to 2 and rows 3 to 5 the mRNA-FM set. A job that is resubmitted reads its completed fits back and fits only what is missing. For one set and seed alone: `newton_logit_correction.sbatch --set original --seed 0`.

## What comes back

Each fit writes one record under `outputs/logit-correction-newton/<set>/` with its test logits, beside the `run-inputs.json` that pins the caches, settings and source snapshot. No weights are saved. Download the records into `Code/stage4/results/newton_logit_correction/`. `logit_correction.paired_gain` gives the accuracy gain of a corrector over the anchor with a paired interval over test sequence groups, seeds averaged inside each draw. No reading notebook exists yet.
