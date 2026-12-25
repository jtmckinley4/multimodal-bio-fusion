# Interleaved Mamba variants on the RNA and protein table, on Newton

This recipe fits four variants of interleaved Mamba on `npinter-matched`, the larger RNA with binding protein table, on its three splits at three training seeds: **36 fits in nine training jobs**, after one extraction job. It answers the comment on slide 13 of the December 1 deck, which asks whether interleaved Mamba can be improved where the RNA is held out.

Follow the [shared Newton guide](../README.md) for account access, binary file transfer, Conda, Slurm allocation and monitoring. The launcher, table checks, extraction and fit settings are those of the [partner-table recipe](../pair_tables/README.md); this page gives what differs. Repository-relative links in a copied README refer to the maintained checkout.

## What each job fits

| Variant | Key | What it changes |
| --- | --- | --- |
| Protein first | `interleaved_mamba__right_left` | The protein's tokens are placed before the RNA's. The design reads the joined sequence in both directions already, so this changes which molecule each pass meets first. |
| State size 64 | `interleaved_mamba__state64` | The Mamba state size, from 16 to 64, so more of the first molecule can reach the second. |
| Three layers | `interleaved_mamba__layers3` | The depth, from two layers to three. |
| Attention first | `interleaved_mamba__attended` | Before the Mamba pass, each molecule's tokens attend to the other's and the update is added. This is the direct token-to-token link the plain design lacks. It adds two attention blocks. |

Each is read against the saved `interleaved_mamba`, `cross_attention` and `concat` fits of the same table, split and seed in `Code/stage4/results/newton_pair_tables/npinter-matched/`. The table, its splits, the encoders (RiNALMo Mega and ESM-2 150M) and the fit settings are the same, so the test pairs are the same. The six core arms are not refitted here.

The variants are defined in [pair_variants.py](../../../Code/shared_code/fusion/pair_variants.py). Importing that module registers them; the launcher imports it before any fit. The recorded table identity is the partner-table recipe's own `input-identity.json`, packaged from there.

## Prepare, upload and stage the table

On your computer, at the repository root:

```bash
python -B execution/arcc/prepare.py pair_variants --destination "../ARCC Pair Variants Newton"
```

Upload that folder to Newton as `~/multi-modal-fusion/pair-variants-newton`, and the built table from `Code/stage4/data/pairs/npinter-matched/` as `inputs/npinter-matched/` inside it.

## Verify, extract and train

On Newton, with the shared environment active and the RiNALMo Mega and ESM-2 150M weights in the Hugging Face hub cache:

```bash
cd ~/multi-modal-fusion/pair-variants-newton && export ARCC_PROJECT_ROOT="$PWD"
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
mkdir -p outputs/logs
python -B run_pair_variants.py --verify-only
python -B run_pair_variants.py --verify-table --table npinter-matched

job_options=(--account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal --exclude=evc46 \
  --cpus-per-task=4 --mem=64G --time=24:00:00 --gres=gpu:nvidia_h100_pcie:1)
EXTRACT_JOB=$(sbatch --parsable "${job_options[@]}" newton_pair_variants.sbatch \
  --extract --table npinter-matched)
sbatch "${job_options[@]}" --dependency="afterok:${EXTRACT_JOB%%;*}" --array="0-8%3" \
  newton_pair_variants.sbatch
```

Rows 0 to 2 hold the RNA out, rows 3 to 5 the protein and rows 6 to 8 both. A job that is resubmitted reads its completed fits back.

## What comes back

Copy the contents of `outputs/pair-variants-newton/npinter-matched/` into [the NPInter results folder](../../../Code/stage4/results/newton_pair_variants/npinter-matched/). Keep `run-inputs.json` alongside the three `held_out_<split>/` directories. Each fit stays under its holdout as `<key>__seed<seed>.json`. Keep the parent `newton_pair_variants/` directory free of loose fit records and holdout folders.
