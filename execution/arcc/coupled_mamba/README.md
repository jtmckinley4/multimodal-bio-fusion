# Coupled Mamba fits on Newton

For a workspace under `execution/`, use the [migrated package arguments and paths](../README.md#use-shared-inputs-and-separate-results). The standalone examples below use the earlier directory layout.

This recipe runs the Coupled Mamba comparison on Newton: three recurrence designs on the four BioLangFusion benchmarks at three training seeds, giving **36 fits in twelve training jobs**. Each job fits the three designs for one benchmark and seed. The two E. coli fits already made on Julian's laptop at seed 0 remain separate; they are not copied into this workspace or counted as Newton completions. The recipe uses the existing three-stream trainer and fusion heads without changing the rows, splits, encoders, architecture or training settings.

Follow the [shared Newton guide](../README.md) for account access, binary file transfer, Conda, Slurm allocation and monitoring. This page gives the experiment-specific inputs and commands. The [Coupled Mamba notebook](../../../Code/stage3/coupled_mamba_reference.ipynb) explains the designs and reads the results; use the dedicated launcher below for this batch rather than the notebook's local fit cell. Repository-relative links in a copied README refer to the maintained checkout.

## What each job fits

| Design | Launcher argument | What it does | Fits |
| --- | --- | --- | --- |
| No recurrence | `mamba_bottleneck` | Projects each stream to the Mamba width and fuses. | 12 |
| Separate recurrence | `uncoupled_mamba` | Each stream carries its own recurrent state. | 12 |
| Shared recurrence | `coupled_mamba` | Uses the same Mamba blocks and parameters as Separate recurrence, with one state shared by the DNA, RNA, and protein streams. | 12 |

The benchmarks are `ecoli_proteins` (accuracy) and `cov_vac_degradation`, `fungal_expression`, and `mrna_stability` (Spearman correlation), each on its supplied split. The streams come from Nucleotide Transformer v2 100M multi-species (`ntv2_100m`), RNA-FM (`rnafm`), and ESM-2 8M (`esm2_8m`). The designs are defined in [coupled_mamba.py](../../../Code/shared_code/fusion/coupled_mamba.py) and trained by [train.py](../../../Code/shared_code/fusion/train.py).

The fit settings match the completed Newton reference fits, including Concatenation, Cross-attention, and the single encoders at training seeds 0–2. They use Adam with learning rate `0.00003` and weight decay `0.00001`, batch size 32, at most 500 epochs, early-stopping patience 20, 100 TextCNN channels, and the Equation 1 transposed convolution. For a given benchmark and design, the repeated fits vary the training seed. The mRNA stability runs and their references use the same supplied split. The exact-sequence grouped split has its own [recipe](../grouped_stability/README.md).

## Inputs on Newton

The upload folder carries the four benchmark CSVs. The token embeddings stay on Newton and are read in place. Point `ARCC_CACHE_ROOT` at the embeddings directory used for the encoder swaps; it needs these twelve folders, each with `meta.json` and every recorded shard:

```text
$ARCC_CACHE_ROOT/
  ecoli_proteins/{ntv2_100m,rnafm,esm2_8m}/
  cov_vac_degradation/{ntv2_100m,rnafm,esm2_8m}/
  fungal_expression/{ntv2_100m,rnafm,esm2_8m}/
  mrna_stability/{ntv2_100m,rnafm,esm2_8m}/
```

Each cache must carry the ordered-input fingerprint and shard checksums written at extraction. The launcher compares that fingerprint with the rows in the packaged CSV and hashes every shard against its checksum before any fit. A cache without those records is refused; this recipe does not read recovery records. If a cache is missing, regenerate it with the [extraction notebook](../../../Code/stage3/blf_token_embeddings.ipynb) rather than substituting another encoder.

No pretrained encoder weights, reference fits or earlier Mamba fits are needed in this workspace.

## Prepare the local upload folder

On your computer, open a terminal at the repository root. Preview the package by omitting `--destination`, or create a new upload folder beside the repository:

```powershell
python -B execution/arcc/prepare.py coupled_mamba --destination "../ARCC Coupled Mamba Newton"
```

The resulting layout is:

```text
ARCC Coupled Mamba Newton/
  run_coupled_mamba.py
  newton_coupled_mamba.sbatch
  batches.tsv
  requirements.txt
  source-snapshot.json
  Code/shared_code/
  datasets/
    E.Coli_proteins.csv
    CoV_Vaccine_Degradation.csv
    Fungal_expression.csv
    mRNA_Stability.csv
  outputs/
    logs/
    coupled-mamba-newton/
```

## Upload and verify on Newton

Upload the folder's contents in binary mode to a new workspace, keeping the layout above. The example destination is separate from the other workspaces:

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal-fusion/coupled-mamba-newton"
export ARCC_CACHE_ROOT="$HOME/multi-modal-fusion/encoder-swaps/Code/stage3/embeddings"
```

Follow [Set up your Newton session](../README.md#set-up-your-newton-session), using the shared `ARCC_ANACONDA_MODULE`, `ARCC_CONDA_ENV` and `ARCC_EXPECTED_GPU` settings, and enter this workspace. Check the uploaded source against its snapshot:

```bash
cd "$ARCC_PROJECT_ROOT"
python -B run_coupled_mamba.py --verify-only
```

Then check the rows and caches through the Slurm wrapper on a compute node. Replace `PARTITION`, `QOS`, `CPUS`, `MEMORY` and `WALLTIME` with the approved values for that job; memory needs units. Set the account through the shared guide.

```bash
mkdir -p outputs/logs
job_options=(--account="${ARCC_ACCOUNT:?}" --partition=PARTITION --qos=QOS
  --cpus-per-task=CPUS --mem=MEMORY --time=WALLTIME)
PREFLIGHT_JOB=$(sbatch --parsable "${job_options[@]}" \
  newton_coupled_mamba.sbatch --verify-inputs)
PREFLIGHT_JOB=${PREFLIGHT_JOB%%;*}
echo "$PREFLIGHT_JOB"
```

The input check opens all four benchmarks, confirms each cache holds one row per sequence with the token count its encoder implies, matches the extraction fingerprint and hashes the shards. It needs no GPU and starts no fit. Stability has 94 shards per encoder, so most of the check's time is spent there. Add `--benchmark ecoli_proteins` to check one benchmark. Keep its log and confirm it ends with `Input verification complete`.

## Run the separate-recurrence pilot

Verify only E. coli when starting with the missing seed-0 control. Use the successful preflight as the dependency for this one-fit job:

```bash
sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --dependency="afterok:${PREFLIGHT_JOB:?}" --job-name=mamba-ecoli-pilot \
  newton_coupled_mamba.sbatch --benchmark ecoli_proteins --seed 0 --design uncoupled_mamba
```

Read the test result, runtime, and resource use before choosing the remaining runs. The standard E. coli seed-0 job reuses this fit when it was saved by the same Newton package with matching inputs and settings.

## Submit the remaining training jobs

The uploaded `batches.tsv` lists the twelve benchmark and seed combinations, counted from row 0: rows 0 to 8 are E. coli, CoV-Vac and fungal, and rows 9 to 11 are stability. Each training job requests one H100 and the launcher checks the allocated GPU. Queue the first nine as one array after the preflight. Set `MAMBA_MAX_CONCURRENT` to the number of H100s this array may hold at once, taking other Newton work into account.

```bash
sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --dependency="afterok:${PREFLIGHT_JOB:?}" --array="0-8%${MAMBA_MAX_CONCURRENT:?}" \
  newton_coupled_mamba.sbatch
```

A job array with no arguments after the wrapper trains the row its task index names. In the saved Newton return, the three E. coli designs took 43.4–70.3 minutes of recorded fit time per training seed on NVIDIA H100 PCIe GPUs. Shared recurrence at seed 0 took 13.9 minutes. These times cover training, validation, and test scoring. Allow additional walltime for cache verification and job setup. [Newton fit runtime](../../../Code/stage3/coupled_mamba_reference.ipynb#Newton-fit-runtime)

mRNA stability uses 16,742 training rows on the supplied split. The three designs took 4.9–6.6 hours of recorded fit time per training seed in the saved H100 return. Raise `WALLTIME` in `job_options` for its three rows and allow headroom for setup:

```bash
sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --array="9-11%${MAMBA_MAX_CONCURRENT:?}" newton_coupled_mamba.sbatch
```

For a single retry, use the same options and name the job after the wrapper, for example `newton_coupled_mamba.sbatch --benchmark ecoli_proteins --seed 0`, or give its row as `--batch 0`. Check scheduler history before resubmitting.

A benchmark's first training job creates `outputs/coupled-mamba-newton/<benchmark>/run-inputs.json`, binding the source snapshot, the CSV hash, the three cache records, the settings and the observed environment. That benchmark's later seeds must match it. A retry reuses designs already completed in this Newton run and resumes an interrupted design from its checkpoint; a fit without the link to this run is refused.

## Retain and return the new evidence

Use the shared guide to [monitor the jobs](../README.md#monitor-or-retry). Each fit is saved as `outputs/coupled-mamba-newton/<benchmark>/<benchmark>__<design>__lambda0.0__ch100__equation__seed<seed>.json` with its best weights beside it as `.weights.pt`. Scheduler logs are `outputs/logs/mamba-<job-id>.out` and `.err`; the package environment is saved as `outputs/logs/environment-<job-id>.txt`. Expect three completed fit records per job and 36 across the grid; a submission or job count is not evidence that the grid completed.

Return the whole `outputs/coupled-mamba-newton/` directory, including each `run-inputs.json`, together with the scheduler and environment logs, `source-snapshot.json`, and the matching source package. Preserve the original JSON bytes and directory layout. Place this result set in its own local folder, such as `Code/stage4/results/newton_coupled_mamba/`. The earlier laptop fits remain in `Code/stage4/results/tier4_designs/`. Comparisons against Concatenation, Cross-attention, and the validation-selected single use the completed Newton reference fits at matched seeds. Paired intervals are a separate analysis of saved predictions. This recipe supports `Gantt`/`Details` tasks 20 and 21.
