# RPI2241 partner-task fits on Newton

For a workspace under `execution/`, use the [migrated package arguments and paths](../README.md#use-shared-inputs-and-separate-results). The standalone examples below use the earlier directory layout.

RPI2241 tests RNA–protein interactions under [Step 7 of Mina’s protocol](../../../Code/stage4/README.md#organize-the-preparation-notebooks-around-questions). This batch trains six models for each of three splits and three training seeds, giving **54 fits in nine training jobs**. Each job fits the six models for one split and seed. Julian’s earlier results stay in their own workspace. This batch uses the existing table, grouping, splits, architectures and training settings.

Follow the [shared Newton guide](../README.md) for account access, binary file transfer, Conda, Slurm allocation and monitoring. This page gives the experiment-specific inputs and commands. The [partner-task notebook](../../../Code/stage4/partner_tasks.ipynb) explains the experiment; use the dedicated launcher below for this batch, rather than running its local continuation and analysis cells. Repository-relative links in a copied README refer to the maintained checkout.

## Stage the tracked pair table

From the repository root, prepare the upload folder beside the checkout. The package contains the launcher, Slurm wrapper, settings and maintained Python source.

```powershell
$upload = "../ARCC RPI2241 Newton"
python -B execution/arcc/prepare.py partner_tasks --destination "$upload"
New-Item -ItemType Directory -Path "$upload/inputs" -Force | Out-Null
Copy-Item -LiteralPath "Code/stage4/data/pairs/rpi2241" -Destination "$upload/inputs" -Recurse
```

If the upload folder already exists, use the [source update workflow](../README.md#update-an-existing-workspace). Confirm `inputs/rpi2241/` contains `pairs.csv`, `rna.fasta`, `protein.fasta`, `dataset.json` and `groups.json` from the tracked table. The table has 4,479 pairs and provides the labels, entity sequences and group assignments. Keep Julian's historical results in their own workspace.

The extraction job produces one token array per entity. All nine training jobs reuse those arrays. If you already have both matching prebuilt caches, you can stage them under `inputs/pair_entities/rpi2241/` as `left__rna__rinalmo/` and `right__protein__esm2_150m/` with their `entities.json` and all shards. The [input identity](input-identity.json) records the expected table, split and cache fingerprints.

## Upload and prepare the model weights

Upload the folder in binary mode to its own Newton workspace. Follow [Set up your Newton session](../README.md#set-up-your-newton-session) for Conda, the project account and GPU confirmation.

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal-fusion/partner-tasks-rpi2241-newton"
cd "$ARCC_PROJECT_ROOT"
python -B run_partner_tasks.py --verify-only
```

For a fresh cache build, stage both pinned checkpoints in the Hugging Face cache on the login node. Reuse files already present there. Keep the same `HF_HUB_CACHE` for extraction.

```bash
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
hf download multimolecule/rinalmo-mega --revision 5e3a682eb856148fe81f12a25301962c9ffaf0ed \
  config.json tokenizer_config.json vocab.txt model.safetensors
hf download facebook/esm2_t30_150M_UR50D --revision a695f6045e2e32885fa60af20c13cb35398ce30c \
  config.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors
```

The RiNALMo revision matches the recorded historical recipe. The ESM-2 150M revision pins the checkpoint for the new Newton cohort. The historical ESM-2 cache has no recorded revision. [RiNALMo snapshot](https://huggingface.co/multimolecule/rinalmo-mega/tree/5e3a682eb856148fe81f12a25301962c9ffaf0ed) · [ESM-2 snapshot](https://huggingface.co/facebook/esm2_t30_150M_UR50D/tree/a695f6045e2e32885fa60af20c13cb35398ce30c)

## Queue one cache extraction

Use a single H100 job to verify the staged table and build both caches. Replace the resource placeholders with the allocation values for this run. The job checks the actual GPU and opens the pre-staged weights offline. It records the completed cache hashes in `inputs/pair_entities/rpi2241/extraction.json`. To resume an interrupted build, use the same workspace, source snapshot and environment. Completed shards are reused.

```bash
mkdir -p outputs/logs
extract_options=(--account="${ARCC_ACCOUNT:?}" --partition=PARTITION --qos=QOS
  --cpus-per-task=CPUS --mem=MEMORY --time=WALLTIME)
CACHE_JOB=$(sbatch --parsable "${extract_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --job-name=rpi2241-extract newton_partner_tasks.sbatch --extract)
CACHE_JOB=${CACHE_JOB%%;*}
echo "$CACHE_JOB"
```

For a table check, run `python -B run_partner_tasks.py --verify-table` in a [Stokes CPU allocation](../README.md#cpu-checks-on-stokes) from the prepared workspace. For complete prebuilt caches, use `python -B run_partner_tasks.py --verify-inputs` there instead. This also checks the caches. After verifying the same inputs are available on Newton, skip extraction and omit only the `--dependency` option in the training command below. Do not set `CACHE_JOB` to a Stokes job ID.

## Submit the nine training jobs

All jobs use split seed 42 and the existing 70/15/15 grouping rule. Training seeds 0, 1 and 2 change the fit's random seed while leaving each split's membership fixed.

| Split argument | Held-out entities | Training seeds | Fits |
| --- | --- | --- | --- |
| `left` | RNA groups | `0`, `1`, `2` | 18 |
| `right` | Protein groups | `0`, `1`, `2` | 18 |
| `both` | RNA and protein groups | `0`, `1`, `2` | 18 |

Each split/seed job runs `left_only`, `right_only`, `concat`, `bilinear`, `cross_attention` and `interleaved_mamba`. Optional gate variants and reversed Mamba order are excluded. The existing cross-attention arm uses its declared default without an added gate; the Mamba arm retains its declared order and architecture. These are the six keys defined in [pair_study.py](../../../Code/shared_code/fusion/pair_study.py), using [pair_models.py](../../../Code/shared_code/fusion/pair_models.py).

The uploaded `batches.tsv` lists the nine combinations, beginning with the three both-held-out jobs. The example uses a Newton extraction job as the success dependency. Set `RPI_MAX_CONCURRENT` to the number of H100s allocated to this training array, taking other Newton work into account.

```bash
train_options=(--account="${ARCC_ACCOUNT:?}" --partition=PARTITION --qos=QOS
  --cpus-per-task=CPUS --mem=MEMORY --time=WALLTIME)
sbatch "${train_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --dependency="afterok:${CACHE_JOB:?}" --array="0-8%${RPI_MAX_CONCURRENT:?}" \
  --job-name=rpi2241-train newton_partner_tasks.sbatch
```

For a single split/seed retry, use the same options and replace the array argument with `--split both --seed 0` after `newton_partner_tasks.sbatch`, using the split and seed you need. Check scheduler history before resubmitting. If the prerequisite has aged out of the queue, confirm it completed with exit code `0:0` before omitting the dependency.

The first training invocation creates `outputs/rpi2241-newton/run-inputs.json`, binding the source snapshot, staged-file hashes, all three splits and observed environment for the nine jobs. Later jobs must match it. A retry can reuse completed arms from this Newton cohort; historical fits without that cohort link are refused.

The fixed fit settings are AdamW with learning rate `0.001` and weight decay `0.00001`, batch size 32 accumulated from slices of 8, at most 50 epochs, patience 5, training-only balanced positive-class weighting and validation AUPRC selection. Length bucketing stays off. The RiNALMo Mega and ESM-2 150M caches keep up to 1,022 content tokens after framing tokens. Keep the counts of entities at that limit with the evidence. They include entities that fit the limit exactly and entities that were truncated. [PairConfig and training loop](../../../Code/shared_code/fusion/pair_training.py)

The groups represent exact sequence identity and stay fixed across all three training seeds. With both partners held out, each retained pair has both partner groups in the same partition. This leaves a smaller test set. Use the separate saved-prediction analysis for paired intervals and interpretation.

## Retain and return the new evidence

Use the shared guide to [monitor the jobs](../README.md#monitor-or-retry). Each fit is saved at `outputs/rpi2241-newton/rpi2241/held_out_<split>/<arm>__seed<seed>.json`. Scheduler logs are `outputs/logs/partner-<job-id>.out` and `.err`; the package environment is saved as `outputs/logs/environment-<job-id>.txt`. Expect six completed fit records per split/seed and 54 across the full grid; a submission, job count or an old local fit is not evidence that the new grid completed.

Return the whole `outputs/rpi2241-newton/` directory, including `run-inputs.json`, together with the relevant launch/environment and scheduler logs, `input-identity.json`, `source-snapshot.json` and the matching source package. Preserve the original JSON bytes and directory layout. Keep the staged table and cache manifests, including the extraction record if present, available with their source evidence; unchanged cache shards need not be downloaded again when a verified local copy exists. Place this cohort in a separate local destination rather than overlaying Julian's historical results. Use a separately scoped saved-prediction analysis to compare or aggregate the returned fits. This recipe supports the RNA–protein comparison in `Gantt`/`Details` task 47; preparation does not mark that research task complete.
