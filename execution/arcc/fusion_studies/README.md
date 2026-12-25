# Fusion mechanism experiments on Newton

For a workspace under `execution/`, use the [migrated package arguments and paths](../README.md#use-shared-inputs-and-separate-results). The standalone examples below use the earlier directory layout.

For Step 6 on Newton, the centralized launcher reads `datasets/full-transcripts/` and `embeddings/full-transcripts/` under the project root. Omit the standalone `--region-data-root` and `--region-cache-root` arguments when using these defaults. To verify just the human tables and homology map from `execution/fusion-mechanisms/`, run `python -B verify_inputs.py --scope regions --region-data-root ../../datasets/full-transcripts`. This check does not verify embeddings.

This workspace runs anchor correction (Step 2), the sequence-level gate collapse and position-wise gate experiments (Steps 3–4), and anchor-preserving cross-attention (Step 5). It also runs biological region alignment and position-wise gating (Step 6), starting with human mRNA half-life. The [Stage 4 protocol map](../../../Code/stage4/README.md#organize-the-preparation-notebooks-around-questions) connects Mina’s step names to the notebooks. The same upload folder carries the notebooks and launch scripts for all four studies.

[Prepare a workspace](#prepare-the-workspace) · [Update an existing workspace](#update-an-existing-workspace) · [Run Steps 2–5](#run-correction-gates-or-attention) · [Run Step 6](#run-region-aware-fusion) · [Review results locally](#return-and-review-results)

## Prepare the workspace

On your computer, open a terminal at the repository root. Run the command without `--destination` to see which files are included and which inputs you need on Newton. Include it to create an upload folder beside the repository.

```powershell
python -B execution/arcc/prepare.py fusion_studies --destination "../ARCC Fusion Studies"
```

Upload the contents to `~/multi-modal-fusion/fusion-mechanisms/`. In your Newton terminal, set the path to the workspace you uploaded. [Upload to Newton](../README.md#upload-to-newton)

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal-fusion/fusion-mechanisms"
```

Enter the workspace and activate the shared environment. From there, check the upload against its source snapshot. The study sections cover their input checks separately. [Set up your Newton session](../README.md#set-up-your-newton-session)

```bash
python -B run_fusion_study.py --verify-only
```

### Update an existing workspace

From the repository root on your computer, point `--update` at the upload folder you previously prepared. Add `--apply` to write the previewed changes there, then follow the shared guide to sync those changes to Newton and verify the new upload. [Sync an update](../README.md#update-an-existing-workspace)

```powershell
python -B execution/arcc/prepare.py fusion_studies --update "../ARCC Fusion Studies"
```

## Check the GPU and set job resources

In the Newton workspace, submit the GPU check with your Slurm allocation set. Save the returned job ID. If Slurm can no longer resolve a prerequisite job ID, confirm its successful exit in accounting before leaving that ID out of a dependency. [Choose the Slurm allocation](../README.md#choose-the-slurm-allocation) · [Check and submit a job](../README.md#check-and-submit-a-job)

```bash
mkdir -p outputs/logs
PREFLIGHT_JOB=$(sbatch --parsable --account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal \
  --gres=gpu:nvidia_h100_pcie:1 --cpus-per-task=2 --mem=8G --time=00:10:00 \
  fusion_studies_preflight.sbatch)
PREFLIGHT_JOB=${PREFLIGHT_JOB%%;*}
echo "$PREFLIGHT_JOB"
```

Replace `CPUS`, `MEMORY` and `WALLTIME` with the approved limits for the next job. Include units for memory. Set these options again when the resource limits change.

```bash
job_options=(--account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal
  --cpus-per-task=CPUS --mem=MEMORY --time=WALLTIME)
```

The training and diagnostics logs are `outputs/logs/study-<job-id>.out` and `.err`. Follow the output log for epochs and check the study’s result directory for completed fits. [Monitor or retry](../README.md#monitor-or-retry)

The commands write results under `outputs/`. To keep a new run alongside earlier results, add `--output-root "$ARCC_PROJECT_ROOT/outputs/RUN_NAME"` to `study_inputs` or `region_inputs` below. Use the same output root for every action in that run, including diagnostics and continuations.

## Run correction, gates or attention

Set `swap_root` to the Newton workspace with the encoder-swap datasets and frozen embeddings.

```bash
swap_root="$HOME/multi-modal_fusion"
```

### Verify trained reference heads separately from encoder weights

For correction on CoV-Vac or fungal expression, verify the saved reference heads in that workspace. Gate diagnostics also use saved MIL head weights. Attention uses the matching saved reference predictions for comparison and its own trained weights for diagnostics. The check below covers the shared inventory of 42 result JSONs and 42 best-weight files. For grouped stability, use the grouped results described below.

```bash
python -B verify_inputs.py --scope references --reference-root "$swap_root"
```

### Choose the study and inputs

Set `study` to `gates` or `attention` for `cov_vac_degradation` or `ecoli_proteins`. The gate study also takes `fungal_expression`, with the same two encoder combinations; its references are the fungal fits of the encoder swaps, so use the workspace that holds them and their embeddings. For `correction`, choose `cov_vac_degradation` or `fungal_expression`. Use the appropriate pair in this block.

```bash
study=gates
benchmark=ecoli_proteins
study_inputs=(--data-root "$swap_root/datasets"
  --cache-root "$swap_root/Code/stage3/embeddings" --reference-root "$swap_root")
```

For grouped-stability correction, use this block instead. The notebook finds the grouped baseline fits and weights beside `split.json`. Keep that directory with the matching-seed anchor weights and the seed-0 evidence used to select the anchor. Use the grouped split from the run you intend to compare. [Grouped stability guide](../grouped_stability/README.md#return-results)

```bash
study=correction
benchmark=mrna_stability
grouped_results="$HOME/multi-modal_fusion_grouped_stability/outputs/study"
study_inputs=(--data-root "$swap_root/datasets"
  --cache-root "$swap_root/Code/stage3/embeddings" --grouped-split "$grouped_results/split.json")
```

For the gates on grouped stability, use the same grouped results with `study=gates`. Concatenation and the validation-selected single are read from the grouped fits beside `split.json`, with no weights needed. Every gate is fit in this study, including entropy-regularized MIL, so each seed is 16 fits across the two encoder combinations. One grouped concatenation fit took 85 minutes on an H100, so a job may reach the 24-hour limit; resubmit the same command and completed fits are reused.

```bash
study=gates
benchmark=mrna_stability
grouped_results="$HOME/multi-modal_fusion_grouped_stability/outputs/study"
study_inputs=(--data-root "$swap_root/datasets"
  --cache-root "$swap_root/Code/stage3/embeddings" --grouped-split "$grouped_results/split.json")
```

### Train and run diagnostics

Submit seed 0 first and save its ID separately before you reuse `TRAIN_JOB`. For seeds 1 and 2, change `seed` and set `train_after` to that same seed-0 ID. Correction fixes the anchor choice using seed-0 validation. [Batch inventory](batches.tsv)

```bash
seed=0
train_after="${PREFLIGHT_JOB:?}"
TRAIN_JOB=$(sbatch --parsable "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --job-name="$study-$benchmark-seed$seed-train" --dependency="afterok:$train_after" \
  newton_fusion_study.sbatch.example --study "$study" --benchmark "$benchmark" \
  --seed "$seed" --action train "${study_inputs[@]}")
TRAIN_JOB=${TRAIN_JOB%%;*}
echo "$TRAIN_JOB"
```

For gates or attention, submit diagnostics using the same study, benchmark and seed, with that seed’s training ID. For correction, proceed to local review after training.

```bash
sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --job-name="$study-$benchmark-seed$seed-diagnostics" --dependency="afterok:${TRAIN_JOB:?}" \
  newton_fusion_study.sbatch.example --study "$study" --benchmark "$benchmark" \
  --seed "$seed" --action diagnostics "${study_inputs[@]}"
```

## Run region-aware fusion

### Start with 33 human half-life fits

The focused Step 6 panel contains 11 configurations per seed. It includes models A–E at native nucleotide resolution, two controls for D, model E with a transcript-permuted region mask, codon-pooled RNA for A and E, and the native ESM-2 single. The [Step 6 model table](../../../Code/stage4/README.md#does-respecting-transcript-regions-improve-prediction) defines A–E. The same destination and size-four native-attention policy apply to an eventual 147-fit half-life panel. The five pilot results remain in their original folders. The matched runs use strict fit identities, including implementation hashes and the device slice size, so plan for 33 new fits. [Research Project Plan, Gantt and Details task 42](../../../docs/planning/Research_Project_Plan_Gantt.xlsx)

After updating the package and checking its source snapshot, point the runs at the existing half-life token cache and copy the saved split byte-for-byte into the new result folder. Check the staged data and map as described below. Frozen weights are only needed if a cache has to be extracted again. Every fit verifies the cache and preparation it uses.

```bash
cd "${ARCC_PROJECT_ROOT:?Set the Newton workspace}"
python -B run_fusion_study.py --verify-only
half_life_output="$ARCC_PROJECT_ROOT/outputs/halflife-matched"
original="outputs/regions/rnahl-human/preparation.json"
prepared="$half_life_output/regions/rnahl-human/preparation.json"
mkdir -p outputs/logs "$(dirname "$prepared")"
cp -n -- "$original" "$prepared"
cmp -- "$original" "$prepared"
half_life_inputs=(--region-data-root "$ARCC_PROJECT_ROOT/inputs/mrnabench"
  --region-cache-root "$ARCC_PROJECT_ROOT/token_caches" --output-root "$half_life_output")
```

Submit up to three independent seed chains after the GPU check succeeds. Each seed starts with pooled RNA-only and attention for an early matched comparison, then repeats that pair at native resolution before running the remaining controls. At the pilot rate of 9–12 hours per fit, the first pair can take 18–24 hours after the job starts. The commands request 4 CPUs and 96 GB RAM per job, with walltime caps of 36 hours per pair, 60 for the local controls, and 48 for the final three fits. A timeout can resume with the same options and output root. [Check the GPU and set job resources](#check-the-gpu-and-set-job-resources)

```bash
pooled_pair=(--fit-key rnafm__codon_pool__rna_only__true
  --fit-key rnafm__codon_pool__attention_cds__true)
native_pair=(--fit-key rnafm__native__rna_only__true
  --fit-key rnafm__native__attention_cds__true)
local_fusion=(--fit-key rnafm__native__concat__true
  --fit-key rnafm__native__concat_mask__true
  --fit-key rnafm__native__position_gate__true
  --fit-key rnafm__native__sequence_gate__true)
controls=(--fit-key rnafm__native__position_control_residual__true
  --fit-key rnafm__native__attention_cds__permuted
  --fit-key esm2_8m__native__protein_only)

submit_half_life_wave() {
  local seed="$1" wave="$2" predecessor="$3" walltime="$4" submitted
  shift 4
  submitted=$(sbatch --parsable --account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal \
    --gres=gpu:nvidia_h100_pcie:1 --cpus-per-task=4 --mem=96G --time="$walltime" \
    --job-name="half-life-seed${seed}-${wave}" --dependency="afterok:${predecessor%%;*}" \
    newton_fusion_study.sbatch.example --study regions --benchmark rnahl-human \
    --region-panel focused --action train --seed "$seed" "${half_life_inputs[@]}" "$@") || return
  printf 'Half-life seed %s %s job: %s\n' "$seed" "$wave" "$submitted" >&2
  printf '%s\n' "$submitted"
}

(
  set -euo pipefail
  for seed in 0 1 2; do
    pooled=$(submit_half_life_wave "$seed" pooled "${PREFLIGHT_JOB:?}" 1-12:00:00 "${pooled_pair[@]}")
    native=$(submit_half_life_wave "$seed" native "$pooled" 1-12:00:00 "${native_pair[@]}")
    local_job=$(submit_half_life_wave "$seed" local "$native" 2-12:00:00 "${local_fusion[@]}")
    submit_half_life_wave "$seed" controls "$local_job" 2-00:00:00 "${controls[@]}" >/dev/null
  done
)
```

For an approved expansion, use `--region-panel expanded` with the same paths, source and fit settings. Bound the new work with `--fit-key`, or submit the full list to let the runner check and reuse completed fits. Keep the focused report for the earlier question. The expanded report adds new single-encoder candidates and can select a different reference.

### Add the Coupled Mamba arms Mina asked for

Mina asked on 2026-12-05 for the Coupled Mamba recurrence on half-life and translation efficiency, not only on the coding-sequence benchmarks it was written for. `--region-mamba` adds eight arms per dataset and seed to the Step 6 panel: the coupled design, its uncoupled ablation and the bottleneck control, for RNA-FM and for RiNALMo, plus a transcript-permuted region mask for the coupled design. Coupled against uncoupled isolates the coupling; uncoupled against the bottleneck isolates the recurrence. Nothing else in the panel changes, and a job without the switch sees the panel it saw before these arms existed.

The arms are offered on the pooled codon grid only. The scan is a loop over positions, so a native nucleotide grid is three times longer for nothing: after pooling, the RNA and protein streams correspond codon by codon, which is the alignment the coupling rule needs. The two streams are coupled rather than interleaved for the same reason. The region indicator reaches the TextCNN as its own input to the final mix, as it does for `concat_mask`, so the head is still told which positions code.

```bash
mamba_arms=(--fit-key rnafm__codon_pool__coupled_mamba__true
  --fit-key rnafm__codon_pool__uncoupled_mamba__true
  --fit-key rnafm__codon_pool__mamba_bottleneck__true
  --fit-key rnafm__codon_pool__coupled_mamba__permuted)

for seed in 0 1 2; do
  sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
    newton_fusion_study.sbatch.example --study regions --benchmark rnahl-human \
    --region-mamba --action train --seed "$seed" "${mamba_arms[@]}" \
    "${half_life_inputs[@]}"
done
```

Use the same four keys with `--benchmark translation-efficiency-human` for the second dataset, and add the RiNALMo keys when the RNA-FM arms have run. `--region-mamba` is for training and diagnostics; it is not one of the half-life panels, so it cannot be combined with `--region-panel`, and the runner refuses that rather than guessing which panel was meant. Send these fits to their own `--output-root`, as the panels do, so the earlier evidence stays where it is.

Each arm's parameter count is recorded with its fit and is counted from the declared layers before any model is allocated, so a score can be read beside the size of the model that produced it. The coupled and uncoupled designs have the same count; the bottleneck is smaller because it has no Mamba layers at all.

### Stage the Step 6 inputs at their recorded versions

Under `inputs/mrnabench/`, stage `rnahl-human.parquet` and `translation-efficiency-human.parquet`. Put `homology_maps/human_homology_map.csv` from the Orthrus archive under the same directory. The byte check covers both human tables even when you plan to run half-life only. The split keeps known related genes together and groups unmapped rows by recorded gene identity. [Half-life table](https://huggingface.co/datasets/morrislab/rnahl-saluki-human) · [Translation-efficiency table](https://huggingface.co/datasets/morrislab/translation-efficiency-human) · [Orthrus archive](https://zenodo.org/records/13910050)

Set `HF_HUB_CACHE` to a readable cache on Newton, including its linked weight files. If weights are missing, use `hf download MODEL --revision HASH FILES` with the filenames and revisions in the manifest. In a new cache, RNA-FM and ESM-2 also need `refs/main` files with the recorded revisions and no trailing newline. Check your quota before extraction creates token caches. [Input manifest](input-manifest.json) · [Input preparation record](../../../docs/run-records.md#2026-11-17-controlled-fusion-input-preparation) · [Storage quota](../README.md#prepare-on-newton)

```bash
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
```

After the inputs are staged, check their bytes and set the paths for the region jobs.

```bash
region_inputs=(--region-data-root "$ARCC_PROJECT_ROOT/inputs/mrnabench"
  --region-cache-root "$ARCC_PROJECT_ROOT/token_caches")
python -B verify_inputs.py --scope regions \
  --region-data-root "$ARCC_PROJECT_ROOT/inputs/mrnabench" --hf-hub-root "$HF_HUB_CACHE"
```

### Prepare the cohort and extract tokens

Start with human half-life. Review its results before deciding to run `translation-efficiency-human`. CPU preparation records the cohort and split. After that job and the GPU check succeed, extract the token embeddings once for reuse by all seeds. [Batch inventory](batches.tsv)

```bash
dataset=rnahl-human
PREPARE_JOB=$(sbatch --parsable "${job_options[@]}" --job-name="regions-$dataset-prepare" \
  newton_fusion_study.sbatch.example --study regions --benchmark "$dataset" \
  --seed 0 --action prepare "${region_inputs[@]}")
PREPARE_JOB=${PREPARE_JOB%%;*}
echo "$PREPARE_JOB"
```

```bash
EXTRACT_JOB=$(sbatch --parsable "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --job-name="regions-$dataset-extract" --dependency="afterok:${PREPARE_JOB:?}:${PREFLIGHT_JOB:?}" \
  newton_fusion_study.sbatch.example --study regions --benchmark "$dataset" \
  --seed 0 --action extract "${region_inputs[@]}")
EXTRACT_JOB=${EXTRACT_JOB%%;*}
echo "$EXTRACT_JOB"
```

### Train the panel and run diagnostics

The commands below document the original unsliced recipe. Use the [matched panel](#start-with-33-human-half-life-fits) for new human half-life runs. In the original recipe, an empty `fit_args` selects the full 49-fit panel for one seed. For a bounded trial, replace the empty list with one `--fit-key` per fit. Save the seed-0 job ID separately and use it as `train_after` for both seed 1 and seed 2.

```bash
seed=0
fit_args=()
train_after="${EXTRACT_JOB:?}"
TRAIN_JOB=$(sbatch --parsable "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --job-name="regions-$dataset-seed$seed-train" --dependency="afterok:$train_after" \
  newton_fusion_study.sbatch.example --study regions --benchmark "$dataset" \
  --seed "$seed" --action train "${region_inputs[@]}" "${fit_args[@]}")
TRAIN_JOB=${TRAIN_JOB%%;*}
echo "$TRAIN_JOB"
```

Queue diagnostics after each successful full training seed, using that seed’s job ID and the same paths.

```bash
sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --job-name="regions-$dataset-seed$seed-diagnostics" --dependency="afterok:${TRAIN_JOB:?}" \
  newton_fusion_study.sbatch.example --study regions --benchmark "$dataset" \
  --seed "$seed" --action diagnostics "${region_inputs[@]}"
```

### Retry the native half-life attention fit

The size-four stress probe finished two Adam updates and a validation batch on one H100. Use this option for the RNA-FM native true-CDS attention fit at seed 0. It keeps one optimizer update per 32 examples and uses four rows at a time on the GPU for training and scoring. The fit records the slice size in its execution identity. [Half-life checkpoint](../../../docs/agent-context.md#current-execution-and-retained-evidence)

After the existing jobs finish, follow [Update an existing workspace](#update-an-existing-workspace) and verify the transferred files. From Newton, use the original preparation and token caches. The retry gets a separate output directory so its checkpoints and result can be read alongside the earlier fits.

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal-fusion/fusion-mechanisms"
export ARCC_ANACONDA_MODULE="anaconda/anaconda-2024.10"
export ARCC_CONDA_ENV="$HOME/.conda/envs/biofusion-arcc"
export ARCC_KERNEL="biofusion-arcc"
export ARCC_EXPECTED_GPU="NVIDIA H100 PCIe"
retry_root="$ARCC_PROJECT_ROOT/outputs/halflife-native-sliced"

(
  set -e
  cd "$ARCC_PROJECT_ROOT"
  "$ARCC_CONDA_ENV/bin/python" -B run_fusion_study.py --verify-only
  original="outputs/regions/rnahl-human/preparation.json"
  retry_prep="$retry_root/regions/rnahl-human/preparation.json"
  mkdir -p outputs/logs "$(dirname "$retry_prep")"
  cp -n -- "$original" "$retry_prep"
  cmp -- "$original" "$retry_prep"
)
```

Once the checks pass, submit one fit with the resource limits you intend to use. The 48-hour walltime below is a cap. If the job times out after a checkpoint has been saved, resume with the same package, options, and output directory.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

sbatch --chdir="$ARCC_PROJECT_ROOT" --account="${ARCC_ACCOUNT:?Set your Newton account}" \
  --partition=normal --qos=normal --gres=gpu:nvidia_h100_pcie:1 \
  --cpus-per-task=4 --mem=64G --time=2-00:00:00 \
  --job-name=halflife-native-attention-seed0 \
  "$ARCC_PROJECT_ROOT/newton_fusion_study.sbatch.example" \
  --study regions --benchmark rnahl-human --seed 0 --action train \
  --fit-key rnafm__native__attention_cds__true --slice-size 4 \
  --region-data-root "$ARCC_PROJECT_ROOT/inputs/mrnabench" \
  --region-cache-root "$ARCC_PROJECT_ROOT/token_caches" \
  --output-root "$retry_root"
```

Follow the ordinary Slurm output under `outputs/logs/`. The returned preparation, seed-0 predictions, best weights and launch record form a pilot cohort. The full-panel report still requires matching implementation hashes and all declared seeds.


## Return and review results

Download the fit and prediction JSONs from the study’s output directory into its notebook’s `RESULTS_ROOT`. The paths below use the default Newton output directory and paths from the repository root on your computer. Keep the benchmark and configuration subfolders.

- `outputs/correction/` → `Code/stage4/results/anchor_correction/`. Include the selection and out-of-fold prediction records. The notebook checks the fit JSONs and best-weight files named in each prediction record. Bring back those files or reuse verified local copies. For reference anchors, point `REFERENCE_ROOT` or `GROUPED_SPLIT_PATH` at the matching returned baseline so the notebook can find its original fits and weights. [Anchor correction notebook](../../../Code/stage4/anchor_correction.ipynb)
- `outputs/gates/` → `Code/stage4/results/gate_diagnostics_v1/`. Keep each diagnostic JSON with its companion `.npz` array. [Gate diagnostics notebook](../../../Code/stage4/gate_diagnostics.ipynb)
- `outputs/attention/` → `Code/stage4/results/anchor_cross_attention_v1/`. Keep the selected-anchor JSON and each diagnostic JSON with its companion `.npz` array. [Anchor cross-attention notebook](../../../Code/stage4/anchor_cross_attention.ipynb)
- `outputs/regions/` → `Code/stage4/results/region_aware_v1/`. Keep the dataset subfolder, including `preparation.json`, `fits/<configuration>/seed<N>.json` and the fit’s `seed<N>.diagnostics-v2.json` if present. A completed trial supplies individual fit records. The three-seed report needs the full panel. [Region-aware fusion notebook](../../../Code/stage4/region_aware_fusion.ipynb)
- `outputs/halflife-matched/regions/` → `Code/stage4/results/region_aware_half_life_matched/`. Keep the dataset subfolder and set `RESULTS_ROOT` to the new local folder. Set `REGION_PANEL = "focused"` to show the 33-fit inventory. The focused report needs all 33 records and is saved as `three_seed_half_life_focused_v1.json`. For a complete expansion choose `REGION_PANEL = "expanded"`, which reads the same fit locations and uses its own report file. These reports use saved predictions and do not require a separate diagnostic job. [Region-aware fusion notebook](../../../Code/stage4/region_aware_fusion.ipynb)

Bring back the launch records and matching source evidence separately. Keep token caches and training checkpoints on Newton for reuse. If you are reviewing a separate run, download to a new folder and point the notebook’s `RESULTS_ROOT` at it. [Download results](../README.md#download-results)

In the notebook, keep `READ_SAVED_RESULTS = True` and the training and diagnostics switches off. Leave `RUN_ANALYSIS = False` to view an existing summary. For a new local summary, enable `RUN_ANALYSIS` for that pass. In correction, also set `BENCHMARK` to the returned benchmark you want to review. Gates and attention use the matching local encoder-swap results at `REFERENCE_ROOT`. [Saved-result settings](../../../Code/stage4/RUNBOOK.md#read-saved-results-without-starting-work)

For a new Step 6 summary, select the dataset in `DATASET_KEY` and record the local analysis environment in the notebook’s setup cell. These settings calculate a report from the full set of saved fits.

```python
RUN_ANALYSIS = True
PRODUCER = run_identity.producer_record(device="cpu", repository=REPO_DIR)
```
