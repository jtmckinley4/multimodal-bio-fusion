# Encoder swaps on Newton

## ERNIE-RNA cross-attention

The [cross-attention launcher](ernie_cross.py) reuses the four ERNIE-RNA concatenation input identities and the original RNA-FM cross-attention settings. Prepare it from the repository root with `python execution/arcc/encoder_swaps/ernie_cross.py --prepare <new-directory>`. The package contains the four CSVs, reference identities, shared code and a checksum manifest. Place its contents in `execution/ernie-cross/` on Newton. Keep logs in `results/ernie-cross/logs/`.

The [Slurm wrapper](ernie_cross.sbatch) takes the printed SHA-256 of `SHA256SUMS` and either `check` or `train`. The H100 check validates all four sets of shards and builds the heads without fitting. Training requires a successful check dependency. Array indices 0–2, 3–5, 6–8 and 9–11 cover E. coli, CoV-Vac, fungal expression and mRNA stability respectively, in seed order 0–2. The supplied stability split retains sequence overlap. The [paired analysis](../../../Code/stage4/ernie_intervals.py) uses the earlier individual, MIL and concatenation predictions only.

## Existing swap workspaces

For a workspace under `execution/`, use the [migrated package arguments and paths](../README.md#use-shared-inputs-and-separate-results). The standalone examples below use the earlier directory layout.

On Newton, the three extension launchers read `embeddings/extensions/<experiment>/` under the project root. The experiment names are `rna-encoder-swaps`, `ecoli-rna-extension` and `ecoli-nucleicbert`. NucleicBERT extraction uses `models/pretrained/nucleicbert/pretrained.pt` by default. An explicit `NUCLEICBERT_CHECKPOINT` takes precedence, so clear any old export before using the default.

The encoder-swap notebook compares what changes when we replace one DNA, RNA or protein encoder at a time. It already contains the saved [four-benchmark findings](../../../Code/stage4/encoder_swaps.ipynb#Four-benchmark-encoder-swap-findings) and [E. coli RNA comparison](../../../Code/stage4/encoder_swaps.ipynb#RNA-encoder-swaps-on-E.-coli). For account access, file transfers, Conda and job monitoring, follow the [shared Newton guide](../README.md).

[Prepare the original panel](#prepare-the-original-panel) · [Prepare the E. coli RNA extension](#prepare-the-e-coli-rna-extension) · [Fit the E. coli RNA-only controls](#fit-the-e-coli-rna-only-controls) · [RNA Encoder Swaps on three benchmarks](#rna-encoder-swaps-on-three-benchmarks) · [Update an existing workspace](#update-an-existing-workspace)

## Prepare the original panel

From the repository root on your computer, create the local upload folder. The package includes the four benchmark CSVs and the historical seed-0 validation records used to keep selection fixed. Omit `--destination` to preview the upload and input checks.

```powershell
python -B execution/arcc/prepare.py encoder_swaps --destination "../ARCC Encoder Swaps"
```

[Upload the folder's contents](../README.md#upload-to-newton) to your Newton workspace. These paths follow the original layout. If you are keeping the completed workspace as it is, choose a new `ARCC_PROJECT_ROOT` and reuse its embeddings through `ARCC_CACHE_ROOT` if you can read them there.

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal_fusion"
export ARCC_CACHE_ROOT="$HOME/multi-modal_fusion/Code/stage3/embeddings"
export ARCC_OUTPUT_ROOT="$ARCC_PROJECT_ROOT/outputs"
```

If the required embeddings are missing, transfer the benchmark and encoder folders that the run needs. For an older cache that relies on `recovery-records.json`, bring its copy of that file to the cache root so the notebook can verify the original input order and embedding file hashes. [Cache recovery history](../../../docs/run-records.md#2026-10-25-encoder-swap-cache-and-checkpoint-recovery)

[Set up the Newton session](../README.md#set-up-your-newton-session) and continue to [check the upload and GPU](#check-the-upload-and-gpu).

## Prepare the E. coli RNA extension

The extension runs the existing MIL gated and concatenation heads with RNAErnie and ERNIE-RNA on the same E. coli split. It keeps NT v2 100M multi-species, ESM-2 8M, the codon grid and the historical MIL penalty (0.01). The RiNALMo Mega reference fits come from the four-benchmark Newton batch.

From the repository root on your computer, prepare the extension as a separate upload folder. Omit `--destination` to preview this package and its input checks.

```powershell
python -B execution/arcc/prepare.py encoder_swaps --experiment ecoli_ernie --destination "../ARCC E. coli RNA Extension"
```

[Upload the folder's contents](../README.md#upload-to-newton) to the extension workspace. Point `ARCC_REFERENCE_ROOT` to the four-benchmark workspace containing `outputs/phaseB/ecoli_proteins/rinalmo/` and `ARCC_CACHE_ROOT` to the E. coli DNA and protein embedding caches.

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal_fusion_ecoli_ernie"
export ARCC_REFERENCE_ROOT="$HOME/multi-modal_fusion"
export ARCC_CACHE_ROOT="$ARCC_REFERENCE_ROOT/Code/stage3/embeddings"
export ARCC_OUTPUT_ROOT="$ARCC_PROJECT_ROOT/outputs/ecoli_ernie"
```

[Set up the Newton session](../README.md#set-up-your-newton-session) in the extension workspace. If the checkpoints are missing from your Hugging Face cache, download these pinned files before extraction. The RNAErnie checkpoint has room for the 999-nucleotide inputs and their framing tokens. [RNAErnie weights](https://huggingface.co/LLM-EDA/RNAErnie/tree/df26681ed44bb671b61536c5e2a196d6058a44f7) · [ERNIE-RNA weights](https://huggingface.co/multimolecule/ernierna/tree/9f6099b85d61f7567d4e1ed1e92e1de85fdfd292)

```bash
hf download LLM-EDA/RNAErnie --revision df26681ed44bb671b61536c5e2a196d6058a44f7 \
  model.safetensors config.json tokenizer_config.json special_tokens_map.json vocab.txt
hf download multimolecule/ernierna --revision 9f6099b85d61f7567d4e1ed1e92e1de85fdfd292 \
  model.safetensors config.json tokenizer_config.json vocab.txt
```

## Check the upload and GPU

With Conda active in the Newton workspace, check the upload against its source snapshot.

```bash
python -B run_encoder_swaps.py --verify-only
```

Run the external-input checks printed by preparation to check that the embeddings are readable. For the extension, also check the reference directory and staged weights. The launcher and notebook verify the inputs they actually use at runtime.

For a resumed run, keep its original output directory. If you are running a changed snapshot alongside earlier results, set `ARCC_OUTPUT_ROOT` to a fresh subfolder under the workspace's `outputs/`. With [your allocation set](../README.md#choose-the-slurm-allocation), submit the GPU check from the workspace and keep its job ID.

```bash
mkdir -p outputs/logs "${ARCC_OUTPUT_ROOT:?}/logs" "$ARCC_OUTPUT_ROOT/notebooks"
PREFLIGHT_JOB=$(sbatch --parsable --job-name=encoder-swaps-preflight \
  --account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal \
  --gres=gpu:nvidia_h100_pcie:1 --cpus-per-task=2 --mem=8G --time=00:10:00 \
  encoder_swaps_preflight.sbatch)
PREFLIGHT_JOB=${PREFLIGHT_JOB%%;*}
echo "$PREFLIGHT_JOB"
```

## Run the original panel

Set `ARCC_CPUS`, `ARCC_MEM` and `ARCC_TIME` to the agreed limits before submitting. This example submits E. coli seed 0 after the GPU check succeeds. For another run, set the benchmark and seed from the [batch list](batches.tsv). The launcher also supports arrays using that list's indexes 0–11.

```bash
export ARCC_BENCHMARK=ecoli_proteins ARCC_SEED=0
sbatch --job-name="encoder-swaps-${ARCC_BENCHMARK}-seed${ARCC_SEED}" \
  --account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal \
  --gres=gpu:nvidia_h100_pcie:1 --cpus-per-task="${ARCC_CPUS:?}" \
  --mem="${ARCC_MEM:?}" --time="${ARCC_TIME:?}" --dependency="afterok:${PREFLIGHT_JOB:?}" \
  newton_swaps.sbatch.example
```

Expect 42 fit records per benchmark and seed, 504 across the full panel. From `ARCC_OUTPUT_ROOT`, download the fit and prediction JSONs in `phaseA/` and `phaseB/` and the matching `logs/` records. Keep those paths under `outputs/` in a distinct local result folder. [Download results](../README.md#download-results)

Keep the current workspace's `source-snapshot.json` with the launch evidence. The notebook checks a separate snapshot of the original validation selection. Copy the upload's `evidence/selection-source-snapshot.json` to `provenance/source-snapshot.json` under the local result folder. Keep `RESULT_SET = "newton"` and point `FOUR_BENCHMARK_WORKSPACE` to that folder containing `outputs/`, or leave it at `None` for the repository default. [Saved result layout and settings](../../../Code/stage4/RUNBOOK.md#select-a-returned-result-set)

To calculate a report from previously saved full-panel predictions on Newton, use the optional [CPU report wrapper](newton_report.sbatch.example). For inspection, keep the notebook's default [saved-results settings](../../../Code/stage4/RUNBOOK.md#read-saved-results-without-starting-work).

## Focused E. coli RNA extension

[Prepare the extension workspace](#prepare-the-e-coli-rna-extension) and use its [GPU check job ID](#check-the-upload-and-gpu). Set `ARCC_CPUS`, `ARCC_MEM` and `ARCC_TIME` to the agreed limits for extraction. Extract both RNA embedding caches once. The job uses the staged weights offline and writes the caches under `extension_embeddings/`.

```bash
export ARCC_OPERATION=extract
EXTRACT_JOB=$(sbatch --parsable --job-name=ecoli-ernie-extract \
  --account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal \
  --gres=gpu:nvidia_h100_pcie:1 --cpus-per-task="${ARCC_CPUS:?}" \
  --mem="${ARCC_MEM:?}" --time="${ARCC_TIME:?}" --dependency="afterok:${PREFLIGHT_JOB:?}" \
  newton_ernie.sbatch.example)
EXTRACT_JOB=${EXTRACT_JOB%%;*}
echo "$EXTRACT_JOB"
```

Set the training limits before submitting. This submits seed 0 after extraction succeeds. Change `ARCC_SEED` to 1 or 2 if submitting another seed. If you are reusing completed caches from an earlier session, use `PREFLIGHT_JOB` in place of `EXTRACT_JOB` in the dependency below. Training checks cache compatibility before starting. Expect four fits per seed. [Batch list](ecoli_ernie_batches.tsv)

```bash
export ARCC_OPERATION=train ARCC_SEED=0
sbatch --job-name="ecoli-ernie-train-seed${ARCC_SEED}" \
  --account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal \
  --gres=gpu:nvidia_h100_pcie:1 --cpus-per-task="${ARCC_CPUS:?}" \
  --mem="${ARCC_MEM:?}" --time="${ARCC_TIME:?}" --dependency="afterok:${EXTRACT_JOB:?}" \
  newton_ernie.sbatch.example
```

From `ARCC_OUTPUT_ROOT`, download the fit and prediction JSONs in `phaseB/` and the matching `logs/` records. Put them under `outputs/ecoli_ernie/` in a separate local result folder and keep the source snapshot for those launches. Keep `extension_embeddings/` on Newton. [Download results](../README.md#download-results)

To read a new return, keep `READ_SAVED_RESULTS = True` and set `ECOLI_FOLLOWUP_WORKSPACE` to the extension's local folder containing `outputs/`. `FOUR_BENCHMARK_WORKSPACE` selects the result set that supplies the RiNALMo Mega reference fits. Either setting can remain `None` to use that study's repository default. The default four-benchmark Newton view can read both returns together. Select `EXPERIMENT = "ecoli_ernie"` for a focused view. [Verified extension return](../../../docs/run-records.md#2026-11-19-verified-newton-return-for-e-coli-gates-and-attention)

## Fit the E. coli RNA-only controls

One native RNA-only TextCNN head per encoder and seed gives [six new fits](ecoli_ernie_singles_batches.tsv). Each fit uses the same split, training budget and frozen RNA cache as the completed fusion fits. It needs only the RNA cache, so skip model downloads and extraction when those two caches are already present. The fusion scores and predictions stay in their original return.

[Update the local E. coli extension package](#update-an-existing-workspace), then copy the updated source files into its Newton workspace. Leave the existing `extension_embeddings/` and `outputs/` on Newton. Set the paths to the current locations before checking the upload.

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal-fusion/ecoli-rna-extension"
export ARCC_REFERENCE_ROOT="$HOME/multi-modal-fusion/encoder-swaps"
export ARCC_CACHE_ROOT="$ARCC_REFERENCE_ROOT/Code/stage3/embeddings"
export ARCC_NEW_CACHE_ROOT="$ARCC_PROJECT_ROOT/extension_embeddings"
export ARCC_OUTPUT_ROOT="$ARCC_PROJECT_ROOT/outputs/ecoli_ernie_singles"
cd "$ARCC_PROJECT_ROOT"
python -B run_encoder_swaps.py --verify-only
(
  set -e
  for encoder in rnaernie ernierna; do
    meta="$ARCC_NEW_CACHE_ROOT/ecoli_proteins/$encoder/meta.json"
    if [[ ! -r "$meta" ]]; then
      printf 'Missing or unreadable: %s\n' "$meta" >&2
      exit 1
    fi
    printf 'Readable: %s\n' "$meta"
  done
)
```

Check that both metadata files are readable. The training job verifies the complete caches and stops if they need extraction or repair. Set the resource limits after checking the upload and GPU. The three array tasks can run in parallel because they read the same frozen caches and write separate seeds. Use `--array=0-2%1` to run one at a time when GPU slots are limited.

```bash
mkdir -p outputs/logs "$ARCC_OUTPUT_ROOT/logs"
export ARCC_OPERATION=train ARCC_RNA_SINGLES=1
sbatch --parsable --array=0-2 --job-name=ecoli-ernie-singles \
  --account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal \
  --gres=gpu:nvidia_h100_pcie:1 --cpus-per-task="${ARCC_CPUS:?}" \
  --mem="${ARCC_MEM:?}" --time="${ARCC_TIME:?}" --dependency="afterok:${PREFLIGHT_JOB:?}" \
  newton_ernie.sbatch.example
```

Return `outputs/ecoli_ernie_singles/phaseB/`, its matching launch and scheduler logs, and the updated source snapshot. Place the new output under `outputs/` alongside `ecoli_ernie/` in the same local return. In the encoder-swap notebook's saved-results view, the E. coli section shows each fusion head's gain over the corresponding RNA-only fit in percentage points. The comparison checks matching recorded rows, split, RNA cache and predictions, and fills the mean only after all three paired seeds return. This measures the gain over the same RNA encoder alone. [Gantt and Details, task 24](../../../docs/planning/Research_Project_Plan_Gantt.xlsx)

## NucleicBERT on E. coli

The NucleicBERT follow-up uses the same 4,450 E. coli rows and split, including 712 held-out rows, with the existing NT v2 100M and ESM-2 8M embeddings. It keeps the BLF head recipe and the historical MIL penalty of 0.01. The nine fits are MIL gating, concatenation, and native RNA-only for seeds 0–2. The [pretrained checkpoint and loader notes](../../../docs/sources.md#nucleicbert-checkpoint-and-tokenizer) explain how the 999-base inputs fit the model's context. [Gantt and Details, task 24](../../../docs/planning/Research_Project_Plan_Gantt.xlsx)

Prepare a separate upload from the repository root on your computer.

```powershell
python -B execution/arcc/prepare.py encoder_swaps --experiment ecoli_nucleicbert --destination "../ARCC Ecoli NucleicBERT"
```

Sync that folder to `~/multi-modal-fusion/ecoli-nucleicbert`. On Newton, activate the existing environment, locate the completed encoder-swap workspace, and verify the upload. The base checkpoint is 1.6 GB and the RNA cache is about 5.0 GiB before metadata.

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal-fusion/ecoli-nucleicbert"
export ARCC_REFERENCE_ROOT="$HOME/multi-modal-fusion/encoder-swaps"
export ARCC_CACHE_ROOT="$ARCC_REFERENCE_ROOT/Code/stage3/embeddings"
export NUCLEICBERT_CHECKPOINT="$HOME/multi-modal-fusion/models/pretrained/nucleicbert/pretrained.pt"
cd "$ARCC_PROJECT_ROOT"
python -B run_encoder_swaps.py --verify-only
```

Stage the base weights directly on Newton if the checkpoint path is empty. The loader checks the published checksum again before loading.

```bash
(
  set -euo pipefail
  if [[ ! -f "$NUCLEICBERT_CHECKPOINT" ]]; then
    mkdir -p "$(dirname "$NUCLEICBERT_CHECKPOINT")"
    curl --fail --location --retry 3 \
      https://zenodo.org/records/16989562/files/pretrained.pt \
      --output "$NUCLEICBERT_CHECKPOINT.part"
    printf '170a248d9e82dc9707c00ee7b4e0ac8d  %s\n' "$NUCLEICBERT_CHECKPOINT.part" | md5sum -c -
    mv "$NUCLEICBERT_CHECKPOINT.part" "$NUCLEICBERT_CHECKPOINT"
  else
    printf '170a248d9e82dc9707c00ee7b4e0ac8d  %s\n' "$NUCLEICBERT_CHECKPOINT" | md5sum -c -
  fi
)
```

When ready to queue, use the [Newton launcher](newton_nucleicbert.sbatch.example) for the three stages. Set the account, environment, kernel, and observed GPU name as in [Newton setup](../README.md). The first job loads the real checkpoint and validates the token arrays during extraction. The gated array waits for extraction to pass, and the remaining array waits for all three gated fits.

1. Set `ARCC_OPERATION=extract` for one job to build the new RNA embeddings.
2. Set `ARCC_OPERATION=train` and `ARCC_NUCLEICBERT_STAGE=gated` for array `0-2`, dependent on extraction.
3. Set `ARCC_NUCLEICBERT_STAGE=remaining` for array `0-2`, dependent on the gated array. Each task fits concatenation and then RNA-only for its seed.

```bash
(
  set -euo pipefail
  cd "$ARCC_PROJECT_ROOT"
  mkdir -p outputs/logs outputs/ecoli_nucleicbert/{logs,notebooks}
  flags=(--parsable --export=ALL --account="${ARCC_ACCOUNT:?}"
    --partition=normal --qos=normal --gres=gpu:nvidia_h100_pcie:1
    --cpus-per-task=4 --mem=32G)
  launcher=newton_nucleicbert.sbatch.example
  extract=$(ARCC_OPERATION=extract sbatch "${flags[@]}" --job-name=nucleicbert-extract \
    --time=02:00:00 "$launcher")
  printf 'NucleicBERT extraction %s\n' "$extract"
  gated=$(ARCC_OPERATION=train ARCC_NUCLEICBERT_STAGE=gated \
    sbatch "${flags[@]}" --job-name=nucleicbert-gated --array=0-2 \
    --time=01:00:00 --dependency="afterok:${extract%%;*}" "$launcher")
  printf 'NucleicBERT gated %s\n' "$gated"
  remaining=$(ARCC_OPERATION=train ARCC_NUCLEICBERT_STAGE=remaining \
    sbatch "${flags[@]}" --job-name=nucleicbert-remaining --array=0-2 \
    --time=02:00:00 --dependency="afterok:${gated%%;*}" "$launcher")
  printf 'NucleicBERT concatenation and RNA-only %s\n' "$remaining"
)
```

Return the nine JSONs with predictions under `outputs/ecoli_nucleicbert/phaseB/`, the launch logs, and the source snapshot. On your computer, place them under `Code/stage4/results/newton_ecoli_nucleicbert/`, preserving the `outputs/` paths. The [E. coli RNA follow-up](../../../Code/stage4/encoder_swaps.ipynb#RNA-encoder-swaps-on-E.-coli) adds NucleicBERT to the raw accuracy table and the gain plot after verifying all nine fits.

## RNA Encoder Swaps on three benchmarks

The `rna_encoder_swaps` profile extends Gantt and Details task 24 to CoV-Vac, fungal expression, and mRNA stability with RNAErnie, ERNIE-RNA, and NucleicBERT. Each benchmark and RNA encoder has one extraction and three training seeds. Each training seed fits MIL gated with the benchmark’s historical validation-selected entropy penalty, concatenation, and the native RNA-only predictor. The launcher uses the supplied split after applying the project’s 999-nt filter. It checks that the ordered rows and the NT v2 100M multi-species and ESM-2 8M caches match the retained RiNALMo Mega seed-0 concatenation fit. It checks that the RNA tokenizer preserves one token per base before extraction. [Research project plan](../../../docs/planning/Research_Project_Plan_Gantt.xlsx)

| Benchmark key | Retained train / validation / test rows | Maximum sequence length |
| --- | ---: | ---: |
| `cov_vac_degradation` | 1,600 / 400 / 400 | 81 nt |
| `fungal_expression` | 2,153 / 555 / 430 | 999 nt |
| `mrna_stability` | 16,742 / 3,608 / 3,579 | 999 nt |

The full matrix has nine RNA caches and 81 fits. The stability runs use the overlapping supplied split to match the four-benchmark Encoder Swaps evaluation. Use Grouped Stability to assess generalization to unseen exact sequences. Estimate disk space and measure resource use on one benchmark and encoder before launching the full matrix, especially stability.

Prepare an isolated folder on your computer and transfer its contents in binary mode using the usual WinSCP route. The package contains the three CSVs and historical MIL selection records. Point `ARCC_REFERENCE_ROOT` to the completed encoder-swap workspace and `ARCC_CACHE_ROOT` to its benchmark embeddings. Reuse the same pinned [RNAErnie and ERNIE-RNA snapshots](#prepare-the-e-coli-rna-extension) and [NucleicBERT checkpoint](#nucleicbert-on-e-coli) already used for E. coli.

```powershell
python -B execution/arcc/prepare.py encoder_swaps --experiment rna_encoder_swaps --destination "../ARCC RNA Encoder Swaps"
```

On Newton, set the approved account, partition, GPU, environment, kernel and resource variables using the [shared Newton guide](../README.md). Set separate time and memory limits appropriate to extraction and training. Verify the transfer and start with one benchmark and encoder.

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal-fusion/rna-encoder-swaps"
export ARCC_REFERENCE_ROOT="$HOME/multi-modal-fusion/encoder-swaps"
export ARCC_CACHE_ROOT="$ARCC_REFERENCE_ROOT/Code/stage3/embeddings"
cd "$ARCC_PROJECT_ROOT"
mkdir -p outputs/logs outputs/rna_encoder_swaps/logs
python -B run_encoder_swaps.py --verify-only

BENCHMARK=cov_vac_degradation
RNA_ENCODER=rnaernie
extract_job=$(sbatch --parsable --account="$ARCC_ACCOUNT" --partition="$ARCC_PARTITION" \
  --gres="$ARCC_GPU" --cpus-per-task="$ARCC_CPUS" --mem="$ARCC_EXTRACT_MEM" \
  --time="$ARCC_EXTRACT_TIME" newton_rna_encoder_swaps.sbatch.example extract "$BENCHMARK" "$RNA_ENCODER")
extract_job=${extract_job%%;*}
sbatch --account="$ARCC_ACCOUNT" --partition="$ARCC_PARTITION" \
  --gres="$ARCC_GPU" --cpus-per-task="$ARCC_CPUS" --mem="$ARCC_TRAIN_MEM" \
  --time="$ARCC_TRAIN_TIME" --dependency="afterok:$extract_job" --array=0-2%1 \
  newton_rna_encoder_swaps.sbatch.example train "$BENCHMARK" "$RNA_ENCODER"
```

Use `rnaernie`, `ernierna`, or `nucleicbert`. For NucleicBERT extraction, export `NUCLEICBERT_CHECKPOINT` as the absolute path to the existing verified `pretrained.pt`. Each job keeps the original caches read-only and uses `extension_embeddings/<benchmark>/<encoder>/` for the new RNA cache. Return the fit JSONs under `outputs/rna_encoder_swaps/phaseB/`, launch and scheduler logs, and `source-snapshot.json` together. The existing E. coli notebook tables continue to read their original result sets.

## Update an existing workspace

From the repository root on your computer, preview the update for the folder you already have. Use the same experiment option you used to create it.

```powershell
python -B execution/arcc/prepare.py encoder_swaps --update "../ARCC Encoder Swaps"
```

For the E. coli RNA extension, use this command.

```powershell
python -B execution/arcc/prepare.py encoder_swaps --experiment ecoli_ernie --update "../ARCC E. coli RNA Extension"
```

After reviewing the preview, add `--apply` to update the local folder. Then sync that folder to its Newton workspace and verify the upload. [Sync an update](../README.md#update-an-existing-workspace)
