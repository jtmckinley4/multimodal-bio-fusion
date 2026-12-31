# Fusion variants on Newton

## Residual feature gates

Prepare with `python -B execution/arcc/prepare.py fusion_variants --workspace residual-feature-gates --destination "../ARCC Residual Feature Gates"`. Upload only its contents to `execution/residual-feature-gates/`. From there check `python3 -B newton_layout.py` and `python -B run_fusion_variants.py --verify-only` in the project environment. Use the allocated input check below with the coding cache printed by the layout helper. Create `results/residual-feature-gates/logs/` under the project root before submitting. The central launcher requires explicit gate, benchmark and seed for training. Serialize variants within a benchmark and seed because they share a lock. The older batch plans and other submission helpers below belong to standalone packages.

The [Stage 4 notebook](../../../Code/stage4/residual_feature_gates.ipynb) prints an explicit benchmark, seed and `--residual-gate` argument for the existing launcher. Select one of `masked_concat`, `gelu`, `mgelu`, `context_mgelu`, `spline`, `sigmoid`, `bounded_mgelu`, `bounded_context_mgelu`, `pdf_mgelu` or `centered_mgelu`. Use the prepared workspace and the same verified inputs as the fusion variants below. The default array does not include this panel.

The team follow-up uses `--residual-gate mean_centered_context_mgelu` with the same benchmark and seeds as `context_mgelu`. Keep its `router-centering/` subdirectory inside the benchmark directory when transferring results. It has a separate source manifest. The original six-model schedule stays unchanged.

Keep each benchmark's result JSON and best weights together under `outputs/residual-feature-gates/<benchmark>` or the corresponding centralized results root. Copy that benchmark directory to `Code/stage4/results/residual-feature-gates/` for analysis. The notebook uses the [supplied implementation](../../../docs/planning/MGELU_visualization-final.zip) with package imports adapted. The new GELU model retains all channels and has a different fit key from `gelu_gate`.

## Table 49 projection widths

Mina asked whether projecting each stream to 128 features before concatenation limits prediction. [Table 49 of the short December 9 draft](../../../docs/manuscript/overleaf_short_2026-12-09.pdf#page=60) also appears as [Table 69 of the full draft](../../../docs/manuscript/overleaf_indepth_2026-12-09.pdf#page=132). This is [Gantt and Details task 59](../../../docs/planning/Research_Project_Plan_Gantt.xlsx).

At each codon, a separate linear layer and tanh transform the DNA, RNA and protein vectors. Joining three 512-wide vectors gives 1,536 features. Joining three 600-wide vectors gives 1,800. Both use a learned map back to 600 before the same TextCNN. Neither uses stream normalization or recurrence. Wider layers add parameters, so a gain alone cannot establish that 128 discarded useful information.

Prepare a separate workspace with the command below. Upload its contents in binary mode to `~/multi-modal-fusion/table49-widths`. The helper uses the encoder-swap caches by default. Set `ARCC_CACHE_ROOT` if the four benchmark folders are elsewhere.

```powershell
python -B execution/arcc/prepare.py fusion_variants --destination "../ARCC Table 49 Projection Widths"
```

```bash
cd "$HOME/multi-modal-fusion/table49-widths" || exit
bash submit_projection_widths.sbatch check
bash submit_projection_widths.sbatch submit
bash submit_projection_widths.sbatch jobs
```

The helper verifies the upload and submits one input check. A successful check releases 12 array tasks with at most two running at once. The `--projection-widths` flag uses the benchmark and seed columns of `batches.tsv` and runs only `projected_concat_512` and `projected_concat_600` per row, giving 24 fits. The seven-fit column applies only to the December 1 panel. For a retry, inspect `outputs/projection-jobs.tsv` and the logs first. Use the same array command with only the failed indices and keep `--projection-widths`.

Retain the source snapshot, logs, predictions and `run-inputs.json` under each benchmark in `outputs/projection-widths-newton/`. The run record includes the widths and parameter counts. Before comparing with `projected_concat` (128), `concat` and `normalized_concat`, match the saved input identities, seed, test rows, labels and training recipe. Compute paired differences from the predictions. Rounded manuscript means cannot supply paired intervals. Stability uses the published split for comparability with this table.

## December 9 recurrence sweep

Mina asked on the December 9 deck for the recurrence at hidden width 256 and 512 and at state
size 128. Her state 64 and three layers were fitted on December 1 and keep their own keys, so
their results still match. These three settings had no arm at all until now; each moves one
constructor argument and nothing else, so a score difference is attributable to that argument.

She also asked that state 128 run at one seed first, with two more only if the first is worth
it. That is a scheduling rule, so it lives here rather than in the model. The `submit` action
launches the seed-0 rows of `batches.tsv` only, rows 0, 3, 6 and 9, one per benchmark: **12
fits instead of 36**. Read that wave before spending the rest.

```bash
cd "$HOME/multi-modal-fusion/fusion-variants-newton" || exit
bash submit_mamba_sweep.sbatch check
bash submit_mamba_sweep.sbatch submit
bash submit_mamba_sweep.sbatch jobs
```

Once the first wave is read and judged worth continuing, `bash submit_mamba_sweep.sbatch seeds`
adds seeds 1 and 2 for all four benchmarks, giving the remaining 24 fits.

Fits are written under `outputs/mamba-sweep-newton/`, a separate folder from the December 1
panel, so a swept fit is never read as one of that panel's. Each run record carries the changed
argument beside the built parameter count. Width 512 holds about ten times the recurrence
parameters of the default, so a gain there is not attributable to the state-space design alone.

## December 1 panel

This recipe trains seven fusion variants on the four BioLangFusion benchmarks at three training seeds, giving **84 fits in twelve training jobs**. Each job fits the seven variants for one benchmark and seed. Every variant changes one thing about a design that has already run, so each is read against that design's saved Newton fits on the same test rows. The rows, splits, encoders and training settings are those of the [Coupled Mamba recipe](../coupled_mamba/README.md).

Follow the [shared Newton guide](../README.md) for account access, binary file transfer, Conda, Slurm allocation and monitoring. This page gives the experiment-specific inputs and commands. Repository-relative links in a copied README refer to the maintained checkout.

## What each job fits

| Variant | Launcher argument | What it changes | Read against | Comment it answers |
| --- | --- | --- | --- | --- |
| Shared recurrence, state size 64 | `coupled_mamba_state64` | The Mamba state size, from 16 to the paper's 64. | `coupled_mamba` | December 1, slide 12 |
| Shared recurrence, three layers | `coupled_mamba_layers3` | The depth, from two layers to the paper's three. | `coupled_mamba` | Slide 12 |
| Shared recurrence, both directions | `coupled_mamba_bidirectional` | A second stack reads each row from its last codon to its first; the two are averaged. It has twice the Mamba parameters. | `coupled_mamba` | Slide 12 |
| Shared recurrence without the TextCNN | `coupled_mamba@mean_readout` | The TextCNN is replaced by a masked mean and a small readout. | `coupled_mamba` | Slide 12 |
| Projected concatenation | `projected_concat` | Every stream is projected to the Mamba width before joining, with no normalization. | `concat` and `mamba_bottleneck` | Slide 10 |
| Normalized concatenation | `normalized_concat` | Every stream is normalized before joining, with BioLangFusion's own widths. | `concat` and `mamba_bottleneck` | Slide 10 |
| GELU gate | `gelu_gate` | Each projected stream gates itself through a GELU; no softmax and no sigmoid. | `mil` and the sigmoid gates | Slide 14 |

No recurrence (`mamba_bottleneck`) projects and normalizes every stream. Plain concatenation projects DNA alone and keeps the RNA and protein widths. The two concatenation variants separate projecting all three streams from normalizing them.

The variants are defined in [fusion_variants.py](../../../Code/shared_code/fusion/fusion_variants.py). Importing that module registers them by name; the launcher imports it before any fit. The benchmarks are `ecoli_proteins` (accuracy) and `cov_vac_degradation`, `fungal_expression` and `mrna_stability` (Spearman correlation), each on its supplied split, with Nucleotide Transformer v2 100M multi-species (`ntv2_100m`), RNA-FM (`rnafm`) and ESM-2 8M (`esm2_8m`).

## Inputs on Newton

The upload folder carries the four benchmark CSVs. The token embeddings stay on Newton and are read in place. Point `ARCC_CACHE_ROOT` at an embeddings directory that holds these twelve folders, each with `meta.json` and every recorded shard:

```text
$ARCC_CACHE_ROOT/
  ecoli_proteins/{ntv2_100m,rnafm,esm2_8m}/
  cov_vac_degradation/{ntv2_100m,rnafm,esm2_8m}/
  fungal_expression/{ntv2_100m,rnafm,esm2_8m}/
  mrna_stability/{ntv2_100m,rnafm,esm2_8m}/
```

The caches the [prediction-head recipe](../prediction_heads/README.md) extracted are these caches, so a workspace that ran its extraction can be named here. The launcher compares each cache's input fingerprint with the packaged CSV and hashes every shard before any fit. No reference fit is read at training time.

## Prepare, upload and check

On your computer, at the repository root:

```bash
python -B execution/arcc/prepare.py fusion_variants --destination "../ARCC Fusion Variants Newton"
```

Upload that folder to Newton as `~/multi-modal-fusion/fusion-variants-newton`. On Newton, after loading the Conda environment as the shared guide describes:

```bash
cd ~/multi-modal-fusion/fusion-variants-newton && export ARCC_PROJECT_ROOT="$PWD"
export ARCC_CACHE_ROOT="$HOME/multi-modal-fusion/prediction-heads-newton/inputs/embeddings"
mkdir -p outputs/logs
python -B run_fusion_variants.py --verify-only
```

## Submit

```bash
job_options=(--account="${ARCC_ACCOUNT:?}" --partition=normal --qos=normal --exclude=evc46 \
  --cpus-per-task=4 --mem=64G --time=24:00:00 --gres=gpu:nvidia_h100_pcie:1)
PREFLIGHT_JOB=$(sbatch --parsable "${job_options[@]}" newton_fusion_variants.sbatch --verify-inputs)
sbatch "${job_options[@]}" --dependency="afterok:${PREFLIGHT_JOB%%;*}" --array="0-11%4" \
  newton_fusion_variants.sbatch
```

Rows 0 to 8 are E. coli, CoV-Vac and fungal expression; rows 9 to 11 are mRNA stability, the largest. A job that reaches its time limit is resubmitted with the same command and its row: completed fits are read back and not refitted. For one variant alone, name it, for example `newton_fusion_variants.sbatch --benchmark ecoli_proteins --seed 0 --design gelu_gate`.

## What comes back

Each fit writes its record, test predictions and weights under `outputs/fusion-variants-newton/<benchmark>/`, beside the `run-inputs.json` that pins the caches, settings and source snapshot. Download the JSON records, not the weights, into `Code/stage4/results/newton_fusion_variants/`. No reading notebook exists yet; the paired comparison with the saved reference fits is written once the fits return.
