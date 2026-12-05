# DNA, ligand and NPInter partner-table fits on Newton

This recipe covers RNA–protein interactions (Step 7, `npinter-matched`), protein–small-molecule affinity (Step 8, `davis` and `kiba`), and the team’s DNA–protein binding extension (`dapseq`). The [Stage 4 protocol map](../../../Code/stage4/README.md#organize-the-preparation-notebooks-around-questions) gives Mina’s step names. Each table embeds every entity once, then fits six models for each of three splits and three training seeds, giving **54 fits in nine training jobs per table**. RPI2241 has its own [Newton recipe](../partner_tasks/README.md).

Follow the [shared Newton guide](../README.md) for account access, binary file transfer, Conda, Slurm allocation and monitoring. The [partner-task notebook](../../../Code/stage4/partner_tasks.ipynb) explains the experiment and reads the results; use the dedicated launcher below for these batches. Repository-relative links in a copied README refer to the maintained checkout.

## The four tables

| Table | Left side and encoder | Right side and encoder | Pairs | Prediction target |
| --- | --- | --- | --- | --- |
| `dapseq` | 15,384 DNA regions, HyenaDNA large | 40 transcription factors, ESM-2 150M | 15,905 | Binding label (7,905 observed positives, 8,000 sampled negatives) |
| `davis` | 379 proteins, ESM-2 150M | 68 ligands, ChemBERTa 77M | 25,772 | Measured pKd |
| `kiba` | 229 proteins, ESM-2 150M | 2,068 ligands, ChemBERTa 77M | 117,657 | Measured KIBA score |
| `npinter-matched` | 6,147 RNAs, RiNALMo Mega | 327 proteins, ESM-2 150M | 22,516 | Binding label (11,258 observed positives, 11,258 degree-matched sampled negatives) |

DAP-seq pairs 201 bp DNA windows with transcription factors. Positive windows are centered on peak summits. Sampled negative windows come from the same chromosome, are GC matched, and are kept away from the factor’s recorded peaks. DNA windows group by 10 kb genomic bin and factors by family. The other tables group by exact sequence or exact SMILES. Binding tables are scored by AUROC and average precision (shown as AUPRC). Affinity tables use Spearman correlation, concordance index and RMSE. About 71% of the DAVIS labels sit at the assay floor of 5.0, so its rank scores need the caution the notebook describes.

The 1,024-token setting lets RiNALMo Mega and ESM-2 150M keep up to 1,022 content tokens after framing tokens. For `npinter-matched`, 5,017 of the 6,147 RNA sequences (82%) exceed 1,022 nucleotides, with a median length of 2,209. Their embeddings represent the first 1,022 nucleotides. The same content limit is reached by 263 of 968 RPI2241 RNA cache entries. Among the proteins, 70 in DAVIS, 42 in KIBA and 41 in `npinter-matched` exceed 1,022 residues. Cache counts include entities that reach the limit exactly and entities that were truncated. Keep those counts with each result. With both partners held out, `npinter-matched` keeps 100 validation pairs and 351 test pairs.

Start with `dapseq`. It is the task Mina asked for, and each table runs independently. `npinter-matched` is the lowest priority because of the truncation above.

## Stage the tables

Preparation copies source only. After the upload folder exists, copy the built tables from the repository into it:

| Folder in the repository | Where it goes in the upload folder |
| --- | --- |
| `Code/stage4/data/pairs/dapseq/` | `inputs/dapseq/` |
| `Code/stage4/data/pairs/davis/` | `inputs/davis/` |
| `Code/stage4/data/pairs/kiba/` | `inputs/kiba/` |
| `Code/stage4/data/pairs/npinter-matched/` | `inputs/npinter-matched/` |

Each folder holds `dataset.json`, `pairs.csv`, `groups.json` and the two entity files. The launcher compares the parsed pairs and labels, split row order and ordered encoder inputs with the [input identity](input-identity.json). That record also identifies each encoder’s pretrained weights and revision. A table identity error can come from a changed input or different label parsing. Check the staged files and environment against the recorded run.

## Prepare the local upload folder

```powershell
$upload = "../ARCC Pair Tables Newton"
python -B execution/arcc/prepare.py pair_tables --destination "$upload"
foreach ($table in "dapseq", "davis", "kiba", "npinter-matched") {
  Copy-Item -LiteralPath "Code/stage4/data/pairs/$table" -Destination "$upload/inputs" -Recurse
}
```

The resulting layout is:

```text
ARCC Pair Tables Newton/
  run_pair_tables.py
  newton_pair_tables.sbatch
  batches.tsv
  input-identity.json
  requirements.txt
  source-snapshot.json
  Code/shared_code/
  inputs/
    dapseq/   davis/   kiba/   npinter-matched/
    pair_entities/            written by extraction
  outputs/
    logs/
    pair-tables-newton/
```

If the upload folder already exists, use the [source update workflow](../README.md#update-an-existing-workspace).

## Upload and verify on Newton

Upload the folder in binary mode to its own Newton workspace.

```bash
export ARCC_PROJECT_ROOT="$HOME/multi-modal-fusion/pair-tables-newton"
```

Follow [Set up your Newton session](../README.md#set-up-your-newton-session), enter the workspace and check the upload, then the staged tables:

```bash
cd "$ARCC_PROJECT_ROOT"
python -B run_pair_tables.py --verify-only
python -B run_pair_tables.py --verify-table
```

The table check runs on CPU. It verifies parsed pair tables, all three splits and the ordered encoder inputs, which are sequences or ligand SMILES. Add `--table dapseq` to check one table. The separate `--verify-inputs` check also reads the completed entity embedding caches.

## Stage the encoder weights

Extraction runs offline and loads each encoder at an exact revision, so stage the four pinned checkpoints in the Hugging Face cache on the login node. Reuse files already present there, and keep the same `HF_HUB_CACHE` for extraction.

```bash
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
hf download multimolecule/hyenadna-large --revision 928e4a8cf67eab56be6e9c517b1a155faca0b1e1 \
  config.json tokenizer_config.json vocab.txt model.safetensors
hf download facebook/esm2_t30_150M_UR50D --revision a695f6045e2e32885fa60af20c13cb35398ce30c \
  config.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors
hf download DeepChem/ChemBERTa-77M-MLM --revision ed8a5374f2024ec8da53760af91a33fb8f6a15ff \
  config.json tokenizer_config.json special_tokens_map.json added_tokens.json vocab.json \
  merges.txt tokenizer.json pytorch_model.bin
hf download multimolecule/rinalmo-mega --revision 5e3a682eb856148fe81f12a25301962c9ffaf0ed \
  config.json tokenizer_config.json vocab.txt model.safetensors
```

`dapseq` needs HyenaDNA and ESM-2 150M; `davis` and `kiba` need ESM-2 150M and ChemBERTa; `npinter-matched` needs RiNALMo and ESM-2 150M. The ESM-2 150M and RiNALMo revisions are the ones the RPI2241 extraction pinned, so those two downloads find the files already staged. The HyenaDNA, RiNALMo and ChemBERTa revisions are the ones in the encoder registry. ChemBERTa publishes its weights at this revision as `pytorch_model.bin` only. Run `hf download` on Newton itself: this version of the hub client keeps the downloaded files in a shared `blobs` folder beside the `models--*` folders, so copying a `models--*` folder from another machine leaves broken links.

## Embed the entities once per table

Replace `PARTITION`, `QOS`, `CPUS`, `MEMORY` and `WALLTIME` with the approved values; memory needs units.

```bash
mkdir -p outputs/logs
job_options=(--account="${ARCC_ACCOUNT:?}" --partition=PARTITION --qos=QOS
  --cpus-per-task=CPUS --mem=MEMORY --time=WALLTIME)
EXTRACT_JOB=$(sbatch --parsable "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --job-name=dapseq-extract newton_pair_tables.sbatch --extract --table dapseq)
EXTRACT_JOB=${EXTRACT_JOB%%;*}
echo "$EXTRACT_JOB"
```

Extraction writes `inputs/pair_entities/<table>/<side>__<modality>__<encoder>/` with `entities.json` and its shards. Each entity is embedded once and reused by every pair, split and seed. Embeddings are stored as float16 at up to 1,024 tokens per entity.

The job writes `inputs/pair_entities/<table>/extraction.json` before the first shard, naming the source snapshot, the table, both checkpoints with their revisions and the observed environment. When both caches are complete it adds the hash of every cache file and marks the record complete. An interrupted extraction resumes from its completed shards in the same workspace, source snapshot and environment; a second run on a complete extraction loads no encoder. Training accepts only a completed extraction whose cache files still match those hashes. To check one by hand, run `python -B run_pair_tables.py --verify-inputs --table dapseq` in a CPU allocation.

## Submit the nine training jobs for a table

`batches.tsv` lists the 36 table, split and seed combinations, nine per table, counted from row 0:

| Table | Rows |
| --- | --- |
| `dapseq` | 0 to 8 |
| `davis` | 9 to 17 |
| `kiba` | 18 to 26 |
| `npinter-matched` | 27 to 35 |

Queue one array per table with its extraction as the success dependency. Each job requests one H100 and the launcher checks the allocated GPU. Set `PAIR_MAX_CONCURRENT` to the number of H100s this array may hold at once, taking other Newton work into account.

```bash
sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --dependency="afterok:${EXTRACT_JOB:?}" --array="0-8%${PAIR_MAX_CONCURRENT:?}" \
  --job-name=dapseq-train newton_pair_tables.sbatch
```

A job array with no arguments after the wrapper trains the row its task index names. For a single retry, use the same options without `--array` and name the job after the wrapper, for example `newton_pair_tables.sbatch --table dapseq --split both --seed 0`, or give its row as `--batch 6`. Check scheduler history before resubmitting. If the extraction has aged out of the queue, confirm it completed with exit code `0:0` before omitting the dependency.

Each job fits the two single-partner baselines, pooled concatenation, bilinear scoring, ungated cross-attention and interleaved Mamba. Interleaved Mamba joins the two token sequences and labels each token by its partner. It shares the Mamba block with the Coupled Mamba reference. All jobs use split seed 42 and the 70/15/15 grouping rule. Training seeds 0, 1 and 2 vary training randomness on that fixed split. The fit settings follow the RPI2241 recipe. AdamW uses learning rate `0.001` and weight decay `0.00001`, with batches of 32 accumulated from slices of 8, at most 50 epochs, and early stopping patience of 5. Binding tasks select checkpoints on validation AUPRC and use balanced positive-class weighting. Affinity tasks select checkpoints on validation Spearman.

The training-label baseline predicts from each partner’s training labels without reading sequences. For binding, the degree baseline multiplies the two partners’ smoothed shares of positive training pairs. For affinity, the baseline averages their smoothed mean training affinities.

No timing exists for these tables on any machine. KIBA has about 85,000 training pairs with proteins up to the token cap, so size its walltime from the `dapseq` and `davis` logs before submitting it.

A table's first training job creates `outputs/pair-tables-newton/<table>/run-inputs.json`, binding the source snapshot, the table, the extraction record and cache files, all three splits, the settings and the observed environment. Later jobs for that table must match it. A retry reuses arms already completed in this Newton run; a fit without the link to this run is refused, and a new extraction cannot replace the caches of a table that already has a run record.

## Retain and return the new evidence

Each fit is saved at `outputs/pair-tables-newton/<table>/held_out_<split>/<arm>__seed<seed>.json`. Scheduler logs are `outputs/logs/pairs-<job-id>.out` and `.err`; the package environment is saved as `outputs/logs/environment-<job-id>.txt`. Expect six completed fit records per job and 54 per table; a submission or job count is not evidence that a grid completed.

Return the whole `outputs/pair-tables-newton/` directory, including each `run-inputs.json`, with the scheduler and environment logs, `input-identity.json`, `source-snapshot.json`, each table's `extraction.json` and each cache's `entities.json`, and the matching source package. The cache shards can stay on Newton. Place the returned fits in their own local folder, such as `Code/stage4/results/newton_pair_tables/`. Statistical comparison and interpretation are a separate analysis of the saved predictions. `npinter-matched` supports the RNA and protein comparison in `Gantt`/`Details` task 47 and the affinity tables support task 48. The DNA with binding protein task has no Gantt ID yet; it follows Mina's request. Preparation does not mark any task complete.
