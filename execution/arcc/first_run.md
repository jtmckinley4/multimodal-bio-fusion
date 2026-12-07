# Your first Newton run: the four recipes Mina asked for

This page is the order to do things in, written for someone who has Newton access and has never submitted a job. It covers the four recipes that carry Mina's December 5 email, her prediction-head plan and her Overleaf comments. The [shared guide](README.md) explains each Newton concept in more detail, and each recipe's own README is the authority on its inputs; this page is the sequence, the macOS commands and the dependencies between them.

Read [What you need before you start](#what-you-need-before-you-start) first. Two of the four recipes can run from nothing. The other two need embedding caches that already exist in a Newton account, and if those are not readable the honest answer is that they wait rather than that they failed.

## What is being run

| Recipe | Fits | Jobs | Needs before it can start |
| --- | --- | --- | --- |
| [GTEx interleaved Mamba](gtex_mamba/README.md) | 15 | 1 extraction, then 15 | Two Hugging Face checkpoints. Builds its own caches. |
| [ROBIN pair tables](pair_tables/README.md) | 108 | 2 extractions, then 18 | Two Hugging Face checkpoints and the two built tables. Builds its own caches. |
| [Prediction heads](prediction_heads/README.md) | 264 | 15 | The four BioLangFusion benchmark caches, which this recipe cannot build. |
| [Region-aware recurrence](fusion_studies/README.md#add-the-coupled-mamba-arms-mina-asked-for) | 48 | 6 | The mRNA-bench inputs and their token caches, which this recipe's workspace builds separately. |

The first two are self-contained: everything they read either travels in the upload or is downloaded from Hugging Face on the login node. **Start with those two.** The second two read caches produced by earlier work, which is Chase's workspace, so they depend on a conversation rather than on a command.

## What you need before you start

Four values from whoever owns the allocation, which this page writes as shell variables so that no command below has to be edited twice:

| Value | Used as | What it is |
| --- | --- | --- |
| Account | `ARCC_ACCOUNT` | The Slurm allocation the jobs charge to. |
| Partition | `PARTITION` | The queue that has the H100 nodes. |
| QOS | `QOS` | The quality-of-service name allowed on that partition. |
| Concurrent GPUs | the `%N` in `--array` | How many H100s one array may hold at once. |

Also ask what walltime, CPU count and memory are reasonable on that partition, because every `sbatch` below needs `--time`, `--cpus-per-task` and `--mem`, and a job that asks for more than the QOS allows is rejected rather than queued.

Off the UCF network, connect the UCF VPN with Cisco Secure Client before anything else. Then check that you can sign in and that there is room for the caches:

```bash
ssh YOUR_NID@newton.ist.ucf.edu
lfs quota -h -u "$USER" /lustre/fs1
```

The GTEx extraction writes about 2,000 rows times three streams of float16 token embeddings, and the `robin-rna-signal` extraction embeds 24,572 compounds. Neither is large by Newton standards, but check the quota before the first extraction rather than after a job dies at 94%.

## Step 1: build the upload folders on your Mac

Open Terminal at the repository. `prepare.py` requires the destination to be a new folder beside the repository, so these land in `CapstoneCourse/` next to `Mina/`:

```bash
cd ~/Desktop/Masters/CapstoneCourse/Mina
python3 -B execution/arcc/prepare.py gtex_mamba --destination "../ARCC GTEx Mamba Newton"
python3 -B execution/arcc/prepare.py pair_tables --destination "../ARCC Pair Tables Newton"
python3 -B execution/arcc/prepare.py prediction_heads --destination "../ARCC Prediction Heads Newton"
```

Run each one without `--destination` first if you want to see the file count and size before it writes anything.

The pair-table recipe packages source only, so copy the two built ROBIN tables into its upload folder. The other four tables are already in Chase's workspace; copy them too only if you are running them yourself:

```bash
upload="../ARCC Pair Tables Newton"
for table in robin-rna robin-rna-signal; do
  cp -R "Code/stage4/data/pairs/$table" "$upload/inputs/"
done
```

Before uploading a table, confirm it still matches the recorded input identity. This is the check that caught the DAVIS record being out of step with its own table, and it costs a second:

```bash
python3 -B execution/arcc/pair_tables/record_table_identity.py robin-rna --check
python3 -B execution/arcc/pair_tables/record_table_identity.py robin-rna-signal --check
```

## Step 2: copy the folders to Newton

The shared guide describes WinSCP, which is Windows. On a Mac use `rsync` over SSH, which resumes an interrupted copy and does not need a GUI. Make the workspaces first, then copy the **contents** of each folder, which is what the trailing slash on the source does:

```bash
ssh YOUR_NID@newton.ist.ucf.edu 'mkdir -p ~/multi-modal-fusion/{gtex-mamba-newton,pair-tables-newton,prediction-heads-newton}'

cd ~/Desktop/Masters/CapstoneCourse
rsync -av --partial "ARCC GTEx Mamba Newton/" \
  YOUR_NID@newton.ist.ucf.edu:~/multi-modal-fusion/gtex-mamba-newton/
rsync -av --partial "ARCC Pair Tables Newton/" \
  YOUR_NID@newton.ist.ucf.edu:~/multi-modal-fusion/pair-tables-newton/
rsync -av --partial "ARCC Prediction Heads Newton/" \
  YOUR_NID@newton.ist.ucf.edu:~/multi-modal-fusion/prediction-heads-newton/
```

`robin-rna-signal` carries a 31.5 MB table, so the pair-table copy is the slow one. If a transfer is interrupted, run the same command again: `rsync` sends only what is missing.

## Step 3: one Conda environment for all three workspaces

All three uploads carry the same `requirements.txt`, which is [`execution/arcc/requirements.txt`](requirements.txt). One environment therefore serves all of them, and building it once is the difference between twenty minutes and an hour. Create it from whichever workspace you are in first:

```bash
cd ~/multi-modal-fusion/gtex-mamba-newton
module load "$ARCC_ANACONDA_MODULE"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create --prefix ~/multi-modal-fusion/arcc-env python=3.11 --yes
conda activate ~/multi-modal-fusion/arcc-env
python -m pip install --requirement requirements.txt
```

Ask ARCC staff for the current Anaconda module name, which is the `ARCC_ANACONDA_MODULE` every wrapper requires; `module avail anaconda` lists what is installed. From then on, every session is four lines:

```bash
export ARCC_ANACONDA_MODULE="THE_MODULE_NAME"
export ARCC_CONDA_ENV="$HOME/multi-modal-fusion/arcc-env"
export ARCC_ACCOUNT="THE_ALLOCATION"
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
```

Put those four lines in a file and `source` it, because every `sbatch` below reads them from the environment.

## Step 4: stage the frozen encoders once

Extraction runs offline, so the weights have to be in the Hugging Face cache before any extraction job starts. Run these **on Newton**, on the login node, not on your Mac: this hub client keeps the downloaded files in a shared `blobs` folder, so a `models--*` folder copied from another machine arrives with broken links.

GTEx needs two checkpoints:

```bash
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
hf download InstaDeepAI/nucleotide-transformer-v2-100m-multi-species \
  --revision f34324c6fde36a4f635f0f1f06cac5d25acd6798 \
  config.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors
hf download facebook/esm2_t30_150M_UR50D --revision a695f6045e2e32885fa60af20c13cb35398ce30c \
  config.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors
```

The nucleotide revision is the one in the encoder registry. The registry pins no revision for ESM-2 150M, so this uses the commit the RPI2241 extraction pinned, which is the same protein weights every other recipe in this folder reads; a GTEx protein stream from different weights would not be comparable with them.

The ROBIN tables need RiNALMo Mega and ChemBERTa, which are the third and fourth commands in the [pair-table weight staging section](pair_tables/README.md#stage-the-encoder-weights). Use that section's exact revisions rather than retyping them here, because a revision is what makes two extractions comparable. If `hf` is not on the path, it comes from the environment you just built, so activate it first.

If a `hf download` fails for a checkpoint whose revision this repository pins, do not substitute `main`. The pinned revision is recorded in every fit's identity, and a fit against different weights is a different experiment that will be read as the same one.

## Step 5: run the GTEx recipe

This is the one to run first. It has the fewest moving parts, the smallest extraction, and it answers an Overleaf comment on its own.

```bash
cd ~/multi-modal-fusion/gtex-mamba-newton
export ARCC_PROJECT_ROOT="$PWD"
python -B run_gtex_mamba.py --verify-only
mkdir -p outputs/logs
```

`--verify-only` runs on the login node and checks that every uploaded file still has the hash preparation recorded. If it names a file, the upload is incomplete or was copied in text mode; copy that file again before going further.

Then the one extraction job, and the fifteen fits that depend on it:

```bash
job_options=(--account="${ARCC_ACCOUNT:?}" --partition=PARTITION --qos=QOS
  --cpus-per-task=CPUS --mem=MEMORY --time=WALLTIME)

EXTRACT_JOB=$(sbatch --parsable "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --job-name=gtex-extract newton_gtex_mamba.sbatch --extract)
EXTRACT_JOB=${EXTRACT_JOB%%;*}
echo "extraction is job $EXTRACT_JOB"

sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --dependency="afterok:$EXTRACT_JOB" --array="0-14%2" \
  --job-name=gtex-train newton_gtex_mamba.sbatch
```

The `afterok` dependency is what makes this safe to submit in one sitting: the fifteen training jobs sit in the queue until extraction exits cleanly, and if extraction fails they are cancelled rather than starting against a half-built cache. The `%2` holds two H100s at once; raise it to whatever the allocation allows.

Before trusting the fits, read `inputs/gtex_caches/extraction.json` and confirm `"state": "complete"`. A training job refuses an incomplete extraction, so a queue full of failed tasks with that message means extraction did not finish, not that the recipe is broken.

## Step 6: run the two ROBIN tables

Same shape, two extractions because the two tables have different compound sets and keep separate caches:

```bash
cd ~/multi-modal-fusion/pair-tables-newton
export ARCC_PROJECT_ROOT="$PWD"
python -B run_pair_tables.py --verify-only
python -B run_pair_tables.py --verify-table --table robin-rna
python -B run_pair_tables.py --verify-table --table robin-rna-signal
mkdir -p outputs/logs
```

Then, for each table in turn, using the same `job_options`:

```bash
for table in robin-rna robin-rna-signal; do
  JOB=$(sbatch --parsable "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
    --job-name="$table-extract" newton_pair_tables.sbatch --extract --table "$table")
  echo "$table extraction is ${JOB%%;*}"
done
```

`robin-rna` is rows 36 to 44 of `batches.tsv` and `robin-rna-signal` is rows 45 to 53. Submit each array against its own extraction's job ID:

```bash
sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --dependency="afterok:ROBIN_RNA_EXTRACT_JOB" --array="36-44%2" \
  --job-name=robin-rna-train newton_pair_tables.sbatch

sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 \
  --dependency="afterok:ROBIN_SIGNAL_EXTRACT_JOB" --array="45-53%2" \
  --job-name=robin-signal-train newton_pair_tables.sbatch
```

Run `robin-rna` first and read its logs before submitting the signal table. `robin-rna` has about 4,800 training pairs; `robin-rna-signal` has roughly 250,000, about three times KIBA's, and no walltime estimate for it exists on any machine. Sizing the second from the first is cheaper than watching nine tasks hit the walltime at once.

## Step 7: the two recipes that need Chase's caches

**Prediction heads** reads the four BioLangFusion benchmark caches and has no extraction mode of its own: `ARCC_CACHE_ROOT` has to point at a directory that already holds `ecoli_proteins/`, `cov_vac_degradation/`, `fungal_expression/` and `mrna_stability/`, each with `ntv2_100m`, `rnafm` and `esm2_8m`, and `ecoli_proteins` also with `mrnafm`. Those were built for the encoder swaps. Three ways forward, in order of cost:

1. Chase's encoder-swap workspace is readable from your account, and you point `ARCC_CACHE_ROOT` at it. One command, nothing to rebuild.
2. Chase copies the caches into your workspace, or grants group read access to that directory.
3. Nobody can read them, and the caches are rebuilt from [`Code/stage3/blf_token_embeddings.ipynb`](../../Code/stage3/blf_token_embeddings.ipynb). This is a GPU job over four benchmarks and four encoders and is by far the largest single piece of compute in this list.

Each cache also has to carry the input fingerprint and shard checksums written at its extraction; the launcher refuses one without them and compares the fingerprint against the rows in the packaged CSV. A cache that was built before those records existed is not usable here, which is worth asking Chase before assuming option 1 works.

Once the path is settled:

```bash
cd ~/multi-modal-fusion/prediction-heads-newton
export ARCC_PROJECT_ROOT="$PWD"
export ARCC_CACHE_ROOT="PATH_TO_THE_BENCHMARK_EMBEDDINGS"
python -B run_prediction_heads.py --verify-only
mkdir -p outputs/logs
sbatch "${job_options[@]}" newton_prediction_heads.sbatch --verify-inputs
sbatch "${job_options[@]}" --gres=gpu:nvidia_h100_pcie:1 --array="0-14%2" \
  newton_prediction_heads.sbatch
```

That array is 264 fits in fifteen jobs, and rows 12 to 14 are the stability set, which carries 32 fits each because the plan's H5 ablations run there. Those three are the long ones.

**The region-aware recurrence arms** run inside the existing fusion-studies workspace rather than a new upload, because they need the mRNA-bench tables, the homology map and the token caches that workspace already stages. The submission is in [that recipe's README](fusion_studies/README.md#add-the-coupled-mamba-arms-mina-asked-for): `--region-mamba --action train` with the four RNA-FM fit keys, for each of three seeds, and the RiNALMo keys after the RNA-FM arms have run. Send them to their own `--output-root` so the earlier panel evidence stays where it is.

## Step 8: watch the queue

```bash
squeue --me                                   # what is running or waiting
squeue --me --start                           # when a queued job might start
sacct -X --starttime today --format=JobID,JobName%22,State,Elapsed,ExitCode
tail -f outputs/logs/gtex-JOBID.out           # a running job's output
```

`State` is what to read. `COMPLETED` with `ExitCode 0:0` is a finished fit. `TIMEOUT` means the walltime was too short and the job can be submitted again, because a completed fit is read back rather than retrained. `FAILED` needs the `.err` file before resubmitting anything.

A resubmission is safe by design across all four recipes: each writes one JSON per fit and reads a completed one back instead of refitting it. What is not safe is changing the upload between submissions, because every job in a run is pinned to one source snapshot and will refuse to join a run that read different sources.

## Step 9: what to bring back

For each workspace, from your Mac:

```bash
cd ~/Desktop/Masters/CapstoneCourse
rsync -av YOUR_NID@newton.ist.ucf.edu:~/multi-modal-fusion/gtex-mamba-newton/outputs/ \
  "ARCC GTEx Mamba Newton/outputs/"
```

**Bring back the `.checkpoint` files, not only the JSON.** `.gitignore` excludes `*.checkpoint`, so they are easy to leave behind, and the plan's Stage A, which trains each prediction head on a frozen fusion, needs exactly those weights. Without them Stage A means refitting every fusion from scratch. This applies to the prediction-head fits above all, and it is worth saying to Chase about the runs already in flight.

Also bring back `outputs/logs/environment-*.txt` from the first job of each run. It is the package list the fits actually ran under, and it is the only record of that once the environment changes.

## If there is only time for some of it

In this order. Each line is useful on its own, and each is a thing Mina asked for:

1. **GTEx extraction plus the three-stream variant at seed 0.** One extraction and one fit. It makes the GTEx column of the deck real rather than planned.
2. **`robin-rna`, all nine jobs, 54 fits.** The smallest table, and the one that answers whether a continuous RNA endpoint behaves differently from a binary one.
3. **Prediction heads rows 0 to 2**, the E. coli set at three seeds, if the caches turn out to be readable. That is the headline row of the plan's comparison.
4. Everything else, in whatever order the queue allows.

What does not need a decision from Mina first is anything in steps 5 and 6: both recipes' panels are already what her email and comments asked for. What does need her word is whether the H5 ablations belong on `mrna_stability` alone, which is where the recipe puts them, and which comparison carries the headline.
