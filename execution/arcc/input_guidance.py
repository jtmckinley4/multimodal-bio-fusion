"""
Explain which inputs travel with an experiment and which to locate on Newton.

prepare.py uses this module to show what belongs in the upload and which files
the experiment needs separately. The printed commands help you check those
files from your own Newton account before submitting jobs.
"""

from textwrap import dedent


# -------- Inputs for each experiment --------


def describe_inputs(recipe, experiment="full"):
    """
    List what the upload contains, what Newton needs, and how to check it.
    """
    if recipe == "partner_tasks":
        return {
            "packaged": [
                "Partner-task Python helpers, command-line launcher, Slurm wrapper, "
                "nine-row batch plan, source/input identity records and Python package versions. "
                "No notebook, dataset, embeddings or previous fit is copied."
            ],
            "newton_needs": [
                "Copy the tracked Code/stage4/data/pairs/rpi2241/ folder to inputs/rpi2241/. "
                "Verify the parsed pairs, split row order and encoder inputs before submitting extraction.",
                "Build the RiNALMo Mega and ESM-2 150M entity embedding caches once with the GPU "
                "extraction job, or verify compatible prebuilt caches in inputs/pair_entities/.",
                "All nine training jobs reuse the same verified caches.",
                "New fit evidence belongs under outputs/rpi2241-newton/ and logs under "
                "outputs/logs/. Preparation updates manage source files only; staged inputs "
                "and outputs remain outside the update inventory.",
            ],
            "verify": [
                "python -B run_partner_tasks.py --verify-only",
                "python -B run_partner_tasks.py --verify-table",
                "python -B run_partner_tasks.py --verify-inputs",
            ],
        }
    if recipe == "pair_variants":
        return {
            "packaged": [
                "Partner-task Python helpers, the interleaved Mamba variants, command-line "
                "launcher, Slurm wrapper, nine-row batch plan, the partner-table recipe's "
                "source/input identity record and Python package versions. No notebook, table, "
                "embeddings or previous fit is copied."
            ],
            "newton_needs": [
                "Stage the built table from Code/stage4/data/pairs/npinter-matched/ at "
                "inputs/npinter-matched/, with dataset.json, pairs.csv, groups.json and both "
                "entity files.",
                "The pinned RiNALMo Mega and ESM-2 150M weights must be in the Hugging Face hub "
                "cache. Extraction runs offline, embeds the table's entities once into "
                "inputs/pair_entities/ and records the result in extraction.json.",
                "New fit evidence belongs under outputs/pair-variants-newton/ and logs under "
                "outputs/logs/. Preparation updates manage source files only; the staged table, "
                "caches and outputs remain outside the update inventory.",
            ],
            "verify": [
                "python -B run_pair_variants.py --verify-only",
                "python -B run_pair_variants.py --verify-table --table npinter-matched",
                "python -B run_pair_variants.py --verify-inputs --table npinter-matched",
            ],
        }
    if recipe == "pair_tables":
        return {
            "packaged": [
                "Partner-task Python helpers, command-line launcher, Slurm wrapper, 54-row "
                "batch plan, source/input identity records, the identity recorder and Python "
                "package versions. No notebook, table, embeddings or previous fit is copied."
            ],
            "newton_needs": [
                "Stage the built tables from Code/stage4/data/pairs/ at inputs/dapseq/, "
                "inputs/davis/, inputs/kiba/, inputs/npinter-matched/, inputs/robin-rna/ and "
                "inputs/robin-rna-signal/, "
                "each with dataset.json, pairs.csv, groups.json and both entity files. One "
                "table is enough to start.",
                "Stage the pinned HyenaDNA large, ESM-2 150M, ChemBERTa 77M and RiNALMo Mega "
                "weights in the Hugging Face hub cache with the guide's hf download "
                "commands. Extraction runs offline, embeds each table's entities once into "
                "inputs/pair_entities/ and records the result in extraction.json.",
                "New fit evidence belongs under outputs/pair-tables-newton/ and logs under "
                "outputs/logs/. Preparation updates manage source files only; staged tables, "
                "caches and outputs remain outside the update inventory.",
            ],
            "verify": [
                "python -B run_pair_tables.py --verify-only",
                "python -B run_pair_tables.py --verify-table",
                "python -B run_pair_tables.py --verify-inputs --table dapseq",
            ],
        }
    if recipe == "prediction_heads":
        return {
            "packaged": [
                "Three-stream trainer, replacement prediction heads, command-line launcher, "
                "Slurm wrapper, fifteen-row batch plan, Python package versions and the "
                "E. coli, CoV-Vac, fungal and stability benchmark CSVs. No notebook, "
                "embeddings or reference fit is copied."
            ],
            "newton_needs": [
                "Set ARCC_CACHE_ROOT to the embeddings directory containing ecoli_proteins/, "
                "cov_vac_degradation/, fungal_expression/ and mrna_stability/. Each benchmark "
                "needs ntv2_100m, rnafm and esm2_8m, and ecoli_proteins also needs mrnafm, "
                "with meta.json and every recorded shard.",
                "The caches need the input fingerprint and shard checksums written at "
                "extraction. A cache without them is refused.",
                "With no readable cache directory, submit the wrapper with --extract once on "
                "a GPU node: it builds all thirteen caches under ARCC_CACHE_ROOT from the "
                "packaged CSVs, after the four checkpoints are staged with hf download.",
                "New fit evidence belongs under outputs/prediction-heads-newton/ and logs "
                "under outputs/logs/. Preparation updates manage source files only.",
            ],
            "verify": [
                "python -B run_prediction_heads.py --verify-only",
                'python -B run_prediction_heads.py --verify-inputs --cache-root "${ARCC_CACHE_ROOT:?}"',
            ],
        }
    if recipe == "gtex_mamba":
        return {
            "packaged": [
                "Three-stream trainer, the interleaved Mamba aggregation, the pilot cache "
                "extraction, command-line launcher, Slurm wrapper, twelve-row batch plan, "
                "Python package versions and the published GTEx pilot table. No notebook, "
                "embeddings or previous fit is copied."
            ],
            "newton_needs": [
                "Stage the pinned Nucleotide Transformer v2 100M and ESM-2 150M weights in "
                "the Hugging Face hub cache with the guide's hf download commands. "
                "Extraction runs offline.",
                "Run the extraction job once on a GPU node. It embeds the pilot's DNA, RNA "
                "and protein streams into inputs/gtex_caches/ and records the sources, crops "
                "and runtime in extraction.json. The pilot's caches are not in the "
                "repository, so no training job can start before it finishes.",
                "All twelve training jobs reuse that one completed extraction. A fit is "
                "refused if the pilot table or the recorded runtime changed after it.",
                "New fit evidence belongs under outputs/gtex-mamba-newton/ and logs under "
                "outputs/logs/. Preparation updates manage source files only; staged caches "
                "and outputs remain outside the update inventory.",
            ],
            "verify": [
                "python -B run_gtex_mamba.py --verify-only",
                "python -B run_gtex_mamba.py --verify-inputs",
            ],
        }
    if recipe == "rinalmo_sizes":
        return {
            "packaged": [
                "Three-stream trainer, encoder registry, command-line launcher, Slurm wrapper, "
                "six-row batch plan, Python package versions and the E. coli benchmark CSV. "
                "No notebook, embeddings or reference fit is copied."
            ],
            "newton_needs": [
                "Stage the pinned RiNALMo Micro and RiNALMo Giga weights, and the Nucleotide "
                "Transformer v2 100M and ESM-2 8M weights, in the Hugging Face hub cache with "
                "the guide's hf download commands.",
                "Set ARCC_CACHE_ROOT to a directory for this recipe's E. coli caches and submit "
                "the wrapper with --extract once on a GPU node. It builds four caches: DNA, "
                "protein and one per RiNALMo size. Complete caches are read back, not rebuilt.",
                "All six training jobs reuse those caches. New fit evidence belongs under "
                "outputs/rinalmo-sizes-newton/ and logs under outputs/logs/. Preparation "
                "updates manage source files only.",
            ],
            "verify": [
                "python -B run_rinalmo_sizes.py --verify-only",
                'python -B run_rinalmo_sizes.py --verify-inputs --cache-root "${ARCC_CACHE_ROOT:?}"',
            ],
        }
    if recipe == "logit_correction":
        return {
            "packaged": [
                "Three-stream readers, the logit-correction module, command-line launcher, Slurm "
                "wrapper, six-row batch plan, Python package versions and the E. coli benchmark "
                "CSV. No notebook, embeddings or earlier fit is copied."
            ],
            "newton_needs": [
                "Set ARCC_CACHE_ROOT to the embeddings directory containing ecoli_proteins/ with "
                "ntv2_100m, rnafm, mrnafm and esm2_8m, each with meta.json and every recorded shard.",
                "The caches need the input fingerprint and shard checksums written at "
                "extraction. A cache without them is refused.",
                "Run the staged-input check on a compute node. It reads the rows and hashes "
                "every shard without extracting embeddings or training.",
                "New fit evidence belongs under outputs/logit-correction-newton/ and logs under "
                "outputs/logs/. Preparation updates manage source files only.",
            ],
            "verify": [
                "python -B run_logit_correction.py --verify-only",
                'python -B run_logit_correction.py --verify-inputs --cache-root "${ARCC_CACHE_ROOT:?}"',
            ],
        }
    if recipe == "fusion_variants":
        return {
            "packaged": [
                "Three-stream trainer, the Coupled Mamba helpers, the December 1 fusion variants "
                "and the replacement prediction heads, command-line launcher, Slurm wrapper, "
                "twelve-row batch plan, Python package versions and the E. coli, CoV-Vac, fungal "
                "and stability benchmark CSVs. No notebook, embeddings or earlier fit is copied."
            ],
            "newton_needs": [
                "Set ARCC_CACHE_ROOT to the embeddings directory containing ecoli_proteins/, "
                "cov_vac_degradation/, fungal_expression/ and mrna_stability/. Each benchmark "
                "needs ntv2_100m, rnafm and esm2_8m with meta.json and every recorded shard.",
                "The caches need the input fingerprint and shard checksums written at "
                "extraction. A cache without them is refused.",
                "Run the staged-input check on a compute node. It reads the rows and hashes "
                "every shard without extracting embeddings or training.",
                "New fit evidence belongs under outputs/fusion-variants-newton/ and logs under "
                "outputs/logs/. Preparation updates manage source files only.",
            ],
            "verify": [
                "python -B run_fusion_variants.py --verify-only",
                'python -B run_fusion_variants.py --verify-inputs --cache-root "${ARCC_CACHE_ROOT:?}"',
            ],
        }
    if recipe == "coupled_mamba":
        return {
            "packaged": [
                "Three-stream trainer and Coupled Mamba helpers, command-line launcher, Slurm "
                "wrapper, twelve-row batch plan, Python package versions and the E. coli, "
                "CoV-Vac, fungal and stability benchmark CSVs. No notebook, embeddings, "
                "reference fit or previous Mamba fit is copied."
            ],
            "newton_needs": [
                "Set ARCC_CACHE_ROOT to the embeddings directory containing ecoli_proteins/, "
                "cov_vac_degradation/, fungal_expression/ and mrna_stability/. Each benchmark "
                "needs ntv2_100m, rnafm and esm2_8m with meta.json and every recorded shard.",
                "The caches need the input fingerprint and shard checksums written at "
                "extraction. A cache without them is refused; this recipe does not read "
                "recovery records.",
                "Run the staged-input check on a compute node. It reads the rows and hashes "
                "every shard without extracting embeddings or training.",
                "New fit evidence belongs under outputs/coupled-mamba-newton/ and logs under "
                "outputs/logs/. Preparation updates manage source files only.",
            ],
            "verify": [
                "python -B run_coupled_mamba.py --verify-only",
                'python -B run_coupled_mamba.py --verify-inputs --cache-root "${ARCC_CACHE_ROOT:?}"',
            ],
        }
    if recipe == "grouped_stability":
        return {
            "packaged": [
                "Grouped-stability notebook, stability CSV, Python helpers, launcher "
                "and package versions."
            ],
            "newton_needs": [
                "Set ARCC_CACHE_ROOT to the directory containing mrna_stability/. "
                "That benchmark needs ntv2_100m, rnafm, mrnafm and esm2_8m.",
                "Set ARCC_KERNEL to the name of your registered notebook kernel.",
                "The sample check tells you whether you can read two files per encoder. "
                "Training also checks which rows the embeddings describe and verifies "
                "the contents of the embedding files against their recorded hashes.",
            ],
            "verify": [
                'python -B run_grouped_stability.py --verify-only --kernel "${ARCC_KERNEL:?}"',
                _sample_embedding_check_command(
                    "mrna_stability", "ntv2_100m rnafm mrnafm esm2_8m"
                ),
            ],
        }
    if recipe == "fusion_studies":
        return {
            "packaged": [
                "Four study notebooks, Python helpers, launchers, a list of expected "
                "input files and hashes, and Python package versions."
            ],
            "newton_needs": [
                "Correction, gates and attention reuse benchmark CSVs, embeddings and "
                "saved Newton reference predictions. Set ARCC_REFERENCE_ROOT to the "
                "workspace with the completed encoder swaps.",
                "Correction and gates also use saved weights for the prediction heads. "
                "For stability correction, supply the grouped split and its matching fits.",
                "For Step 6, biological region alignment and position-wise gating, point "
                "REGION_DATA_ROOT at the two human "
                "Parquet tables and the homology map. Use the recorded versions of "
                "RNA-FM, RiNALMo-mega and ESM-2 8M.",
                "For a new Step 6 cohort, prepare the split and extract the token embeddings "
                "once. For the focused human half-life panel, reuse the saved split and "
                "RNA-FM and ESM-2 8M caches.",
            ],
            "verify": [
                "python -B run_fusion_study.py --verify-only",
                'python -B verify_inputs.py --scope references --reference-root "${ARCC_REFERENCE_ROOT:?}"',
                'python -B verify_inputs.py --scope regions --region-data-root '
                '"${REGION_DATA_ROOT:-$ARCC_PROJECT_ROOT/inputs/mrnabench}" '
                '--hf-hub-root "${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"',
            ],
        }
    if recipe != "encoder_swaps":
        raise ValueError(f"Unknown ARCC recipe: {recipe}")

    package_check = "python -B run_encoder_swaps.py --verify-only"
    if experiment == "rna_encoder_swaps":
        return {
            "packaged": [
                "The three retained benchmark CSVs, fixed Phase A selection records, "
                "encoder-swap notebook and source, and the RNA Encoder Swaps Slurm launcher.",
            ],
            "newton_needs": [
                "Set ARCC_REFERENCE_ROOT to the completed encoder-swap workspace. "
                "The new workspace checks its original RiNALMo seed-0 concatenation records.",
                "Set ARCC_CACHE_ROOT to the original NT v2 100M and ESM-2 8M caches. "
                "Stage the same pinned RNAErnie, ERNIE-RNA and NucleicBERT weights used for E. coli.",
                "Build one new RNA cache per benchmark and encoder, then train seeds 0, 1 and 2.",
            ],
            "verify": ["python -B run_encoder_swaps.py --verify-only"],
        }
    if experiment == "ecoli_nucleicbert":
        return {
            "packaged": [
                "Encoder-swap notebook, NucleicBERT loader, E. coli CSV, "
                "original validation records, and the Newton launcher."
            ],
            "newton_needs": [
                "Stage the authors' pretrained.pt from Zenodo record 16989562 "
                "on Newton and set NUCLEICBERT_CHECKPOINT to its absolute path.",
                "Reuse the completed encoder-swap workspace for the RiNALMo "
                "references and frozen E. coli DNA and protein embeddings.",
                "Build the NucleicBERT RNA cache once under extension_embeddings/. "
                "Run MIL gating for seeds 0, 1 and 2 before concatenation and RNA-only.",
            ],
            "verify": [
                package_check,
                'printf \'170a248d9e82dc9707c00ee7b4e0ac8d  %s\\n\' '
                '"${NUCLEICBERT_CHECKPOINT:?}" | md5sum -c -',
                _sample_embedding_check_command("ecoli_proteins", "ntv2_100m esm2_8m"),
                'test -d "${ARCC_REFERENCE_ROOT:?}/outputs/phaseB/ecoli_proteins/rinalmo"',
            ],
        }
    if experiment == "ecoli_ernie":
        return {
            "packaged": [
                "Encoder-swap notebook, Python helpers, launcher, package versions, "
                "E. coli CSV and original validation records for the gated head."
            ],
            "newton_needs": [
                "Set ARCC_CACHE_ROOT to the embeddings directory containing the saved "
                "E. coli DNA and protein embeddings.",
                "Set ARCC_REFERENCE_ROOT to the completed encoder-swap workspace "
                "containing the RiNALMo comparison.",
                "For the RNA-only follow-up, reuse the frozen RNAErnie and ERNIE-RNA "
                "caches under extension_embeddings/. If the caches have never been built, "
                "the encoder-swaps README gives the pinned checkpoint files and extraction job.",
                "The checks sample the original and extension caches and locate the "
                "RiNALMo references. Check the pretrained files only before extraction.",
            ],
            "verify": [
                package_check,
                _sample_embedding_check_command("ecoli_proteins", "ntv2_100m esm2_8m"),
                _sample_embedding_check_command(
                    "ecoli_proteins", "rnaernie ernierna",
                    cache_root='${ARCC_NEW_CACHE_ROOT:-${ARCC_PROJECT_ROOT:?}/extension_embeddings}',
                ),
                'test -d "${ARCC_REFERENCE_ROOT:?}/outputs/phaseB/ecoli_proteins/rinalmo"',
                'hub="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"',
                'ls -lL "$hub"/models--LLM-EDA--RNAErnie/snapshots/df26681ed44bb671b61536c5e2a196d6058a44f7/'
                '{config.json,tokenizer_config.json,special_tokens_map.json,vocab.txt,model.safetensors}',
                'ls -lL "$hub"/models--multimolecule--ernierna/snapshots/9f6099b85d61f7567d4e1ed1e92e1de85fdfd292/'
                '{config.json,tokenizer_config.json,vocab.txt,model.safetensors}',
            ],
        }
    if experiment not in (None, "full"):
        raise ValueError(f"Unknown encoder-swap panel: {experiment}")
    return {
        "packaged": [
            "Encoder-swap notebook, Python helpers, launcher, package versions, "
            "four benchmark CSVs and the original validation selection records."
        ],
        "newton_needs": [
            "Set ARCC_CACHE_ROOT to the saved embeddings for the original and replacement "
            "encoders used by your benchmarks.",
            "Include recovery-records.json for older caches that require it.",
            "The first command verifies the uploaded files. The second lists the metadata "
            "files in the embeddings directory. Training checks whether those embeddings "
            "match the requested fit.",
        ],
        "verify": [
            package_check,
            'find "${ARCC_CACHE_ROOT:?}" -mindepth 3 -maxdepth 3 -name meta.json -print',
        ],
    }


# -------- Build the sample embedding file check --------


def _sample_embedding_check_command(
    benchmark, encoders, *, cache_root='${ARCC_CACHE_ROOT:?Set the embedding cache path}',
):
    """
    Return a terminal command that checks whether Newton can read each encoder's
    metadata file and its first file of saved embeddings.
    """
    # The parentheses keep a failed check from closing the user's Newton shell.
    return dedent(
        f"""
        (
            cache_root="{cache_root}"
            for encoder in {encoders}; do
                directory="$cache_root/{benchmark}/$encoder"
                for filename in meta.json shard_00000.npz; do
                    if ! test -r "$directory/$filename"; then
                        echo "Unreadable: $directory/$filename"
                        exit 1
                    fi
                done
            done
        )
        """
    ).strip()
