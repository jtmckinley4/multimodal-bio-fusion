"""
Verify a prepared partner-table workspace, embed one table's entities, or train one table,
split and seed on Newton. Each training job runs the six declared arms through the shared
pair-study code.
"""

import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

# Prepared launchers run beside the helper. Repository imports use the same source.
if (Path(__file__).with_name("newton_layout.py").is_file()
        and str(Path(__file__).resolve().parent) in sys.path):
    from newton_layout import output_lock, workspace_path
else:
    from execution.arcc.newton_layout import output_lock, workspace_path


WORKSPACE = Path(__file__).resolve().parent
# DNA with binding protein, the two protein with ligand affinity tables, the larger RNA
# with binding protein table, then RNA with small molecule twice: the hit calls, and the
# microarray Z-score they were made from. batches.tsv keeps this order, nine rows per table.
TABLES = ("dapseq", "davis", "kiba", "npinter-matched", "robin-rna", "robin-rna-signal")
SPLITS = ("left", "right", "both")
SEEDS = (0, 1, 2)
EXPECTED_GPU = "NVIDIA H100 PCIe"
DEVICE = "cuda:0"
CACHES = "inputs/pair_entities"
OUTPUTS = "outputs/pair-tables-newton"
FAST_OUTPUTS = "outputs/optimized"
EXTRACTION_SCHEMA = "pair-tables-newton.extraction.v1"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_package(root):
    """Check the prepared sources before importing any experiment code."""
    contents = workspace_path(root, "source-snapshot.json").read_bytes()
    snapshot = json.loads(contents)
    if snapshot.get("schema") != "pair-tables.package.v1":
        raise ValueError("Prepare the pair_tables recipe before running this launcher.")

    names = set()
    for entry in snapshot["files"]:
        name = entry["destination"]
        if name.casefold() in names:
            raise ValueError(f"Duplicate prepared source: {name}")
        names.add(name.casefold())
        path = workspace_path(root, name)
        if not path.is_file() or sha256(path) != entry["initial_copy_sha256"]:
            raise ValueError(f"Missing or changed prepared source: {name}")
    required = {
        "run_pair_tables.py", "input-identity.json", "batches.tsv",
        "code/shared_code/fusion/pair_study.py",
    }
    if not required <= names:
        raise ValueError(f"Missing package entries: {sorted(required - names)}")
    print(f"Verified {len(names)} files against the prepared source snapshot.")
    return hashlib.sha256(contents).hexdigest()


def batch_row(root, index):
    """The table, held-out side and seed on one row of the packaged schedule, from zero."""
    with workspace_path(root, "batches.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not 0 <= index < len(rows):
        raise ValueError(f"batches.tsv has rows 0 to {len(rows) - 1}; got {index}.")
    table, split, seed = rows[index]["table"], rows[index]["held_out"], int(rows[index]["seed"])
    if table not in TABLES or split not in SPLITS or seed not in SEEDS:
        raise ValueError(f"batches.tsv row {index} is outside the declared panel.")
    return table, split, seed


def check_gpu(torch, expected_gpu):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Extraction and training require an allocated Slurm job.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one allocated CUDA GPU to the partner-table job.")
    name = torch.cuda.get_device_name(0)
    if not expected_gpu.strip() or expected_gpu.casefold() not in name.casefold():
        raise RuntimeError(f"Unexpected GPU: {name} (expected {expected_gpu}).")
    return name


def read_table(root, table, reference):
    """Match parsed pairs and labels, the three splits and the ordered encoder inputs.

    The comparison is on content the readers return, not file bytes, so a checkout that
    rewrote line endings still passes while a changed pair, label, group or sequence fails.
    """
    from shared_code.fusion import entity_embeddings, pair_sources, pair_study, pair_tasks

    table_dir = workspace_path(root, f"inputs/{table}")
    if not (table_dir / "dataset.json").is_file():
        raise ValueError(f"Stage the built {table} table at inputs/{table}/ first.")
    expected = reference["tables"][table]
    frame = pair_sources.read_pair_dataset(table_dir)
    if pair_study.table_record(frame) != expected["table"]:
        raise ValueError(f"Parsed {table} pairs or table metadata differ from the recorded input identity.")
    splits = {name: pair_tasks.disjoint_split(frame, held_out=name, seed=reference["split_seed"])
              for name in SPLITS}
    split_records = {name: pair_study.split_record(split) for name, split in splits.items()}
    if split_records != expected["recorded_splits"]:
        raise ValueError(f"Staged {table} groups or splits differ from the recorded ones.")

    encoders = {}
    for side in pair_tasks.SIDES:
        planned = expected["entities"][side]
        encoder = entity_embeddings.encoder_for(frame.modality(side), planned["encoder"])
        if encoder.checkpoint != planned["checkpoint"]:
            raise ValueError(f"The {planned['encoder']} checkpoint differs from the recorded one.")
        names, texts = entity_embeddings.inputs_for(encoder, frame.sequences(side))
        if entity_embeddings.identity_fingerprint(names, texts) != planned["input_sha256"]:
            raise ValueError(f"Staged {table} {side} sequences differ from the recorded ones.")
        encoders[side] = encoder
    rows = {name: record["rows"] for name, record in split_records.items()}
    print(f"Verified {table}: {len(frame.pairs)} pairs ({frame.kind}), "
          f"{ {side: encoder.key for side, encoder in encoders.items()} }, split rows {rows}.")
    return frame, splits, split_records, encoders


def cache_dirs(root, frame, encoders):
    from shared_code.fusion import entity_embeddings

    return {side: entity_embeddings.cache_dir_for(workspace_path(root, CACHES), frame, side, encoder.key)
            for side, encoder in encoders.items()}


def pinned_models(expected):
    """The checkpoint and exact revision each side is embedded from on Newton."""
    return {side: {"checkpoint": planned["checkpoint"], "revision": planned["revision"]}
            for side, planned in expected["entities"].items()}


def read_caches(root, frame, encoders, expected, config, stack):
    """Open both entity caches and bind them to this table's names, strings and encoders."""
    from shared_code.fusion import entity_embeddings

    embeddings, summaries, files = {}, {}, []
    for side, directory in cache_dirs(root, frame, encoders).items():
        cache = entity_embeddings.load(directory)
        stack.callback(cache.close)
        names, texts = entity_embeddings.inputs_for(encoders[side], frame.sequences(side))
        fingerprint = entity_embeddings.identity_fingerprint(names, texts)
        limit = entity_embeddings.token_limit(encoders[side], config.max_tokens)
        if (cache.names != names or cache.meta["input_sha256"] != fingerprint
                or cache.meta["encoder"] != encoders[side].key
                or cache.meta["revision"] != expected["entities"][side]["revision"]
                or int(cache.meta["max_tokens"]) != limit):
            raise ValueError(f"{frame.name} {side} cache does not match the staged entities, "
                             "pinned encoder or token cap.")
        embeddings[side] = cache
        summaries[side] = entity_embeddings.summarize(directory)
        files.append(directory / "entities.json")
        files.extend(directory / f"shard-{index:05d}.npz"
                     for index in range(int(cache.shard_of[-1]) + 1))
    # Preserve the extraction record's logical keys when its files move.
    cache_root = workspace_path(root, CACHES)
    hashes = {f"{CACHES}/{path.relative_to(cache_root).as_posix()}": sha256(path)
              for path in files}
    return embeddings, summaries, hashes


def open_caches(root, frame, encoders, expected, config, stack):
    """Open the caches of a completed Newton extraction, unchanged since it finished."""
    from shared_code.fusion import pair_study

    record_path = workspace_path(root, f"{CACHES}/{frame.name}/extraction.json")
    record = json.loads(record_path.read_bytes()) if record_path.is_file() else {}
    if record.get("state") != "complete":
        raise ValueError(f"No complete {frame.name} extraction yet; run --extract for this table.")
    if (record.get("schema") != EXTRACTION_SCHEMA or record["models"] != pinned_models(expected)
            or record["table"] != pair_study.table_record(frame)
            or record["max_tokens"] != config.max_tokens):
        raise ValueError(f"The {frame.name} extraction does not match the declared inputs.")
    embeddings, summaries, hashes = read_caches(root, frame, encoders, expected, config, stack)
    if record["cache_sha256"] != hashes:
        raise ValueError(f"The {frame.name} cache files changed after extraction completed.")
    hashes[f"{CACHES}/{frame.name}/extraction.json"] = sha256(record_path)
    return embeddings, summaries, hashes


def write_json_atomically(path, record):
    pending = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                 suffix=".partial", delete=False)
    try:
        with pending:
            json.dump(record, pending, indent=2)
            pending.write("\n")
        os.replace(pending.name, path)
    finally:
        Path(pending.name).unlink(missing_ok=True)


def pin_run(output, evidence):
    """Bind one table's nine jobs to one set of sources, inputs and runtime versions."""
    record = output / "run-inputs.json"
    with output_lock(output / ".run-inputs.lock", wait=True):
        if record.exists():
            if json.loads(record.read_bytes()) != evidence:
                raise ValueError("Existing Newton run uses a different snapshot, input or runtime.")
            return
        if any(output.glob("held_out_*/*.json")):
            raise ValueError("The output folder already contains fits without a Newton run record.")
        write_json_atomically(record, evidence)


def extract_job(root, snapshot_sha256, gpu, torch, table, expected, config):
    """Embed each entity of both sides once, from pinned weights already staged on Newton.

    The record written before the first shard names the sources, table, checkpoints and
    runtime. Only an extraction that matches it may resume, and only a completed one, with
    its cache hashes, is accepted by the training jobs.
    """
    from shared_code.fusion import entity_embeddings, pair_study, run_identity

    frame, _, _, encoders = table
    directories = cache_dirs(root, frame, encoders)
    record_path = workspace_path(root, f"{CACHES}/{frame.name}/extraction.json")
    record_path.parent.mkdir(parents=True, exist_ok=True)
    with output_lock(record_path.with_name(".extraction.lock")), ExitStack() as stack:
        stored = json.loads(record_path.read_bytes()) if record_path.exists() else None
        if stored is not None and stored.get("state") == "complete":
            open_caches(root, frame, encoders, expected, config, stack)
            print(f"Both {frame.name} entity caches are already complete.")
            return
        if any(workspace_path(root, f"{dest}/{frame.name}/run-inputs.json").exists()
               for dest in (OUTPUTS, FAST_OUTPUTS)):
            raise ValueError("Cache extraction cannot replace the inputs of an existing Newton run.")

        models = pinned_models(expected)
        producer = run_identity.producer_record(
            device=DEVICE, repository=root,
            packages=("numpy", "torch", "transformers", "multimolecule", "huggingface_hub"))
        plan = {"schema": EXTRACTION_SCHEMA, "table": pair_study.table_record(frame),
                "source_snapshot_sha256": snapshot_sha256, "models": models,
                "max_tokens": config.max_tokens, "gpu": gpu, "cuda": torch.version.cuda,
                "python": producer["python"], "packages": producer["packages"]}
        if stored is None:
            if any(directory.is_dir() and any(directory.iterdir())
                   for directory in directories.values()):
                raise ValueError(f"inputs/pair_entities/{frame.name}/ holds caches without an "
                                 "extraction record; move them aside and extract again.")
            stored = {**plan, "state": "building", "initial_job": os.environ["SLURM_JOB_ID"]}
            write_json_atomically(record_path, stored)
        elif stored.get("state") != "building" or any(
                stored.get(key) != value for key, value in plan.items()):
            raise ValueError("Existing extraction used different sources, inputs, models or runtime.")

        for side, encoder in encoders.items():
            entity_embeddings.extract(
                frame.sequences(side), directories[side], DEVICE, modality=frame.modality(side),
                encoder=encoder.key, max_tokens=config.max_tokens,
                revision=models[side]["revision"])
        _, summaries, hashes = read_caches(root, frame, encoders, expected, config, stack)
        write_json_atomically(record_path, {
            **stored, "state": "complete", "completion_job": os.environ["SLURM_JOB_ID"],
            "cache_sha256": hashes})
    for side, summary in summaries.items():
        print(f"{frame.name} {side}: {summary['entities']} entities through "
              f"{summary['encoder']}, width {summary['width']}, "
              f"{summary['at_token_limit']} at the {summary['token_limit']}-token limit.")
    print(pair_study.token_limit_note(summaries))
    print("Extraction complete. No fits started.")


def train_job(root, args, snapshot_sha256, gpu, torch, table, expected, config, stack):
    from shared_code.fusion import pair_study, run_identity

    frame, splits, split_records, encoders = table
    embeddings, summaries, hashes = open_caches(root, frame, encoders, expected, config, stack)
    split = splits[args.split]
    if args.benchmark_kiba:
        from benchmark_kiba import compare
        compare(frame, split, embeddings, config, DEVICE)
        return
    keys = pair_study.panel_keys()
    if len(keys) != 6:
        raise ValueError("The partner-table recipe requires the six core arms.")

    # Historical fits remain bound to their original run record. Keep the
    # optimized continuation separate and reject even partially overlapping rows.
    dest = OUTPUTS
    if args.fast_kiba and os.environ.get("ARCC_LAYOUT_ROOT"):
        dest = FAST_OUTPUTS
        original = workspace_path(root, OUTPUTS)
        for key in keys:
            path = pair_study.result_path(original, frame, key, config, held_out=args.split)
            if path.exists():
                raise ValueError(f"Already fitted in the historical panel: {path}")
    results = workspace_path(root, dest)
    output = workspace_path(root, f"{dest}/{frame.name}")
    output.mkdir(parents=True, exist_ok=True)
    producer = run_identity.producer_record(
        device="cuda", repository=root, packages=("numpy", "pandas", "scipy", "scikit-learn", "torch")
    )
    evidence = {"schema": "pair-tables-newton.run.v1", "table": pair_study.table_record(frame),
                "source_snapshot_sha256": snapshot_sha256,
                "cache_sha256": hashes, "caches": pair_study.cache_record(summaries),
                "splits": split_records,
                "config": {key: value for key, value in config.as_record().items() if key != "seed"},
                "gpu": gpu, "cuda": torch.version.cuda, "python": producer["python"],
                "packages": producer["packages"]}
    if args.fast_kiba:
        evidence["interleaved_mamba_execution"] = "unbind_no_recompute_v1"
    pin_run(output, evidence)
    evidence_sha256 = sha256(output / "run-inputs.json")
    producer["partner_execution"] = {"run_inputs_sha256": evidence_sha256,
                                      "slurm_job_id": os.environ["SLURM_JOB_ID"], "gpu": gpu}

    with output_lock(output / f".{args.split}-seed{args.seed}.lock"):
        for key in keys:
            path = pair_study.result_path(results, frame, key, config, held_out=args.split)
            if path.exists():
                identity = pair_study.study_identity(frame, split, key, config, summaries)
                payload, issue = pair_study.read_result(path, identity)
                provenance = (payload or {}).get("producer", {}).get("partner_execution", {})
                if issue is not None or provenance.get("run_inputs_sha256") != evidence_sha256:
                    raise ValueError(f"Existing output is outside this Newton run: {path}")

        print(f"{frame.name} / {args.split} held out / training seed {args.seed} / {gpu}")
        panel = pair_study.run_panel(frame, split, embeddings, config, summaries, results,
                                     device=DEVICE, keys=keys, producer=producer,
                                     fast_mamba=args.fast_kiba)
        if set(panel["results"]) != set(keys):
            raise RuntimeError("The job ended without all six declared fit records.")
        print(f"6/6 fit records complete ({len(panel['reused'])} reused from this Newton run).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="verify package sources")
    mode.add_argument("--verify-table", action="store_true",
                      help="verify parsed pair tables, splits and ordered encoder inputs")
    mode.add_argument("--verify-inputs", action="store_true",
                      help="verify staged tables and their completed entity caches")
    mode.add_argument("--extract", action="store_true", help="embed one table's entities")
    mode.add_argument("--batch", type=int, help="train the indexed row of batches.tsv, from 0")
    parser.add_argument("--table", choices=TABLES)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--expected-gpu", default=EXPECTED_GPU)
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--benchmark-kiba", action="store_true",
                           help="Compare execution on training batches without saving fits")
    execution.add_argument("--fast-kiba", action="store_true",
                           help="Use the optimized pair scan with epoch recovery")
    args = parser.parse_args(argv)
    verify = args.verify_only or args.verify_table or args.verify_inputs
    training = not (verify or args.extract)
    if (not training or args.batch is not None) and (args.split is not None or args.seed is not None):
        parser.error("Only training without --batch takes a split and a training seed.")
    if (args.verify_only or args.batch is not None) and args.table is not None:
        parser.error("Source verification and --batch take no table.")
    if args.extract and args.table is None:
        parser.error("Extraction requires --table.")
    if training and args.batch is None and None in (args.table, args.split, args.seed):
        parser.error("Training requires --batch, or --table, --split and --seed.")

    root = WORKSPACE.resolve()
    snapshot = verify_package(root)
    if args.verify_only:
        return
    if not verify and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Extraction and training require an allocated Slurm job.")
    if args.batch is not None:
        args.table, args.split, args.seed = batch_row(root, args.batch)
    if (args.fast_kiba or args.benchmark_kiba) and (not training or args.table != "kiba"):
        parser.error("KIBA execution options require a KIBA training row.")
    if args.extract:
        # Extraction reads staged pinned weights; a compute node must not fetch others.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    sys.path.insert(0, str(root / "Code"))
    import torch
    from shared_code.fusion import pair_training

    gpu = check_gpu(torch, args.expected_gpu) if not verify else None
    reference = json.loads((root / "input-identity.json").read_bytes())
    for name in ((args.table,) if args.table else TABLES):
        config = pair_training.PairConfig(**{**reference["config"], "seed": args.seed or 0})
        table = read_table(root, name, reference)   # reports a missing table before its record
        expected = reference["tables"][name]
        frame, _, _, encoders = table
        with ExitStack() as stack:
            if args.extract:
                extract_job(root, snapshot, gpu, torch, table, expected, config)
            elif training:
                train_job(root, args, snapshot, gpu, torch, table, expected, config, stack)
            elif args.verify_inputs:
                open_caches(root, frame, encoders, expected, config, stack)
                print(f"  {name} entity caches: extracted and matching.")
    if args.verify_table:
        print("Table verification complete. No caches opened.")
    if args.verify_inputs:
        print("Input verification complete. No extraction or fits started.")


if __name__ == "__main__":
    if (WORKSPACE / "newton_layout.py").is_file():
        from newton_layout import activate
        activate(WORKSPACE)
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(f"Partner tables stopped: {error}") from error
