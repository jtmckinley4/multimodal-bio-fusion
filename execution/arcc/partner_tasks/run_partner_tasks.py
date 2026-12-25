"""
Verify a prepared RPI2241 workspace, build entity caches, or train on Newton.
Each training job runs the six declared arms through the shared pair-study code.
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
SPLITS = ("left", "right", "both")
SEEDS = (0, 1, 2)
EXPECTED_GPU = "NVIDIA H100 PCIe"
OUTPUTS = "outputs/rpi2241-newton"
CACHES = "inputs/pair_entities/rpi2241"
EXTRACTION_RECORD = f"{CACHES}/extraction.json"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_package(root):
    """Check the prepared sources before importing any experiment code."""
    contents = workspace_path(root, "source-snapshot.json").read_bytes()
    snapshot = json.loads(contents)
    if snapshot.get("schema") != "partner-tasks.package.v1":
        raise ValueError("Prepare the partner_tasks recipe before running this launcher.")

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
        "run_partner_tasks.py", "input-identity.json", "batches.tsv",
        "code/shared_code/fusion/pair_study.py",
    }
    if not required <= names:
        raise ValueError(f"Missing package entries: {sorted(required - names)}")
    print(f"Verified {len(names)} files against the prepared source snapshot.")
    return hashlib.sha256(contents).hexdigest()


def check_gpu(torch, expected_gpu):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Extraction and training require an allocated Slurm job.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one allocated CUDA GPU to the RPI2241 job.")
    name = torch.cuda.get_device_name(0)
    if not expected_gpu.strip() or expected_gpu.casefold() not in name.casefold():
        raise RuntimeError(f"Unexpected GPU: {name} (expected {expected_gpu}).")
    return name


def read_table(root, reference):
    """Verify the staged table and the expected split and encoder input identities."""
    from shared_code.fusion import entity_embeddings, pair_sources, pair_study, pair_tasks

    table_dir = workspace_path(root, "inputs/rpi2241")
    dataset_metadata = json.loads(workspace_path(root, "inputs/rpi2241/dataset.json").read_bytes())
    if dataset_metadata["schema"] == "pair-dataset.v2" and {
        side: (item["modality"], item["file"]) for side, item in dataset_metadata["sides"].items()
    } != {"left": ("rna", "rna.fasta"), "right": ("protein", "protein.fasta")}:
        raise ValueError("The staged table must use the declared RNA and protein FASTA files.")
    names = ["dataset.json", "pairs.csv", "rna.fasta", "protein.fasta"]
    if dataset_metadata["schema"] == "pair-dataset.v2" or (table_dir / "groups.json").exists():
        names.append("groups.json")
    input_files = [workspace_path(root, f"inputs/rpi2241/{name}") for name in names]
    frame = pair_sources.read_pair_dataset(table_dir)
    if pair_study.table_record(frame) != reference["table"]:
        raise ValueError("Parsed RPI2241 pairs or table metadata differ from the recorded input identity.")
    splits = {name: pair_tasks.disjoint_split(frame, held_out=name, seed=reference["split_seed"])
              for name in SPLITS}
    split_records = {name: pair_study.split_record(split) for name, split in splits.items()}
    for name, expected in reference["recorded_splits"].items():
        if split_records[name] != expected:
            raise ValueError(f"Staged groups or split differ for {name} held out.")

    for side, expected in reference["caches"].items():
        encoder = entity_embeddings.encoder_for(frame.modality(side), expected["encoder"])
        names, texts = entity_embeddings.inputs_for(encoder, frame.sequences(side))
        if entity_embeddings.identity_fingerprint(names, texts) != expected["input_sha256"]:
            raise ValueError(f"The staged {side} entities differ from the declared ordered inputs.")
    return frame, splits, split_records, file_hashes(root, input_files)


def file_hashes(root, paths):
    # Keep historical manifest keys independent of the physical staging location.
    hashes = {}
    for path in paths:
        for prefix in (CACHES, "inputs/rpi2241"):
            directory = workspace_path(root, prefix)
            if path.is_relative_to(directory):
                hashes[f"{prefix}/{path.relative_to(directory).as_posix()}"] = sha256(path)
                break
        else:
            raise ValueError(f"Unexpected partner input: {path}")
    return hashes


def cache_directory(root, frame, side, encoder):
    from shared_code.fusion import entity_embeddings

    base = workspace_path(root, "inputs/pair_entities")
    directory = entity_embeddings.cache_dir_for(base, frame, side, encoder)
    relative = "inputs/pair_entities/" + directory.relative_to(base).as_posix()
    workspace_path(root, relative)
    if directory.exists():
        for entry in directory.iterdir():
            workspace_path(root, f"{relative}/{entry.name}")
    return directory


def read_caches(root, frame, expected_caches, stack):
    """Open both complete caches and hash the payload used by every Newton fit."""
    from shared_code.fusion import entity_embeddings, pair_study

    input_files = []
    embeddings, summaries = {}, {}
    for side, expected in expected_caches.items():
        directory = cache_directory(root, frame, side, expected["encoder"])
        cache = entity_embeddings.load(directory)
        stack.callback(cache.close)
        if cache.names != sorted(frame.sequences(side)):
            raise ValueError(f"{side} cache is not ordered by the staged entity IDs.")
        embeddings[side] = cache
        summaries[side] = entity_embeddings.summarize(directory)
        input_files.append(directory / "entities.json")
        input_files.extend(directory / f"shard-{index:05d}.npz"
                           for index in range(int(cache.shard_of[-1]) + 1))
    if pair_study.cache_record(summaries) != expected_caches:
        raise ValueError("Encoder caches differ from the declared input metadata.")
    return embeddings, summaries, file_hashes(root, input_files)


def extraction_models(reference):
    from shared_code.encoders import ENCODERS

    return {
        side: {"checkpoint": ENCODERS[expected["encoder"]].checkpoint,
               "revision": reference["extraction_revisions"][side]}
        for side, expected in reference["caches"].items()
    }


def generated_cache_identity(reference, models):
    return {side: {**expected, "revision": models[side]["revision"]}
            for side, expected in reference["caches"].items()}


def read_inputs(root, reference, stack):
    frame, splits, split_records, hashes = read_table(root, reference)
    record_path = workspace_path(root, EXTRACTION_RECORD)
    record = None
    expected = reference["caches"]
    if record_path.exists():
        record = json.loads(record_path.read_bytes())
        models = extraction_models(reference)
        if (record["schema"] != "rpi2241-newton.extraction.v1" or record["state"] != "complete"
                or record["models"] != models or record["table_sha256"] != hashes):
            raise ValueError("Newton extraction is incomplete or does not match the declared inputs.")
        expected = generated_cache_identity(reference, models)
    embeddings, summaries, cache_hashes = read_caches(root, frame, expected, stack)
    if record is not None:
        if record["cache_sha256"] != cache_hashes:
            raise ValueError("Extracted cache files changed after completion.")
        hashes.update(file_hashes(root, [record_path]))
    hashes.update(cache_hashes)
    print(f"Verified RPI2241 table, three splits and both frozen entity caches ({len(hashes)} files).")
    return frame, splits, split_records, embeddings, summaries, hashes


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


def extract_job(root, reference, snapshot, gpu, torch):
    """Resume only a matching Newton extraction and publish its verified cache hashes."""
    from shared_code.fusion import entity_embeddings, run_identity

    frame, _, _, table_hashes = read_table(root, reference)
    record_path = workspace_path(root, EXTRACTION_RECORD)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    lock = workspace_path(root, f"{CACHES}/.extraction.lock")
    with output_lock(lock), ExitStack() as stack:
        stored = json.loads(record_path.read_bytes()) if record_path.exists() else None
        if stored is not None and stored["state"] == "complete":
            read_inputs(root, reference, stack)
            print("Both Newton entity caches are already complete.")
            return
        directories = {side: cache_directory(root, frame, side, expected["encoder"])
                       for side, expected in reference["caches"].items()}
        if stored is None and any(d.is_dir() and any(d.iterdir()) for d in directories.values()):
            read_inputs(root, reference, stack)
            print("Both prebuilt entity caches are already complete.")
            return
        if workspace_path(root, f"{OUTPUTS}/run-inputs.json").exists():
            raise ValueError("Cache extraction cannot replace the inputs of an existing Newton run.")

        models = extraction_models(reference)
        producer = run_identity.producer_record(
            device="cuda:0", repository=root,
            packages=("numpy", "torch", "transformers", "multimolecule", "huggingface_hub"),
        )
        plan = {"schema": "rpi2241-newton.extraction.v1", "source_snapshot_sha256": snapshot,
                "models": models, "table_sha256": table_hashes, "gpu": gpu,
                "cuda": torch.version.cuda, "python": producer["python"], "packages": producer["packages"]}
        if stored is None:
            stored = {**plan, "state": "building", "initial_job": os.environ["SLURM_JOB_ID"]}
            write_json_atomically(record_path, stored)
        elif stored["state"] != "building" or any(stored[key] != value for key, value in plan.items()):
            raise ValueError("Existing extraction used different sources, inputs, models or runtime.")

        for side, expected in reference["caches"].items():
            entity_embeddings.extract(
                frame.sequences(side), directories[side], "cuda:0", modality=expected["modality"],
                encoder=expected["encoder"], max_tokens=reference["config"]["max_tokens"],
                revision=models[side]["revision"],
            )
        _, _, hashes = read_caches(root, frame, generated_cache_identity(reference, models), stack)
        write_json_atomically(record_path, {
            **stored, "state": "complete", "completion_job": os.environ["SLURM_JOB_ID"],
            "cache_sha256": hashes,
        })
    print("Extracted and verified both RPI2241 entity caches. No fits started.")


def pin_run(root, output, evidence):
    """Bind the nine jobs to one set of sources, inputs and runtime versions."""
    record = workspace_path(root, f"{OUTPUTS}/run-inputs.json")
    lock = workspace_path(root, f"{OUTPUTS}/.run-inputs.lock")
    with output_lock(lock, wait=True):
        if record.exists():
            if json.loads(record.read_bytes()) != evidence:
                raise ValueError("Existing Newton run uses a different snapshot, input or runtime.")
            return
        if any(output.glob("rpi2241/held_out_*/*.json")):
            raise ValueError("The output folder already contains fits without a Newton run record.")
        write_json_atomically(record, evidence)


def train_job(root, args, snapshot_sha256, gpu, torch, reference, inputs):
    from shared_code.fusion import pair_study, pair_training, run_identity

    frame, splits, split_records, embeddings, summaries, hashes = inputs
    split = splits[args.split]
    config = pair_training.PairConfig(**{**reference["config"], "seed": args.seed})
    keys = pair_study.panel_keys()
    if len(keys) != 6:
        raise ValueError("The RPI2241 recipe requires the six core arms.")

    output = workspace_path(root, OUTPUTS)
    output.mkdir(parents=True, exist_ok=True)
    producer = run_identity.producer_record(
        device="cuda", repository=root, packages=("numpy", "pandas", "scipy", "scikit-learn", "torch")
    )
    evidence = {"schema": "rpi2241-newton.run.v1", "source_snapshot_sha256": snapshot_sha256,
                "input_sha256": hashes, "splits": split_records,
                "gpu": gpu, "cuda": torch.version.cuda, "python": producer["python"],
                "packages": producer["packages"]}
    pin_run(root, output, evidence)
    evidence_sha256 = sha256(output / "run-inputs.json")
    producer["partner_execution"] = {"run_inputs_sha256": evidence_sha256,
                                      "slurm_job_id": os.environ["SLURM_JOB_ID"], "gpu": gpu}

    with output_lock(workspace_path(root, f"{OUTPUTS}/.{args.split}-seed{args.seed}.lock")):
        for key in keys:
            path = pair_study.result_path(output, frame, key, config, held_out=args.split)
            workspace_path(root, f"{OUTPUTS}/{path.relative_to(output).as_posix()}")
            if path.exists():
                identity = pair_study.study_identity(frame, split, key, config, summaries)
                payload, issue = pair_study.read_result(path, identity)
                provenance = (payload or {}).get("producer", {}).get("partner_execution", {})
                if issue is not None or provenance.get("run_inputs_sha256") != evidence_sha256:
                    raise ValueError(f"Existing output is outside this Newton run: {path}")

        print(f"RPI2241 / {args.split} held out / training seed {args.seed} / {gpu}")
        panel = pair_study.run_panel(frame, split, embeddings, config, summaries, output,
                                     device="cuda:0", keys=keys, producer=producer)
        if set(panel["results"]) != set(keys):
            raise RuntimeError("The job ended without all six declared fit records.")
        print(f"6/6 fit records complete ({len(panel['reused'])} reused from this Newton run).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="verify package sources")
    mode.add_argument("--verify-table", action="store_true", help="verify the staged pair table and splits")
    mode.add_argument("--verify-inputs", action="store_true", help="verify staged table and caches")
    mode.add_argument("--extract", action="store_true", help="build and verify entity caches once")
    mode.add_argument("--batch", type=int, choices=range(9), help="train the indexed row of batches.tsv")
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--expected-gpu", default=EXPECTED_GPU)
    args = parser.parse_args(argv)
    verify = args.verify_only or args.verify_table or args.verify_inputs
    whole_run = verify or args.extract or args.batch is not None
    if whole_run and (args.split is not None or args.seed is not None):
        parser.error("Verification, extraction and --batch take no separate split or training seed.")
    if not whole_run and (args.split is None or args.seed is None):
        parser.error("Training requires both --split and --seed.")

    root = WORKSPACE.resolve()
    snapshot = verify_package(root)
    if args.verify_only:
        return
    if not verify and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Extraction and training require an allocated Slurm job.")

    if args.batch is not None:
        with workspace_path(root, "batches.tsv").open(encoding="utf-8", newline="") as handle:
            row = list(csv.DictReader(handle, delimiter="\t"))[args.batch]
        args.split, args.seed = row["held_out"], int(row["seed"])
    if args.extract:
        os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(root / "Code"))
    import torch

    gpu = check_gpu(torch, args.expected_gpu) if not verify else None
    reference = json.loads((root / "input-identity.json").read_bytes())
    if args.verify_table:
        read_table(root, reference)
        print("Verified RPI2241 table, splits and entity identities. No caches opened.")
        return
    if args.extract:
        extract_job(root, reference, snapshot, gpu, torch)
        return
    with ExitStack() as stack:
        inputs = read_inputs(root, reference, stack)
        if verify:
            print("Input verification complete. No fits started.")
        else:
            train_job(root, args, snapshot, gpu, torch, reference, inputs)


if __name__ == "__main__":
    if (WORKSPACE / "newton_layout.py").is_file():
        from newton_layout import activate
        activate(WORKSPACE)
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(f"RPI2241 stopped: {error}") from error
