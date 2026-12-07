"""
Verify a prepared GTEx workspace, extract its frozen caches, or fit one variant and seed.
Each training job fits the interleaved Mamba aggregation on one selection of the pilot's
three streams, through the shared trainer and the pilot's own batch schedule.
"""

import argparse
from contextlib import closing, contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
from tempfile import NamedTemporaryFile


WORKSPACE = Path(__file__).resolve().parent
# The published pilot table, packaged with the sources: 2,000 transcripts, 30 tissues.
PILOT_CSV = "datasets/GTEx_pilot.csv"
# The stream selections to fit, all through the interleaved aggregation. All three first,
# because it is the row the pilot's own comparison turns on.
STREAM_SETS = ("dna+rna+prot", "dna+rna", "dna+prot", "rna+prot")
DESIGN = "interleaved_mamba"
# The pilot's six-row ablation fitted DNA, RNA, protein, DNA with protein, DNA with RNA and
# all three, so three of the four stream sets above already have a cross-attention row at
# these seeds. RNA with protein does not, and an aggregation comparison needs its matched
# reference, so this recipe fits that one row with the pilot's own aggregator.
MATCHED_REFERENCES = ("rna+prot",)
SEEDS = (0, 1, 2)
# The pilot's schedule, unchanged, so a score difference is the aggregation and not the
# batching. The recurrence needs no attention-cell budget, but changing the budget would
# change the optimizer updates and the evaluation order as well as the model.
SETTINGS = {"batch_size": 16, "max_epochs": 500}
N_HEADS = 8
CELL_BUDGET = 300_000_000
VAL_FRACTION = 0.05
CROP = {"dna": None, "rna": 12_000, "prot": 1_022}
EXPECTED_GPU = "NVIDIA H100 PCIe"
DEVICE = "cuda:0"
CACHES = "inputs/gtex_caches"
OUTPUTS = "outputs/gtex-mamba-newton"
EXTRACTION_SCHEMA = "gtex-mamba-newton.extraction.v1"


def variants():
    """Every variant this recipe fits, in the declared order.

    The interleaved variants first, then the matched cross-attention references, which carry
    no aggregation suffix and therefore build the pilot's aggregator.
    """
    return (*(f"{streams}@{DESIGN}" for streams in STREAM_SETS), *MATCHED_REFERENCES)


def reference_free():
    """The variants that carry this recipe's aggregation rather than the pilot's."""
    return tuple(f"{streams}@{DESIGN}" for streams in STREAM_SETS)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def workspace_path(root, name):
    parts = PurePosixPath(name)
    if parts.is_absolute() or not parts.parts or ".." in parts.parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid workspace path: {name}")
    path = root.joinpath(*parts.parts)
    if path.resolve() != path or path.is_symlink():
        raise ValueError(f"Linked workspace path: {name}")
    return path


def verify_package(root):
    """Check the prepared sources before importing any experiment code."""
    contents = workspace_path(root, "source-snapshot.json").read_bytes()
    snapshot = json.loads(contents)
    if snapshot.get("schema") != "gtex-mamba.package.v1":
        raise ValueError("Prepare the gtex_mamba recipe before running this launcher.")
    names = set()
    for entry in snapshot["files"]:
        name = entry["destination"]
        if name.casefold() in names:
            raise ValueError(f"Duplicate prepared source: {name}")
        names.add(name.casefold())
        path = workspace_path(root, name)
        if not path.is_file() or sha256(path) != entry["initial_copy_sha256"]:
            raise ValueError(f"Missing or changed prepared source: {name}")
    required = {"run_gtex_mamba.py", "batches.tsv", PILOT_CSV.casefold(),
                "code/shared_code/fusion/isoformer_mamba.py",
                "code/shared_code/fusion/isoformer_cache.py"}
    if not required <= names:
        raise ValueError(f"Missing package entries: {sorted(required - names)}")
    print(f"Verified {len(names)} files against the prepared source snapshot.")
    return hashlib.sha256(contents).hexdigest()


def batch_row(root, index):
    """The variant and seed on one row of the packaged schedule, counted from zero."""
    with workspace_path(root, "batches.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not 0 <= index < len(rows):
        raise ValueError(f"batches.tsv has rows 0 to {len(rows) - 1}; got {index}.")
    variant, seed = rows[index]["variant"], int(rows[index]["seed"])
    if variant not in variants() or seed not in SEEDS:
        raise ValueError(f"batches.tsv row {index} is outside the declared panel.")
    return variant, seed


def check_gpu(torch, expected_gpu):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Extraction and training require an allocated Slurm job.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one allocated CUDA GPU to the GTEx job.")
    name = torch.cuda.get_device_name(0)
    if not expected_gpu.strip() or expected_gpu.casefold() not in name.casefold():
        raise RuntimeError(f"Unexpected GPU: {name} (expected {expected_gpu}).")
    return name


@contextmanager
def output_lock(path):
    """Coordinate cluster jobs that could write the same output."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another job is writing {path.name}; retry after it "
                               "finishes.") from error
        yield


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


def pilot_rows(root):
    """The packaged pilot table, read the way the streams expect it."""
    import pandas as pd

    return pd.read_csv(workspace_path(root, PILOT_CSV))


def extract_job(root, snapshot_sha256, gpu, torch):
    """Embed the pilot's three streams once, from the packaged table.

    The record written before the first shard names the sources, the crops and the runtime.
    Only an extraction that matches it may resume, and the training jobs accept only a
    completed one. The pilot's caches are not in the repository, so this is where a GTEx fit
    away from the machine that ran the pilot begins.
    """
    from shared_code.fusion import isoformer_cache, run_identity, token_embeddings

    cache_root = workspace_path(root, CACHES)
    record_path = cache_root / "extraction.json"
    cache_root.mkdir(parents=True, exist_ok=True)
    with output_lock(cache_root / ".extraction.lock"):
        stored = json.loads(record_path.read_bytes()) if record_path.exists() else None
        producer = run_identity.producer_record(
            device=DEVICE, repository=root,
            packages=("numpy", "pandas", "torch", "transformers"))
        plan = {"schema": EXTRACTION_SCHEMA, "pilot_sha256": sha256(workspace_path(root, PILOT_CSV)),
                "source_snapshot_sha256": snapshot_sha256, "crop": CROP,
                "gpu": gpu, "cuda": torch.version.cuda,
                "python": producer["python"], "packages": producer["packages"]}
        if stored is not None and stored.get("state") == "complete":
            if any(stored.get(key) != value for key, value in plan.items()):
                raise ValueError("The existing extraction used different sources or runtime.")
            print("The three pilot caches are already complete.")
            return
        if workspace_path(root, f"{OUTPUTS}/run-inputs.json").exists():
            raise ValueError("Extraction cannot replace the inputs of an existing Newton run.")
        if stored is None:
            stored = {**plan, "state": "building", "initial_job": os.environ["SLURM_JOB_ID"]}
            write_json_atomically(record_path, stored)
        elif stored.get("state") != "building" or any(
                stored.get(key) != value for key, value in plan.items()):
            raise ValueError("The existing extraction used different sources or runtime.")

        verification = token_embeddings.CacheVerification()
        streams, summaries = isoformer_cache.prepare_caches(
            pilot_rows(root), cache_root, crop=CROP, device=DEVICE,
            verification=verification)
        with closing(streams):
            write_json_atomically(record_path, {
                **stored, "state": "complete",
                "completion_job": os.environ["SLURM_JOB_ID"], "streams": summaries})
    print("Extraction complete. No fits started.")


def open_streams(root, verification):
    """Open the caches of a completed extraction, unchanged since it finished."""
    from shared_code.fusion import isoformer_cache

    record_path = workspace_path(root, f"{CACHES}/extraction.json")
    record = json.loads(record_path.read_bytes()) if record_path.is_file() else {}
    if record.get("state") != "complete":
        raise ValueError("No complete extraction yet; run --extract first.")
    if record.get("schema") != EXTRACTION_SCHEMA or record.get("crop") != CROP:
        raise ValueError("The extraction does not match this recipe's declared inputs.")
    if record.get("pilot_sha256") != sha256(workspace_path(root, PILOT_CSV)):
        raise ValueError("The packaged pilot table changed after extraction.")
    streams, summaries = isoformer_cache.prepare_caches(
        pilot_rows(root), workspace_path(root, CACHES), crop=CROP, device="cpu",
        verification=verification, log=None)
    for modality, summary in summaries.items():
        if summary["extracted"]:
            streams.close()
            raise ValueError(f"The {modality} cache was incomplete; run --extract again.")
    print(f"Verified the pilot caches: {len(streams.rows)} rows, "
          f"widths {streams.widths}, {len(streams.tissues)} tissues.")
    return streams, record


def pin_run(output, evidence):
    """Bind every GTEx job to one set of sources, inputs and runtime versions."""
    import fcntl

    record = output / "run-inputs.json"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run-inputs.lock").open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if record.exists():
            if json.loads(record.read_bytes()) != evidence:
                raise ValueError("An existing Newton run used a different snapshot or input.")
            return
        if any(output.glob("gtex_pilot__*.json")):
            raise ValueError("The output folder holds fits without a Newton run record.")
        write_json_atomically(record, evidence)


def fit_tag(variant, seed):
    """One filename per variant and seed, used for both fitting and reading."""
    return (f"gtex_pilot__{variant.replace('@', '--')}"
            f"__budget{CELL_BUDGET // 1_000_000}M__seed{seed}")


def train_job(root, args, snapshot_sha256, gpu, torch, streams, extraction, verification):
    from shared_code.fusion import isoformer, isoformer_mamba, run_identity, train

    config = train.TrainConfig(**SETTINGS, seed=args.seed)
    output = workspace_path(root, OUTPUTS)
    runtime = run_identity.producer_record(packages=("numpy", "pandas", "scipy", "torch"))
    evidence = {"schema": "gtex-mamba-newton.run.v1", "design": DESIGN,
                "source_snapshot_sha256": snapshot_sha256,
                "pilot_sha256": extraction["pilot_sha256"],
                "extraction": {key: extraction[key] for key in ("schema", "crop", "streams")},
                "settings": {key: value for key, value in config.__dict__.items()
                             if key != "seed"},
                "schedule": {"n_heads": N_HEADS, "budget": CELL_BUDGET,
                             "val_fraction": VAL_FRACTION},
                "variants": list(variants()), "gpu": gpu, "cuda": torch.version.cuda,
                "python": runtime["python"], "packages": runtime["packages"]}
    pin_run(output, evidence)
    evidence_sha256 = sha256(output / "run-inputs.json")
    execution = {"run_inputs_sha256": evidence_sha256,
                 "slurm_job_id": os.environ["SLURM_JOB_ID"], "gpu": gpu}

    with output_lock(output / f".{args.variant.replace('@', '--')}-seed{args.seed}.lock"):
        print(f"{args.variant} / training seed {args.seed} / {gpu}")
        loaders = isoformer.loaders_for(
            streams, batch_size=config.batch_size, val_fraction=VAL_FRACTION,
            seed=args.seed, budget=CELL_BUDGET, n_heads=N_HEADS,
            # The variant carries its aggregation; only materialization changes here.
            modalities=args.variant)
        tag = fit_tag(args.variant, args.seed)
        records = run_identity.execution_records(
            streams, args.variant, config, output, tag=tag, loaders=loaders,
            crop=CROP, verification=verification, repository=root, device=DEVICE)
        path = output / f"{tag}.json"
        if path.exists():
            saved = json.loads(path.read_bytes()).get("producer") or {}
            if (records["run_identity"] is None
                    or saved.get("gtex_execution", {}).get("run_inputs_sha256")
                    != evidence_sha256):
                raise ValueError(f"Existing output is outside this Newton run: {path}")
        records["producer"]["gtex_execution"] = execution
        builder = (isoformer_mamba.builder if args.variant in reference_free()
                   else isoformer.builder)
        result = train.run(streams, args.variant, config, DEVICE, output,
                           builder=builder, loaders=loaders, tag=tag, **records)
        print(f"1/1 fit record complete: {args.variant} {result.test_score:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="verify package sources")
    mode.add_argument("--verify-inputs", action="store_true",
                      help="verify the pilot table and its completed caches")
    mode.add_argument("--extract", action="store_true",
                      help="embed the pilot's three streams once")
    mode.add_argument("--batch", type=int, help="train the indexed row of batches.tsv, from 0")
    parser.add_argument("--variant", choices=variants())
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--expected-gpu", default=EXPECTED_GPU)
    args = parser.parse_args(argv)
    verify = args.verify_only or args.verify_inputs
    training = not (verify or args.extract)
    if (verify or args.extract or args.batch is not None) and (
            args.variant is not None or args.seed is not None):
        parser.error("Only training without --batch takes a variant and a seed.")
    if training and args.batch is None and (args.variant is None or args.seed is None):
        parser.error("Training requires --batch, or both --variant and --seed.")

    root = WORKSPACE.resolve()
    snapshot = verify_package(root)
    if args.verify_only:
        return
    if not verify and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Extraction and training require an allocated Slurm job.")
    if args.batch is not None:
        args.variant, args.seed = batch_row(root, args.batch)

    sys.path.insert(0, str(root / "Code"))
    import torch
    from shared_code.fusion import token_embeddings

    gpu = check_gpu(torch, args.expected_gpu) if not verify else None
    if args.extract:
        extract_job(root, snapshot, gpu, torch)
        return
    verification = token_embeddings.CacheVerification()
    streams, extraction = open_streams(root, verification)
    with closing(streams):
        if training:
            train_job(root, args, snapshot, gpu, torch, streams, extraction, verification)
    if args.verify_inputs:
        print("Input verification complete. No extraction or fits started.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(f"GTEx Mamba stopped: {error}") from error
