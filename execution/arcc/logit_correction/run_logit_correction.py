"""
Verify a prepared logit-correction workspace or run one encoder set and seed on Newton.
Each training job fits the anchor, its five out-of-fold anchors and nine correctors on E. coli.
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
# The classification benchmark, and the packaged CSV that defines its rows, labels and split.
BENCHMARK = "ecoli_proteins"
BENCHMARKS = {BENCHMARK: "datasets/E.Coli_proteins.csv"}
# The two encoder sets of the gate and anchor studies: BioLangFusion's own, and mRNA-FM for RNA.
SETS = {"original": {}, "mrnafm": {"rna": "mrnafm"}}
# The validation-selected single of each set, as the anchor studies recorded it: ESM-2 8M with
# the original encoders and mRNA-FM once it is in the set. Declared, not reselected here.
ANCHORS = {"original": "prot", "mrnafm": "rna"}
# One final anchor, five out-of-fold anchors, and three auxiliary sets under three controls.
FITS = 15
SEEDS = (0, 1, 2)
# The reference fits' recipe: the trainer's defaults with 100 channels and Equation 1.
SETTINGS = {"channels": 100, "tconv": "equation"}
EXPECTED_GPU = "NVIDIA H100 PCIe"
DEVICE = "cuda:0"
OUTPUTS = "outputs/logit-correction-newton"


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
    if snapshot.get("schema") != "logit-correction.package.v1":
        raise ValueError("Prepare the logit_correction recipe before running this launcher.")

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
        "run_logit_correction.py", "batches.tsv",
        "code/shared_code/fusion/logit_correction.py", "code/shared_code/fusion/train.py",
        *(name.casefold() for name in BENCHMARKS.values()),
    }
    if not required <= names:
        raise ValueError(f"Missing package entries: {sorted(required - names)}")
    print(f"Verified {len(names)} files against the prepared source snapshot.")
    return hashlib.sha256(contents).hexdigest()


def batch_row(root, index):
    """The encoder set and seed on one row of the packaged schedule, counted from zero."""
    with workspace_path(root, "batches.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not 0 <= index < len(rows):
        raise ValueError(f"batches.tsv has rows 0 to {len(rows) - 1}; got {index}.")
    name, seed = rows[index]["set"], int(rows[index]["seed"])
    if name not in SETS or seed not in SEEDS:
        raise ValueError(f"batches.tsv row {index} is outside the declared panel.")
    return name, seed


def check_gpu(torch, expected_gpu):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Training requires an allocated Slurm job.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one allocated CUDA GPU to the logit-correction job.")
    name = torch.cuda.get_device_name(0)
    if not expected_gpu.strip() or expected_gpu.casefold() not in name.casefold():
        raise RuntimeError(f"Unexpected GPU: {name} (expected {expected_gpu}).")
    return name


def cache_root_for(root, value):
    """The token caches are read in place; fits must never be written among them."""
    cache_root = Path(value).expanduser().resolve()
    if not cache_root.is_dir():
        raise ValueError(f"Missing embedding cache root: {cache_root}")
    output = root / OUTPUTS
    if cache_root.is_relative_to(output) or output.is_relative_to(cache_root):
        raise ValueError("The embedding cache root overlaps the fit output folder.")
    return cache_root


def read_inputs(root, name, cache_root, verification):
    """Open one encoder set's rows and caches and bind them to their recorded extraction.

    The row frame comes from the packaged CSV under the project's length filter. Each cache
    must hold one row per sequence with the token count its encoder implies, carry the
    ordered-input fingerprint written at extraction, and match its shard checksums.
    """
    from shared_code.fusion import blf, run_identity, train

    streams = blf.BenchmarkStreams.open(BENCHMARK, cache_root, SETS[name])
    try:
        caches = {modality: run_identity.cache_record(cache.cache_dir, verification=verification)
                  for modality, cache in streams.caches.items()}
        # Building one fit identity checks the cache's input fingerprint against these rows.
        run_identity.identity_for_streams(
            streams, f"unimodal:{ANCHORS[name]}", train.TrainConfig(**SETTINGS, seed=SEEDS[0]),
            verification=verification)
    except BaseException:
        streams.close()
        raise
    counts = {split: len(streams.split_rows(split)) for split in ("train", "val", "test")}
    print(f"Verified {BENCHMARK} / {name}: {len(streams.rows)} rows {counts}, "
          f"caches {dict(streams.encoders)} at widths {streams.widths}.")
    return streams, caches


@contextmanager
def output_lock(path):
    """Coordinate cluster jobs that could write the same output."""
    import fcntl

    with path.open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another job is writing {path.name}; retry after it finishes.") from error
        yield


def pin_run(output, evidence):
    """Bind a benchmark's three seed jobs to one set of sources, inputs and runtime versions."""
    import fcntl

    record = output / "run-inputs.json"
    with (output / ".run-inputs.lock").open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if record.exists():
            if json.loads(record.read_bytes()) != evidence:
                raise ValueError("Existing Newton run uses a different snapshot, input or runtime.")
            return
        if any(path != record for path in output.glob("*.json")):
            raise ValueError("The output folder already contains fits without a Newton run record.")
        pending = NamedTemporaryFile("w", encoding="utf-8", dir=output, suffix=".partial", delete=False)
        try:
            with pending:
                json.dump(evidence, pending, indent=2)
                pending.write("\n")
            os.replace(pending.name, record)
        finally:
            Path(pending.name).unlink(missing_ok=True)


def train_job(root, args, snapshot_sha256, gpu, torch, streams, caches, verification):
    from dataclasses import asdict

    from shared_code.fusion import logit_correction, run_identity, train

    config = train.TrainConfig(**SETTINGS, seed=args.seed)
    output = workspace_path(root, f"{OUTPUTS}/{args.set}")
    output.mkdir(parents=True, exist_ok=True)
    runtime = run_identity.producer_record(packages=("numpy", "pandas", "scipy", "torch"))
    evidence = {"schema": "logit-correction-newton.run.v1", "benchmark": BENCHMARK,
                "set": args.set, "anchor": ANCHORS[args.set],
                "source_snapshot_sha256": snapshot_sha256,
                "dataset_sha256": sha256(root / BENCHMARKS[BENCHMARK]),
                "encoders": dict(streams.encoders), "caches": caches,
                "settings": {key: value for key, value in asdict(config).items() if key != "seed"},
                "folds": logit_correction.N_FOLDS, "controls": list(logit_correction.CONTROLS),
                "gpu": gpu, "cuda": torch.version.cuda,
                "python": runtime["python"], "packages": runtime["packages"]}
    pin_run(output, evidence)
    evidence_sha256 = sha256(output / "run-inputs.json")
    producer = {"run_inputs_sha256": evidence_sha256,
                "slurm_job_id": os.environ["SLURM_JOB_ID"], "gpu": gpu}

    with output_lock(output / f".seed{args.seed}.lock"):
        print(f"{BENCHMARK} / {args.set} / anchor {ANCHORS[args.set]} / training seed {args.seed} / {gpu}")
        summary = logit_correction.run_case(
            streams, ANCHORS[args.set], config, DEVICE, output,
            context={"run_inputs_sha256": evidence_sha256}, producer=producer)
        records = sorted(output.glob(f"*__seed{args.seed}.json"))
        if len(records) != FITS:
            raise RuntimeError(f"The job ended with {len(records)} of {FITS} fit records.")
        print(f"{len(records)}/{FITS} fit records complete: anchor "
              f"{summary['anchor_test_accuracy']:.4f}, out of fold "
              f"{summary['out_of_fold_accuracy']:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="verify package sources")
    mode.add_argument("--verify-inputs", action="store_true",
                      help="verify the benchmark rows and embedding caches")
    mode.add_argument("--batch", type=int, help="train the indexed row of batches.tsv, from 0")
    parser.add_argument("--set", choices=tuple(SETS), help="encoder set: original or mrnafm")
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--cache-root", help="directory holding <benchmark>/<encoder>/ caches")
    parser.add_argument("--expected-gpu", default=EXPECTED_GPU)
    args = parser.parse_args(argv)
    if args.verify_only and (args.set or args.seed is not None or args.cache_root):
        parser.error("Source verification takes no encoder set, seed or cache root.")
    if args.verify_inputs and args.seed is not None:
        parser.error("Input verification takes no training seed.")
    if args.batch is not None and (args.set or args.seed is not None):
        parser.error("--batch takes its encoder set and seed from batches.tsv.")
    if not args.verify_only and args.cache_root is None:
        parser.error("Supply --cache-root with the saved embeddings.")
    training = not (args.verify_only or args.verify_inputs)
    if training and args.batch is None and (args.set is None or args.seed is None):
        parser.error("Training requires --batch, or both --set and --seed.")

    root = WORKSPACE.resolve()
    snapshot = verify_package(root)
    if args.verify_only:
        return
    if training and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Training requires an allocated Slurm job.")
    if args.batch is not None:
        args.set, args.seed = batch_row(root, args.batch)
    cache_root = cache_root_for(root, args.cache_root)

    sys.path.insert(0, str(root / "Code"))
    import torch
    from shared_code.fusion import token_embeddings

    gpu = check_gpu(torch, args.expected_gpu) if training else None
    verification = token_embeddings.CacheVerification()
    for name in ((args.set,) if args.set else tuple(SETS)):
        streams, caches = read_inputs(root, name, cache_root, verification)
        with closing(streams):
            if training:
                train_job(root, args, snapshot, gpu, torch, streams, caches, verification)
    if not training:
        print("Input verification complete. No fits started.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(f"Logit correction stopped: {error}") from error
