"""
Verify a prepared RiNALMo-size workspace, embed the E. coli rows, or train one RiNALMo size
and seed on Newton. Each training job fits that size alone, MIL gated and concatenated with
BioLangFusion's DNA and protein encoders, through the shared three-stream trainer.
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
BENCHMARK = "ecoli_proteins"
DATASET = "datasets/E.Coli_proteins.csv"
# Mina's comment on the December 1 deck: fit RiNALMo Micro in fusion and RiNALMo Giga alone,
# beside the Mega checkpoint the encoder swaps already fitted. Both sizes run all three arms,
# so the table that holds Mega's three scores gains two complete columns.
SIZES = ("rinalmo_micro", "rinalmo_giga")
# The arms the encoder swaps fitted for RiNALMo Mega on E. coli: the RNA encoder alone on its
# own tokens, the MIL gated head and concatenation, the last two with DNA and protein.
ARMS = ("unimodal:rna", "mil", "concat")
SEEDS = (0, 1, 2)
# The Mega fits' recipe: the trainer's defaults with 100 channels and Equation 1, and the
# entropy weight the encoder swaps fixed for the MIL gated head on E. coli.
SETTINGS = {"channels": 100, "tconv": "equation"}
MIL_ENTROPY = 0.01
EXPECTED_GPU = "NVIDIA H100 PCIe"
DEVICE = "cuda:0"
OUTPUTS = "outputs/rinalmo-sizes-newton"


def config_for(arm, seed):
    """One arm's training configuration; only the MIL gated head carries an entropy weight."""
    from shared_code.fusion import train

    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, not {arm!r}")
    return train.TrainConfig(**SETTINGS, seed=seed,
                             entropy_lambda=MIL_ENTROPY if arm == "mil" else 0.0)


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
    if snapshot.get("schema") != "rinalmo-sizes.package.v1":
        raise ValueError("Prepare the rinalmo_sizes recipe before running this launcher.")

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
        "run_rinalmo_sizes.py", "batches.tsv", "code/shared_code/encoders.py",
        "code/shared_code/fusion/train.py", DATASET.casefold(),
    }
    if not required <= names:
        raise ValueError(f"Missing package entries: {sorted(required - names)}")
    print(f"Verified {len(names)} files against the prepared source snapshot.")
    return hashlib.sha256(contents).hexdigest()


def batch_row(root, index):
    """The RiNALMo size and seed on one row of the packaged schedule, counted from zero."""
    with workspace_path(root, "batches.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not 0 <= index < len(rows):
        raise ValueError(f"batches.tsv has rows 0 to {len(rows) - 1}; got {index}.")
    size, seed = rows[index]["size"], int(rows[index]["seed"])
    if size not in SIZES or seed not in SEEDS:
        raise ValueError(f"batches.tsv row {index} is outside the declared panel.")
    return size, seed


def check_gpu(torch, expected_gpu):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Training requires an allocated Slurm job.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one allocated CUDA GPU to the RiNALMo-size job.")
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


def cache_plan(sizes):
    """The E. coli caches the named sizes read, each once: DNA, each RiNALMo size, protein."""
    from shared_code.fusion import blf

    plan = [blf.ENCODER_OF_MODALITY["dna"], *sizes, blf.ENCODER_OF_MODALITY["prot"]]
    return [(BENCHMARK, encoder) for encoder in dict.fromkeys(plan)]


def extract_job(sizes, cache_root, verification):
    """Embed the packaged E. coli rows into the caches the fits read.

    Each cache is written by the shared extractor, which records the ordered-input
    fingerprint and a checksum per shard, the two records a fit requires. A complete cache
    is read back and not rebuilt, and an interrupted one resumes from its finished shards,
    so this job can be submitted again safely.
    """
    from shared_code import datasets
    from shared_code.encoders import ENCODERS
    from shared_code.fusion import token_embeddings

    plan = cache_plan(sizes)
    rows = datasets.blf_benchmark_rows(BENCHMARK)
    for done, (benchmark, key) in enumerate(plan, start=1):
        encoder = ENCODERS[key]
        texts = token_embeddings.inputs_for_rows(encoder, list(rows["sequence"]))
        print(f"{done}/{len(plan)} {benchmark}/{key}: {len(texts)} rows")
        cache, computed = token_embeddings.extract(
            encoder, texts, cache_root / benchmark / key, DEVICE, verification=verification)
        cache.close()
        print(f"    {'extracted' if computed else 'already complete'}")
    print(f"Extraction complete: {len(plan)} caches under {cache_root}. No fits started.")


def read_inputs(size, cache_root, verification):
    """Open one size's rows and caches and bind them to their recorded extraction.

    The row frame comes from the packaged CSV under the project's length filter. Each cache
    must hold one row per sequence with the token count its encoder implies, carry the
    ordered-input fingerprint written at extraction, and match its shard checksums.
    """
    from shared_code.fusion import blf, run_identity

    streams = blf.BenchmarkStreams.open(BENCHMARK, cache_root, {"rna": size})
    try:
        caches = {modality: run_identity.cache_record(cache.cache_dir, verification=verification)
                  for modality, cache in streams.caches.items()}
        # Building one fit identity checks the cache's input fingerprint against these rows.
        run_identity.identity_for_streams(
            streams, ARMS[-1], config_for(ARMS[-1], SEEDS[0]), verification=verification)
    except BaseException:
        streams.close()
        raise
    counts = {split: len(streams.split_rows(split)) for split in ("train", "val", "test")}
    print(f"Verified {size}: {len(streams.rows)} rows {counts}, "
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
    """Bind one size's three seed jobs to one set of sources, inputs and runtime versions."""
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


def fit_tag(arm, config):
    return (f"{BENCHMARK}__{arm.replace(':', '-')}__lambda{config.entropy_lambda}"
            f"__ch{config.channels}__{config.tconv}__seed{config.seed}")


def train_job(root, args, snapshot_sha256, gpu, torch, streams, caches, verification):
    from dataclasses import asdict

    from shared_code.fusion import run_identity, train

    output = workspace_path(root, f"{OUTPUTS}/{args.size}")
    output.mkdir(parents=True, exist_ok=True)
    runtime = run_identity.producer_record(packages=("numpy", "pandas", "scipy", "torch"))
    settings = {arm: {key: value for key, value in asdict(config_for(arm, SEEDS[0])).items()
                      if key != "seed"} for arm in ARMS}
    evidence = {"schema": "rinalmo-sizes-newton.run.v1", "size": args.size,
                "benchmark": BENCHMARK, "source_snapshot_sha256": snapshot_sha256,
                "dataset_sha256": sha256(root / DATASET),
                "encoders": dict(streams.encoders), "caches": caches,
                "settings": settings, "arms": list(ARMS),
                "gpu": gpu, "cuda": torch.version.cuda,
                "python": runtime["python"], "packages": runtime["packages"]}
    pin_run(output, evidence)
    evidence_sha256 = sha256(output / "run-inputs.json")
    execution = {"run_inputs_sha256": evidence_sha256,
                 "slurm_job_id": os.environ["SLURM_JOB_ID"], "gpu": gpu}

    with output_lock(output / f".seed{args.seed}.lock"):
        print(f"{args.size} / training seed {args.seed} / {gpu}")
        arms = (args.arm,) if args.arm is not None else ARMS
        scores = {}
        for arm in arms:
            config = config_for(arm, args.seed)
            tag = fit_tag(arm, config)
            records = run_identity.execution_records(
                streams, arm, config, output, tag=tag, verification=verification,
                repository=root, device=DEVICE)
            path = output / f"{tag}.json"
            if path.exists():
                saved = json.loads(path.read_bytes()).get("producer") or {}
                if (records["run_identity"] is None
                        or saved.get("size_execution", {}).get("run_inputs_sha256") != evidence_sha256):
                    raise ValueError(f"Existing output is outside this Newton run: {path}")
            records["producer"]["size_execution"] = execution
            result = train.run(streams, arm, config, DEVICE, output, tag=tag, **records)
            scores[arm] = result.test_score
        if len(scores) != len(arms):
            raise RuntimeError("The job ended without all requested fit records.")
        print(f"{len(scores)}/{len(arms)} fit records complete: "
              + ", ".join(f"{arm} {score:.4f}" for arm, score in scores.items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="verify package sources")
    mode.add_argument("--verify-inputs", action="store_true",
                      help="verify the E. coli rows and embedding caches")
    mode.add_argument("--extract", action="store_true",
                      help="embed the E. coli rows into --cache-root; both sizes, or one with --size")
    mode.add_argument("--batch", type=int, help="train the indexed row of batches.tsv, from 0")
    parser.add_argument("--size", choices=SIZES, help="one RiNALMo checkpoint size")
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--arm", choices=ARMS, help="fit one arm with an explicit size and seed")
    parser.add_argument("--cache-root", help="directory holding <benchmark>/<encoder>/ caches")
    parser.add_argument("--expected-gpu", default=EXPECTED_GPU)
    args = parser.parse_args(argv)
    if args.verify_only and (args.size or args.seed is not None or args.cache_root):
        parser.error("Source verification takes no size, seed or cache root.")
    if (args.verify_inputs or args.extract) and args.seed is not None:
        parser.error("Input verification and extraction take no training seed.")
    if args.batch is not None and (args.size or args.seed is not None):
        parser.error("--batch takes its size and seed from batches.tsv.")
    if not args.verify_only and args.cache_root is None:
        parser.error("Supply --cache-root with the saved embeddings.")
    training = not (args.verify_only or args.verify_inputs or args.extract)
    if args.arm is not None and (not training or args.batch is not None):
        parser.error("--arm requires explicit --size and --seed for training.")
    if training and args.batch is None and (args.size is None or args.seed is None):
        parser.error("Training requires --batch, or both --size and --seed.")

    root = WORKSPACE.resolve()
    snapshot = verify_package(root)
    if args.verify_only:
        return
    if (training or args.extract) and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Extraction and training require an allocated Slurm job.")
    if args.batch is not None:
        args.size, args.seed = batch_row(root, args.batch)
    if args.extract:
        # Extraction is the one mode that may create the cache root.
        Path(args.cache_root).expanduser().mkdir(parents=True, exist_ok=True)
    cache_root = cache_root_for(root, args.cache_root)

    sys.path.insert(0, str(root / "Code"))
    import torch
    from shared_code.fusion import token_embeddings

    gpu = check_gpu(torch, args.expected_gpu) if (training or args.extract) else None
    verification = token_embeddings.CacheVerification()
    sizes = (args.size,) if args.size else SIZES
    if args.extract:
        extract_job(sizes, cache_root, verification)
        return
    for size in sizes:
        streams, caches = read_inputs(size, cache_root, verification)
        with closing(streams):
            if training:
                train_job(root, args, snapshot, gpu, torch, streams, caches, verification)
    if not training:
        print("Input verification complete. No fits started.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(f"RiNALMo sizes stopped: {error}") from error
