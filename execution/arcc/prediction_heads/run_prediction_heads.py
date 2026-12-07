"""
Verify a prepared prediction-head workspace or train one benchmark set and seed on Newton.
Each training job fits every listed prediction head on the fused model and on the single
encoders of one benchmark set, through the shared three-stream trainer.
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
# Benchmark key and the packaged CSV that defines its rows, labels and published split.
BENCHMARKS = {
    "ecoli_proteins": "datasets/E.Coli_proteins.csv",
    "cov_vac_degradation": "datasets/CoV_Vaccine_Degradation.csv",
    "fungal_expression": "datasets/Fungal_expression.csv",
    "mrna_stability": "datasets/mRNA_Stability.csv",
}
SINGLES = ("unimodal:dna", "unimodal:rna", "unimodal:prot")
# One row of the headline table per set: the benchmark, any encoder that replaces one of
# BioLangFusion's own, the fusion head with the highest score in that row, and the single
# encoders fitted beside it. The mRNA-FM set shares its DNA and protein encoders with the
# E. coli set, so only its RNA encoder is fitted alone there.
SETS = {
    "ecoli_proteins": ("ecoli_proteins", {}, "concat", SINGLES),
    "ecoli_proteins_mrnafm": ("ecoli_proteins", {"rna": "mrnafm"}, "concat", ("unimodal:rna",)),
    "cov_vac_degradation": ("cov_vac_degradation", {}, "cross", SINGLES),
    "fungal_expression": ("fungal_expression", {}, "cross", SINGLES),
    "mrna_stability": ("mrna_stability", {}, "concat", SINGLES),
}
# The plan's order: H5 first, then H1 (mean, then mean and max together), then H4.
HEADS = ("attention_pooling", "textcnn_mean", "textcnn_mean_max", "mean_readout")
# The plan's critical ablations of H5, each changing one thing against attention_pooling: one
# query instead of four, no mean skip, the plain softmax without the Set Transformer block,
# and independent sigmoid weights in place of that softmax, which is the non-competing form.
# They run on one named set rather than on all five, as the plan asks, because every set would
# take the schedule past 400 fits for an ablation that answers one question.
ABLATIONS = ("attention_pooling_one_query", "attention_pooling_no_skip",
             "attention_pooling_plain", "attention_pooling_sigmoid")
# mRNA stability is the declared set: on its exact-sequence-grouped split no head beats its
# validation-selected single, which is the weak fusion gain the plan asks the heads to be
# prioritized on. Mina's to confirm.
ABLATION_SET = "mrna_stability"
SEEDS = (0, 1, 2)
# The reference fits' recipe: the trainer's defaults with 100 channels and Equation 1.
SETTINGS = {"channels": 100, "tconv": "equation"}
EXPECTED_GPU = "NVIDIA H100 PCIe"
DEVICE = "cuda:0"
OUTPUTS = "outputs/prediction-heads-newton"


def heads_of(name):
    """The heads one set fits: the four of the plan's run order, and on one set the ablations.

    The ablations come last so that a job which runs out of walltime has finished the plan's
    priority order first, and a resubmission reads those fits back rather than repeating them.
    """
    if name not in SETS:
        raise ValueError(f"set must be one of {sorted(SETS)}, not {name!r}")
    return HEADS + (ABLATIONS if name == ABLATION_SET else ())


def arms_of(name):
    """The fused model and the single encoders fitted for one set, fused first."""
    _, _, fused, singles = SETS[name]
    return (fused, *singles)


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
    if snapshot.get("schema") != "prediction-heads.package.v1":
        raise ValueError("Prepare the prediction_heads recipe before running this launcher.")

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
        "run_prediction_heads.py", "batches.tsv",
        "code/shared_code/fusion/prediction_heads.py", "code/shared_code/fusion/train.py",
        *(name.casefold() for name in BENCHMARKS.values()),
    }
    if not required <= names:
        raise ValueError(f"Missing package entries: {sorted(required - names)}")
    print(f"Verified {len(names)} files against the prepared source snapshot.")
    return hashlib.sha256(contents).hexdigest()


def batch_row(root, index):
    """The benchmark set and seed on one row of the packaged schedule, counted from zero."""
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
        raise RuntimeError("Expose one allocated CUDA GPU to the prediction-head job.")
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


def cache_plan(names):
    """Every benchmark and encoder cache the named sets read, each once, in set order."""
    from shared_code.fusion import blf

    plan = []
    for name in names:
        benchmark, replaced, _, _ = SETS[name]
        for encoder in {**blf.ENCODER_OF_MODALITY, **replaced}.values():
            if (benchmark, encoder) not in plan:
                plan.append((benchmark, encoder))
    return plan


def extract_job(names, cache_root, verification):
    """Embed the packaged benchmark rows into the caches the fits read.

    Each cache is written by the shared extractor, which records the ordered-input
    fingerprint and a checksum per shard, the two records a fit requires. A complete cache
    is read back and not rebuilt, and an interrupted one resumes from its finished shards,
    so this job can be submitted again safely.
    """
    from shared_code import datasets
    from shared_code.encoders import ENCODERS
    from shared_code.fusion import token_embeddings

    plan = cache_plan(names)
    for done, (benchmark, key) in enumerate(plan, start=1):
        encoder = ENCODERS[key]
        rows = datasets.blf_benchmark_rows(benchmark)
        texts = token_embeddings.inputs_for_rows(encoder, list(rows["sequence"]))
        print(f"{done}/{len(plan)} {benchmark}/{key}: {len(texts)} rows")
        cache, computed = token_embeddings.extract(
            encoder, texts, cache_root / benchmark / key, DEVICE, verification=verification)
        cache.close()
        print(f"    {'extracted' if computed else 'already complete'}")
    print(f"Extraction complete: {len(plan)} caches under {cache_root}. No fits started.")


def read_inputs(root, name, cache_root, verification):
    """Open one set's rows and caches and bind them to their recorded extraction.

    The row frame comes from the packaged CSV under the project's length filter. Each cache
    must hold one row per sequence with the token count its encoder implies, carry the
    ordered-input fingerprint written at extraction, and match its shard checksums.
    """
    from shared_code.fusion import blf, run_identity, train

    benchmark, replaced, fused, _ = SETS[name]
    streams = blf.BenchmarkStreams.open(benchmark, cache_root, replaced)
    try:
        caches = {modality: run_identity.cache_record(cache.cache_dir, verification=verification)
                  for modality, cache in streams.caches.items()}
        # Building one fit identity checks the cache's input fingerprint against these rows.
        run_identity.identity_for_streams(
            streams, f"{fused}@{HEADS[0]}", train.TrainConfig(**SETTINGS, seed=SEEDS[0]),
            verification=verification)
    except BaseException:
        streams.close()
        raise
    counts = {split: len(streams.split_rows(split)) for split in ("train", "val", "test")}
    print(f"Verified {name}: {len(streams.rows)} rows {counts}, "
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
    """Bind a set's three seed jobs to one set of sources, inputs and runtime versions."""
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


def fit_tag(benchmark, arm, head, config):
    return (f"{benchmark}__{arm.replace(':', '-')}__head-{head}__lambda{config.entropy_lambda}"
            f"__ch{config.channels}__{config.tconv}__seed{config.seed}")


def train_job(root, args, snapshot_sha256, gpu, torch, streams, caches, verification):
    from dataclasses import asdict

    from shared_code.fusion import run_identity, train

    benchmark = SETS[args.set][0]
    config = train.TrainConfig(**SETTINGS, seed=args.seed)
    output = workspace_path(root, f"{OUTPUTS}/{args.set}")
    output.mkdir(parents=True, exist_ok=True)
    runtime = run_identity.producer_record(packages=("numpy", "pandas", "scipy", "torch"))
    evidence = {"schema": "prediction-heads-newton.run.v1", "set": args.set,
                "benchmark": benchmark, "source_snapshot_sha256": snapshot_sha256,
                "dataset_sha256": sha256(root / BENCHMARKS[benchmark]),
                "encoders": dict(streams.encoders), "caches": caches,
                "settings": {key: value for key, value in asdict(config).items() if key != "seed"},
                "arms": list(arms_of(args.set)), "heads": list(heads_of(args.set)),
                "gpu": gpu, "cuda": torch.version.cuda,
                "python": runtime["python"], "packages": runtime["packages"]}
    pin_run(output, evidence)
    evidence_sha256 = sha256(output / "run-inputs.json")
    execution = {"run_inputs_sha256": evidence_sha256,
                 "slurm_job_id": os.environ["SLURM_JOB_ID"], "gpu": gpu}

    with output_lock(output / f".seed{args.seed}.lock"):
        print(f"{args.set} / training seed {args.seed} / {gpu}")
        heads = (args.head,) if args.head is not None else heads_of(args.set)
        arms = (args.arm,) if args.arm is not None else arms_of(args.set)
        scores = {}
        # Head by head, so the plan's first priority finishes on every arm before the next.
        for head in heads:
            for arm in arms:
                variant = f"{arm}@{head}"
                tag = fit_tag(benchmark, arm, head, config)
                records = run_identity.execution_records(
                    streams, variant, config, output, tag=tag, verification=verification,
                    repository=root, device=DEVICE)
                path = output / f"{tag}.json"
                if path.exists():
                    saved = json.loads(path.read_bytes()).get("producer") or {}
                    if (records["run_identity"] is None
                            or saved.get("head_execution", {}).get("run_inputs_sha256") != evidence_sha256):
                        raise ValueError(f"Existing output is outside this Newton run: {path}")
                records["producer"]["head_execution"] = execution
                result = train.run(streams, variant, config, DEVICE, output, tag=tag, **records)
                scores[variant] = result.test_score
        expected = len(heads) * len(arms)
        if len(scores) != expected:
            raise RuntimeError("The job ended without all requested fit records.")
        print(f"{len(scores)}/{expected} fit records complete: "
              + ", ".join(f"{variant} {score:.4f}" for variant, score in scores.items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="verify package sources")
    mode.add_argument("--verify-inputs", action="store_true",
                      help="verify the benchmark rows and embedding caches")
    mode.add_argument("--extract", action="store_true",
                      help="embed the benchmark rows into --cache-root; all sets, or one with --set")
    mode.add_argument("--batch", type=int, help="train the indexed row of batches.tsv, from 0")
    parser.add_argument("--set", choices=tuple(SETS), help="one row of the headline table")
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--head", choices=HEADS + ABLATIONS,
                        help="fit one prediction head with an explicit set and seed")
    parser.add_argument("--arm", help="fit one arm with an explicit set and seed, "
                                      "such as concat, cross or unimodal:rna")
    parser.add_argument("--cache-root", help="directory holding <benchmark>/<encoder>/ caches")
    parser.add_argument("--expected-gpu", default=EXPECTED_GPU)
    args = parser.parse_args(argv)
    if args.verify_only and (args.set or args.seed is not None or args.cache_root):
        parser.error("Source verification takes no set, seed or cache root.")
    if (args.verify_inputs or args.extract) and args.seed is not None:
        parser.error("Input verification and extraction take no training seed.")
    if args.batch is not None and (args.set or args.seed is not None):
        parser.error("--batch takes its set and seed from batches.tsv.")
    if not args.verify_only and args.cache_root is None:
        parser.error("Supply --cache-root with the saved embeddings.")
    training = not (args.verify_only or args.verify_inputs or args.extract)
    if (args.head is not None or args.arm is not None) and (not training or args.batch is not None):
        parser.error("--head and --arm require explicit --set and --seed for training.")
    if training and args.batch is None and (args.set is None or args.seed is None):
        parser.error("Training requires --batch, or both --set and --seed.")
    if args.arm is not None and args.arm not in arms_of(args.set):
        parser.error(f"--arm must be one of {arms_of(args.set)} for {args.set}.")

    root = WORKSPACE.resolve()
    snapshot = verify_package(root)
    if args.verify_only:
        return
    if (training or args.extract) and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Extraction and training require an allocated Slurm job.")
    if args.batch is not None:
        args.set, args.seed = batch_row(root, args.batch)
    if args.extract:
        # Extraction is the one mode that may create the cache root.
        Path(args.cache_root).expanduser().mkdir(parents=True, exist_ok=True)
    cache_root = cache_root_for(root, args.cache_root)

    sys.path.insert(0, str(root / "Code"))
    import torch
    from shared_code.fusion import token_embeddings

    gpu = check_gpu(torch, args.expected_gpu) if (training or args.extract) else None
    verification = token_embeddings.CacheVerification()
    if args.extract:
        extract_job((args.set,) if args.set else tuple(SETS), cache_root, verification)
        return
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
        raise SystemExit(f"Prediction heads stopped: {error}") from error
