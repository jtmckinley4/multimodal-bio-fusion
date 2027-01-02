"""
Verify a prepared fusion-variants workspace or train one benchmark and seed on Newton.
Choose the December 1 panel or the two wider projections requested for Table 49.
"""

import argparse
from contextlib import closing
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
    from newton_layout import activate, output_lock, workspace_path
else:
    from execution.arcc.newton_layout import activate, output_lock, workspace_path


WORKSPACE = Path(__file__).resolve().parent
# Benchmark key and the packaged CSV that defines its rows, labels and published split.
BENCHMARKS = {
    "ecoli_proteins": "datasets/E.Coli_proteins.csv",
    "cov_vac_degradation": "datasets/CoV_Vaccine_Degradation.csv",
    "fungal_expression": "datasets/Fungal_expression.csv",
    "mrna_stability": "datasets/mRNA_Stability.csv",
}
# The variants asked for on the December 1 deck; shared_code/fusion/fusion_variants.py defines them.
DESIGNS = ("coupled_mamba_state64", "coupled_mamba_layers3", "coupled_mamba_bidirectional",
           "coupled_mamba@mean_readout", "projected_concat", "normalized_concat", "gelu_gate")
# Named here rather than imported, so --help and argument checking do not need torch.
SWEEP_DESIGNS = ("coupled_mamba_width256", "coupled_mamba_width512", "coupled_mamba_state128")
SEEDS = (0, 1, 2)
# The reference fits' recipe: the trainer's defaults with 100 channels and Equation 1.
SETTINGS = {"channels": 100, "tconv": "equation"}
EXPECTED_GPU = "NVIDIA H100 PCIe"
DEVICE = "cuda:0"
OUTPUTS = "outputs/fusion-variants-newton"
WIDTH_OUTPUTS = "outputs/projection-widths-newton"
# Her December 9 comment on slide 12: hidden width 256 and 512, state size 128. Its own
# folder, so a sweep fit is never read as one of the December 1 panel's.
SWEEP_OUTPUTS = "outputs/mamba-sweep-newton"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_package(root):
    """Check the prepared sources before importing any experiment code."""
    contents = workspace_path(root, "source-snapshot.json").read_bytes()
    snapshot = json.loads(contents)
    if snapshot.get("schema") != "fusion-variants.package.v1":
        raise ValueError("Prepare the fusion_variants recipe before running this launcher.")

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
        "run_fusion_variants.py", "batches.tsv",
        "code/shared_code/fusion/coupled_mamba.py", "code/shared_code/fusion/fusion_variants.py",
        "code/shared_code/fusion/train.py",
        *(name.casefold() for name in BENCHMARKS.values()),
    }
    if not required <= names:
        raise ValueError(f"Missing package entries: {sorted(required - names)}")
    print(f"Verified {len(names)} files against the prepared source snapshot.")
    return hashlib.sha256(contents).hexdigest()


def batch_row(root, index):
    """The benchmark and seed on one row of the packaged schedule, counted from zero."""
    with workspace_path(root, "batches.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not 0 <= index < len(rows):
        raise ValueError(f"batches.tsv has rows 0 to {len(rows) - 1}; got {index}.")
    benchmark, seed = rows[index]["benchmark"], int(rows[index]["seed"])
    if benchmark not in BENCHMARKS or seed not in SEEDS:
        raise ValueError(f"batches.tsv row {index} is outside the declared panel.")
    return benchmark, seed


def check_gpu(torch, expected_gpu):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Training requires an allocated Slurm job.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one allocated CUDA GPU to the fusion-variants job.")
    name = torch.cuda.get_device_name(0)
    if not expected_gpu.strip() or expected_gpu.casefold() not in name.casefold():
        raise RuntimeError(f"Unexpected GPU: {name} (expected {expected_gpu}).")
    return name


def cache_root_for(root, value):
    """The token caches are read in place; fits must never be written among them."""
    cache_root = Path(value).expanduser().resolve()
    if not cache_root.is_dir():
        raise ValueError(f"Missing embedding cache root: {cache_root}")
    for folder in (OUTPUTS, WIDTH_OUTPUTS, SWEEP_OUTPUTS, "outputs"):
        output = workspace_path(root, folder)
        if cache_root.is_relative_to(output) or output.is_relative_to(cache_root):
            raise ValueError("The embedding cache root overlaps the fit output folder.")
    return cache_root


def read_inputs(root, benchmark, cache_root, verification):
    """Open one benchmark's rows and caches and bind them to their recorded extraction.

    The row frame comes from the packaged CSV under the project's length filter. Each cache
    must hold one row per sequence with the token count its encoder implies, carry the
    ordered-input fingerprint written at extraction, and match its shard checksums.
    """
    from shared_code.fusion import blf, fusion_variants, run_identity, train  # noqa: F401 (registers the variants)

    streams = blf.BenchmarkStreams.open(benchmark, cache_root)
    try:
        caches = {modality: run_identity.cache_record(cache.cache_dir, verification=verification)
                  for modality, cache in streams.caches.items()}
        # Building one fit identity checks the cache's input fingerprint against these rows.
        run_identity.identity_for_streams(
            streams, DESIGNS[0], train.TrainConfig(**SETTINGS, seed=SEEDS[0]),
            verification=verification)
    except BaseException:
        streams.close()
        raise
    counts = {split: len(streams.split_rows(split)) for split in ("train", "val", "test")}
    print(f"Verified {benchmark}: {len(streams.rows)} rows {counts}, "
          f"caches {dict(streams.encoders)} at widths {streams.widths}.")
    return streams, caches


def pin_run(output, evidence):
    """Bind a benchmark's three seed jobs to one set of sources, inputs and runtime versions."""
    record = output / "run-inputs.json"
    with output_lock(output / ".run-inputs.lock", wait=True):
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

    from shared_code.fusion import fusion_variants, run_identity, train  # noqa: F401 (registers the variants)

    config = train.TrainConfig(**SETTINGS, seed=args.seed)
    if args.residual_gate:
        from shared_code.fusion.residual_gates.panel import DESIGNS as gates, CENTERED, result_folder
        if args.residual_gate not in gates:
            raise ValueError(f"Choose one residual gate from {tuple(gates)}")
        folder = ("outputs" if root.name == "residual-feature-gates"
                                               and "ARCC_LAYOUT_ROOT" in os.environ
                                               else "outputs/residual-feature-gates")
        args.design = gates[args.residual_gate]
        panel = (args.design,) if args.residual_gate == CENTERED else tuple(
            design for name, design in gates.items() if name != CENTERED)
    elif args.projection_widths:
        panel, folder = tuple(fusion_variants.PROJECTION_WIDTHS), WIDTH_OUTPUTS
    elif args.mamba_sweep:
        panel, folder = tuple(fusion_variants.MAMBA_SWEEP), SWEEP_OUTPUTS
    else:
        panel, folder = DESIGNS, OUTPUTS
    output = workspace_path(root, f"{folder}/{args.benchmark}")
    if args.residual_gate:
        output = result_folder(output, args.residual_gate)
    output.mkdir(parents=True, exist_ok=True)
    runtime = run_identity.producer_record(packages=("numpy", "pandas", "scipy", "torch"))
    evidence = {"schema": "fusion-variants-newton.run.v1", "benchmark": args.benchmark,
                "source_snapshot_sha256": snapshot_sha256,
                "dataset_sha256": sha256(root / BENCHMARKS[args.benchmark]),
                "encoders": dict(streams.encoders), "caches": caches,
                "settings": {key: value for key, value in asdict(config).items() if key != "seed"},
                "designs": list(panel), "gpu": gpu, "cuda": torch.version.cuda,
                "python": runtime["python"], "packages": runtime["packages"]}
    if args.projection_widths:
        from shared_code.fusion import blf

        evidence["projection_models"] = {}
        for design in panel:
            model = blf.build(streams, design, channels=config.channels, tconv=config.tconv)
            counts = {"stream_width": fusion_variants.PROJECTION_WIDTHS[design],
                      "joined_width": model.fusion.fuse.in_features,
                      "output_width": model.fusion.out_width,
                      "fusion_parameters": sum(p.numel() for p in model.fusion.parameters()),
                      "trainable_parameters": sum(p.numel() for p in model.parameters()
                                                  if p.requires_grad)}
            evidence["projection_models"][design] = counts
            print(f"{design}: {counts}")
            del model
    if args.mamba_sweep:
        from shared_code.fusion import blf

        # One changed argument per arm, recorded beside its built size, so a reader of the
        # results can see which setting moved and what it cost without rebuilding anything.
        evidence["mamba_models"] = {}
        for design in panel:
            model = blf.build(streams, design, channels=config.channels, tconv=config.tconv)
            counts = {"setting": dict(fusion_variants.MAMBA_SWEEP[design]),
                      "output_width": model.fusion.out_width,
                      "fusion_parameters": sum(p.numel() for p in model.fusion.parameters()),
                      "trainable_parameters": sum(p.numel() for p in model.parameters()
                                                  if p.requires_grad)}
            evidence["mamba_models"][design] = counts
            print(f"{design}: {counts}")
            del model
    pin_run(output, evidence)
    evidence_sha256 = sha256(output / "run-inputs.json")
    execution = {"run_inputs_sha256": evidence_sha256,
                 "slurm_job_id": os.environ["SLURM_JOB_ID"], "gpu": gpu}

    with output_lock(output / f".seed{args.seed}.lock"):
        print(f"{args.benchmark} / training seed {args.seed} / {gpu}")
        designs = (args.design,) if args.design is not None else panel
        scores = {}
        for design in designs:
            records = run_identity.execution_records(
                streams, design, config, output, verification=verification,
                repository=root, device=DEVICE)
            tag = (f"{args.benchmark}__{design}__lambda{config.entropy_lambda}"
                   f"__ch{config.channels}__{config.tconv}__seed{config.seed}")
            path = output / f"{tag}.json"
            if path.exists():
                saved = json.loads(path.read_bytes()).get("producer") or {}
                if (records["run_identity"] is None
                        or saved.get("variant_execution", {}).get("run_inputs_sha256") != evidence_sha256):
                    raise ValueError(f"Existing output is outside this Newton run: {path}")
            records["producer"]["variant_execution"] = execution
            result = train.run(streams, design, config, DEVICE, output, tag=tag, **records)
            scores[design] = result.test_score
        if set(scores) != set(designs):
            raise RuntimeError("The job ended without all requested fit records.")
        print(f"{len(scores)}/{len(designs)} fit records complete: "
              + ", ".join(f"{design} {score:.4f}" for design, score in scores.items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="verify package sources")
    mode.add_argument("--verify-inputs", action="store_true",
                      help="verify the benchmark rows and embedding caches")
    mode.add_argument("--batch", type=int, help="train the indexed row of batches.tsv, from 0")
    parser.add_argument("--benchmark", choices=tuple(BENCHMARKS))
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--residual-gate", help="One full-width gate or masked_concat, with benchmark and seed")
    parser.add_argument("--projection-widths", action="store_true",
                        help="Train only the Table 49 extensions at widths 512 and 600")
    parser.add_argument("--mamba-sweep", action="store_true",
                        help="Train only the December 9 recurrence sweep: widths 256 and 512, state 128")
    parser.add_argument("--design", choices=DESIGNS + SWEEP_DESIGNS,
                        help="fit one design with an explicit benchmark and seed")
    parser.add_argument("--cache-root", help="directory holding <benchmark>/<encoder>/ caches")
    parser.add_argument("--expected-gpu", default=EXPECTED_GPU)
    args = parser.parse_args(argv)
    if not args.verify_only and args.cache_root is None and "ARCC_LAYOUT_ROOT" in os.environ:
        args.cache_root = Path(os.environ["ARCC_CACHE_ROOT"])
    if args.verify_only and (args.benchmark or args.seed is not None or args.cache_root):
        parser.error("Source verification takes no benchmark, seed or cache root.")
    if args.verify_inputs and args.seed is not None:
        parser.error("Input verification takes no training seed.")
    if args.projection_widths and args.mamba_sweep:
        parser.error("Choose one panel: --projection-widths or --mamba-sweep.")
    if args.batch is not None and (args.benchmark or args.seed is not None):
        parser.error("--batch takes its benchmark and seed from batches.tsv.")
    if not args.verify_only and args.cache_root is None:
        parser.error("Supply --cache-root with the saved embeddings.")
    training = not (args.verify_only or args.verify_inputs)
    if args.residual_gate is not None and (not args.residual_gate or not training or args.batch is not None
                                          or args.design or args.projection_widths or args.mamba_sweep):
        parser.error("--residual-gate requires a separate explicit benchmark and seed.")
    if args.projection_widths and (not training or args.design is not None):
        parser.error("--projection-widths requires training without --design.")
    if args.design is not None and (not training or args.batch is not None):
        parser.error("--design requires explicit --benchmark and --seed for training.")
    if training and args.batch is None and (args.benchmark is None or args.seed is None):
        parser.error("Training requires --batch, or both --benchmark and --seed.")

    root = WORKSPACE.resolve()
    if root.name == "stream-projection-widths" and root.parent.name == "execution":
        activate(root)
    snapshot = verify_package(root)
    if args.verify_only:
        return
    if training and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Training requires an allocated Slurm job.")
    if training and json.loads((root / "source-snapshot.json").read_bytes()).get("newton_workspace") == "residual-feature-gates":
        activate(root)
        if not args.residual_gate:
            parser.error("This workspace requires an explicit --residual-gate, --benchmark and --seed.")
    if args.batch is not None:
        args.benchmark, args.seed = batch_row(root, args.batch)
    cache_root = cache_root_for(root, args.cache_root)

    sys.path.insert(0, str(root / "Code"))
    import torch
    from shared_code.fusion import token_embeddings

    gpu = check_gpu(torch, args.expected_gpu) if training else None
    verification = token_embeddings.CacheVerification()
    for benchmark in ((args.benchmark,) if args.benchmark else tuple(BENCHMARKS)):
        streams, caches = read_inputs(root, benchmark, cache_root, verification)
        with closing(streams):
            if training:
                train_job(root, args, snapshot, gpu, torch, streams, caches, verification)
    if not training:
        print("Input verification complete. No fits started.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(f"Fusion variants stopped: {error}") from error
