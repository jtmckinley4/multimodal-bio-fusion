"""Prepare or run the four ERNIE-RNA swaps with the existing BLF cross-attention head."""

import argparse
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


BENCHMARKS = ("ecoli_proteins", "cov_vac_degradation", "fungal_expression", "mrna_stability")
ENCODERS = {"dna": "ntv2_100m", "rna": "ernierna", "prot": "esm2_8m"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(destination):
    from execution.arcc.fusion_variants.package_spec import SHARED, BENCHMARKS as csv_files
    from shared_code import datasets
    from shared_code.fusion import run_identity, train

    root = Path(__file__).resolve().parents[3]
    results = root / "Code/stage4/results"
    parents = {}
    for key in BENCHMARKS:
        # Only the RNA width changes relative to the reference cross-attention head.
        folder = ("newton_ecoli_ernie/outputs/ecoli_ernie" if key == "ecoli_proteins"
                  else "newton_rna_encoder_swaps/outputs/rna_encoder_swaps")
        source = results / folder / "phaseB" / key / "ernierna"
        reference = results / "newton_h100_seeds012/outputs/phaseA" / key
        concat, = source.glob("*__concat__*__seed0.json")
        cross, = reference.glob("*__cross__*__seed0.json")
        old = json.loads(concat.read_bytes())
        baseline = json.loads(cross.read_bytes())
        config = train.TrainConfig(tconv="equation", channels=100, seed=0)
        identity = run_identity.blf_identity(
            rows=datasets.blf_benchmark_rows(key), benchmark=key, variant="cross", config=asdict(config),
            encoders=ENCODERS, caches=old["identity"]["inputs"]["caches"], task=datasets.DATASETS[key].task)
        model = baseline["identity"]["model"]
        model["widths"]["rna"] = 768
        if (identity["inputs"] != old["identity"]["inputs"] or identity["model"] != model
                or not old["config"] == baseline["config"] == asdict(config)):
            raise ValueError(f"Unmatched reference for {key}")
        parents[key] = {"inputs": identity["inputs"], "model": model,
                        "sources": {str(p.relative_to(root).as_posix()): sha(p) for p in (concat, cross)}}

    destination.mkdir(parents=True, exist_ok=False)
    files = {name: root / name for name in (*SHARED, *csv_files.values())
             if "residual_gates/" not in name and not name.endswith("/fusion_variants.py")}
    files.update({"ernie_cross.py": Path(__file__), "newton_layout.py": root / "execution/arcc/newton_layout.py",
                  "ernie_cross.sbatch": Path(__file__).with_suffix(".sbatch")})
    for name, path in files.items():
        target = destination / name
        target.parent.mkdir(exist_ok=True, parents=True)
        if name.endswith(".sbatch"):
            target.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        else:
            shutil.copyfile(path, target)
    (destination / "references.json").write_text(json.dumps(parents, sort_keys=True), encoding="utf8")
    with (destination / "SHA256SUMS").open("w", newline="\n") as out:
        for name in sorted([*files, "references.json"]):
            print(sha(destination / name), " " + name, file=out)
    print(sha(destination / "SHA256SUMS"))


def run(index):
    from newton_layout import paths, output_lock
    import torch
    from shared_code import datasets
    from shared_code.fusion import blf, run_identity, token_embeddings, train

    root = Path.cwd().resolve()
    if root.name != "ernie-cross" or not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one allocated GPU in execution/ernie-cross")
    gpu = torch.cuda.get_device_name(0)
    if "H100 PCIe" not in gpu:
        raise RuntimeError(gpu)
    layout = paths(root)
    references = json.loads((root / "references.json").read_bytes())
    for key in (BENCHMARKS if index is None else [BENCHMARKS[index // 3]]):
        spec = datasets.DATASETS[key]
        extension = "ecoli-rna-extension" if key == "ecoli_proteins" else "rna-encoder-swaps"
        rna = layout["ARCC_LAYOUT_ROOT"] / "embeddings/extensions" / extension
        config = train.TrainConfig(tconv="equation", channels=100, seed=0 if index is None else index % 3)
        output = layout["ARCC_RESULTS_ROOT"] / key / "ernierna"
        with closing(blf.BenchmarkStreams(key, datasets.blf_benchmark_rows(key), {}, spec.task,
                                          encoders=ENCODERS.copy())) as streams:
            for modality, encoder in ENCODERS.items():
                base = rna if modality == "rna" else layout["ARCC_CACHE_ROOT"]
                streams.caches[modality] = token_embeddings.summarize(base / key / encoder)
            streams.check()
            records = run_identity.execution_records(streams, "cross", config, output, repository=root,
                                                     verification=token_embeddings.CacheVerification(), device="cuda")
            identity = records["run_identity"]
            if not identity or any(identity[k] != references[key][k] for k in ("inputs", "model")):
                raise ValueError(f"{key}: inputs or model do not match the frozen references")
            print(key, streams.widths, len(streams.rows), "verified", gpu, flush=True)
            if index is None:
                blf.build(streams, "cross", channels=config.channels, tconv=config.tconv).to("cuda")
                continue
            records["producer"].update(slurm_job_id=os.environ["SLURM_JOB_ID"],
                                       package_sha256=sha(root / "SHA256SUMS"))
            output.mkdir(parents=True, exist_ok=True)
            with output_lock(output / f".seed{config.seed}.lock"):
                result = train.run(streams, "cross", config, "cuda", output, require_predictions=True, **records)
                print(key, config.seed, result.test_score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--index", type=int, choices=range(12))
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[3] if args.prepare else Path.cwd()
    sys.path[:0] = [str(base), str(base / "Code")]
    if args.prepare:
        prepare(args.prepare)
    else:
        run(args.index)
