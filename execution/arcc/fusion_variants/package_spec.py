"""Prepare the fusion-variants source and benchmark CSVs; token caches stay on Newton."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import platform
import shutil


def _load_support(filename, name):
    path = Path(__file__).resolve().parents[1] / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Reuse the source updater's portable paths, Windows junction checks and stream hashes.
support = _load_support("package_update.py", "mamba_package_files")
git_state = _load_support("encoder_swaps/package_spec.py", "mamba_source_identity").git_state

SCHEMA = "fusion-variants.package.v1"
RECIPE = "execution/arcc/fusion_variants/"
RUNTIME = ("README.md", "run_fusion_variants.py", "newton_fusion_variants.sbatch", "batches.tsv",
           "submit_projection_widths.sbatch", "submit_mamba_sweep.sbatch")
# The modules that the three-stream trainer imports for a fusion-head fit, and no others.
SHARED = (
    "Code/shared_code/__init__.py",
    "Code/shared_code/datasets.py",
    "Code/shared_code/encoders.py",
    "Code/shared_code/sequences.py",
    "Code/shared_code/fusion/__init__.py",
    "Code/shared_code/fusion/blf.py",
    "Code/shared_code/fusion/codon_grid.py",
    "Code/shared_code/fusion/coupled_mamba.py",
    "Code/shared_code/fusion/fusion_variants.py",
    "Code/shared_code/fusion/residual_gates/__init__.py",
    "Code/shared_code/fusion/residual_gates/panel.py",
    "Code/shared_code/fusion/residual_gates/example_fusion.py",
    "Code/shared_code/fusion/residual_gates/mgelu_gate.py",
    "Code/shared_code/fusion/heads.py",
    "Code/shared_code/fusion/isoformer_reference.py",
    "Code/shared_code/fusion/prediction_heads.py",
    "Code/shared_code/fusion/run_identity.py",
    "Code/shared_code/fusion/textcnn.py",
    "Code/shared_code/fusion/token_embeddings.py",
    "Code/shared_code/fusion/train.py",
)
# The four benchmarks with completed Newton reference fits: benchmark key and the published
# CSV that defines its rows and split. Stability is last because it is the largest by far.
BENCHMARKS = {
    "ecoli_proteins": "datasets/E.Coli_proteins.csv",
    "cov_vac_degradation": "datasets/CoV_Vaccine_Degradation.csv",
    "fungal_expression": "datasets/Fungal_expression.csv",
    "mrna_stability": "datasets/mRNA_Stability.csv",
}
DESIGNS = ("coupled_mamba_state64", "coupled_mamba_layers3", "coupled_mamba_bidirectional",
           "coupled_mamba@mean_readout", "projected_concat", "normalized_concat", "gelu_gate")
ENCODERS = {"dna": "ntv2_100m", "rna": "rnafm", "prot": "esm2_8m"}
DIRECTORIES = ("outputs/logs", "outputs/fusion-variants-newton")
SNAPSHOT = "source-snapshot.json"


def _sources():
    pairs = {name: name for name in (*SHARED, *BENCHMARKS.values())}
    pairs.update({RECIPE + name: name for name in RUNTIME})
    pairs["execution/arcc/requirements.txt"] = "requirements.txt"
    pairs["execution/arcc/newton_layout.py"] = "newton_layout.py"
    return pairs


def _root(path):
    root = support._no_links(Path(path).expanduser().absolute()).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Expected an existing source directory: {root}")
    return root


def _source_file(root, name):
    path = support._no_links(root / support._relative_path(name)).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or escaping package source: {name}")
    return path


def _role(source):
    if source in SHARED:
        return "scientific_python"
    return "dataset" if source in BENCHMARKS.values() else "execution_runtime"


def file_entries(root, sources, role):
    """Hash each allowlisted source and record where it lands in the upload folder."""
    files = []
    for source, destination in sources.items():
        support._relative_path(destination)
        digest, size = support._file_identity(_source_file(root, source))
        files.append({
            "source": source, "destination": destination,
            "source_origin": "maintained_repository", "role": role(source),
            "source_sha256": digest, "initial_copy_sha256": digest, "bytes": size,
        })
    return sorted(files, key=lambda item: item["destination"])


def inventory(source_root):
    """Hash the recipe's allowlist: source, launcher and the four benchmark CSVs."""
    root = _root(source_root)
    files = file_entries(root, _sources(), _role)
    return {
        "schema": SCHEMA, "experiment": "fusion_variants", "source_root": str(root),
        "source_host": platform.node(), **git_state(root),
        "files": files, "total_bytes": sum(item["bytes"] for item in files),
        "benchmarks": list(BENCHMARKS), "designs": list(DESIGNS),
        "projection_widths": {"flag": "--projection-widths", "fits_per_batch": 2,
                              "designs": ["projected_concat_512", "projected_concat_600"]},
        "encoders": dict(ENCODERS), "training_seeds": [0, 1, 2], "fits_per_batch": len(DESIGNS),
        "directories": list(DIRECTORIES),
        "copied_data": True, "copied_caches": False,
        "excluded": ["notebooks", "embedding payloads", "model weights", "existing fits",
                     "reference fits", "tests", ".git"],
        "research_executed": False, "newton_validated": False,
    }


def write_package(plan, destination):
    return publish(plan, destination, recipe="fusion_variants", sources=_sources(),
                   directories=DIRECTORIES)


def publish(plan, destination, *, recipe, sources, directories):
    """Create an exclusive sibling folder, publishing its snapshot only after verification."""
    files = support._recorded_files(plan, recipe)
    if ({item["source"]: item["destination"] for item in plan["files"]} != sources
            or len(plan["files"]) != len(sources)
            or any(item.get("source_origin") != "maintained_repository" for item in plan["files"])
            or plan.get("directories") != list(directories)):
        raise ValueError(f"The {recipe} package must match its recipe.")
    root = _root(plan["source_root"])
    target = support._no_links(Path(destination).expanduser().absolute()).resolve()
    if target.exists():
        raise FileExistsError(f"Preserve the existing destination: {target}")
    if target.parent != root.parent or target == root:
        raise ValueError("Destination must be a new sibling of the repository.")
    current = git_state(root)
    if any(plan.get(key) != value for key, value in current.items()):
        raise ValueError("Source state changed; inspect a fresh preparation inventory.")
    verified = support._verified_sources(plan, {"maintained_repository": root}, files)

    target.mkdir(exist_ok=False)
    for name, source in verified.items():
        copied = support._no_links(target / name)
        copied.parent.mkdir(parents=True, exist_ok=True)
        support._verify_file(source, files[name])
        with source.open("rb") as reader, copied.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        support._verify_file(copied, files[name])
    for name, source in verified.items():
        support._verify_file(source, files[name])
    for directory in directories:
        support._no_links(target / directory).mkdir(parents=True, exist_ok=True)
    record = {**plan, "captured_utc": datetime.now(timezone.utc).isoformat(),
              "package_status": "prepared; not transferred or executed"}
    with (target / SNAPSHOT).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, indent=2) + "\n")
    return record
