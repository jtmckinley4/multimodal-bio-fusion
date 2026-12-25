"""Prepare the GTEx interleaved-Mamba source and the pilot table; its caches are built on Newton."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import platform


def _load_support(filename, name):
    path = Path(__file__).resolve().parents[1] / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Reuse the Coupled Mamba recipe's allowlist hashing and exclusive publication: this recipe
# packages the same trainer and identity modules, with the pilot table in place of the
# four benchmark CSVs.
mamba = _load_support("coupled_mamba/package_spec.py", "gtex_package_files")
support = mamba.support
git_state = mamba.git_state

SCHEMA = "gtex-mamba.package.v1"
RECIPE = "execution/arcc/gtex_mamba/"
RUNTIME = ("README.md", "run_gtex_mamba.py", "newton_gtex_mamba.sbatch", "batches.tsv")
# The trainer's modules, the aggregation and the extraction it needs to build its own caches.
SHARED = (
    *mamba.SHARED,
    "Code/shared_code/fusion/isoformer.py",
    "Code/shared_code/fusion/isoformer_mamba.py",
    "Code/shared_code/fusion/isoformer_cache.py",
)
# The published pilot table: 2,000 transcripts and their thirty tissue columns. The pilot's
# token caches are not in the repository, so the recipe extracts them in its own job.
PILOT = "datasets/GTEx_pilot.csv"
STREAM_SETS = ("dna+rna+prot", "dna+rna", "dna+prot", "rna+prot")
DESIGN = "interleaved_mamba"
# The one stream set the pilot's own ablation never fitted, so its matched
# cross-attention reference is fitted here rather than read from the pilot.
MATCHED_REFERENCES = ("rna+prot",)
ENCODERS = {"dna": "ntv2_100m", "rna": "ntv2_100m", "prot": "esm2_150m"}
CROP = {"dna": None, "rna": 12_000, "prot": 1_022}
DIRECTORIES = ("outputs/logs", "outputs/gtex-mamba-newton", "inputs/gtex_caches")
SNAPSHOT = "source-snapshot.json"


def _sources():
    pairs = {name: name for name in (*SHARED, PILOT)}
    pairs.update({RECIPE + name: name for name in RUNTIME})
    pairs["execution/arcc/requirements.txt"] = "requirements.txt"
    pairs["execution/arcc/newton_layout.py"] = "newton_layout.py"
    return pairs


def _role(source):
    if source in SHARED:
        return "scientific_python"
    return "dataset" if source == PILOT else "execution_runtime"


def inventory(source_root):
    """Hash the recipe's allowlist: source, launcher and the published pilot table."""
    root = mamba._root(source_root)
    files = mamba.file_entries(root, _sources(), _role)
    return {
        "schema": SCHEMA, "experiment": "gtex_mamba", "source_root": str(root),
        "source_host": platform.node(), **git_state(root),
        "files": files, "total_bytes": sum(item["bytes"] for item in files),
        "pilot_table": PILOT, "design": DESIGN, "stream_sets": list(STREAM_SETS),
        "matched_references": list(MATCHED_REFERENCES),
        "encoders": dict(ENCODERS), "crop": dict(CROP), "training_seeds": [0, 1, 2],
        "directories": list(DIRECTORIES),
        "copied_data": True, "copied_caches": False, "extracts_caches": True,
        "excluded": ["notebooks", "embedding payloads", "model weights", "existing fits",
                     "reference fits", "tests", ".git"],
        "research_executed": False, "newton_validated": False,
    }


def write_package(plan, destination):
    # publish() reads git_state from the module that defines it, so keep the two in step.
    mamba.git_state = git_state
    return mamba.publish(plan, destination, recipe="gtex_mamba", sources=_sources(),
                         directories=DIRECTORIES)
