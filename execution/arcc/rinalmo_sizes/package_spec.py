"""Prepare the RiNALMo-size source and the E. coli CSV; token caches are built on Newton."""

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


# Reuse the Coupled Mamba recipe's allowlist hashing and exclusive publication: both recipes
# package the three-stream trainer and a launcher.
mamba = _load_support("coupled_mamba/package_spec.py", "size_package_files")
support = mamba.support
git_state = mamba.git_state

SCHEMA = "rinalmo-sizes.package.v1"
RECIPE = "execution/arcc/rinalmo_sizes/"
RUNTIME = ("README.md", "run_rinalmo_sizes.py", "newton_rinalmo_sizes.sbatch", "batches.tsv")
# The modules that the three-stream trainer imports; the encoder registry is among them.
SHARED = mamba.SHARED
# Only E. coli is fitted, so only its CSV travels.
BENCHMARKS = {"ecoli_proteins": mamba.BENCHMARKS["ecoli_proteins"]}
# The launcher holds the same panel.
SIZES = ("rinalmo_micro", "rinalmo_giga")
ARMS = ("unimodal:rna", "mil", "concat")
ENCODERS = {"dna": "ntv2_100m", "prot": "esm2_8m"}
DIRECTORIES = ("outputs/logs", "outputs/rinalmo-sizes-newton")
SNAPSHOT = "source-snapshot.json"


def _sources():
    pairs = {name: name for name in (*SHARED, *BENCHMARKS.values())}
    pairs.update({RECIPE + name: name for name in RUNTIME})
    pairs["execution/arcc/requirements.txt"] = "requirements.txt"
    pairs["execution/arcc/newton_layout.py"] = "newton_layout.py"
    return pairs


def _role(source):
    if source in SHARED:
        return "scientific_python"
    return "dataset" if source in BENCHMARKS.values() else "execution_runtime"


def inventory(source_root):
    """Hash the recipe's allowlist: source, launcher and the E. coli CSV."""
    root = mamba._root(source_root)
    files = mamba.file_entries(root, _sources(), _role)
    return {
        "schema": SCHEMA, "experiment": "rinalmo_sizes", "source_root": str(root),
        "source_host": platform.node(), **git_state(root),
        "files": files, "total_bytes": sum(item["bytes"] for item in files),
        "benchmarks": list(BENCHMARKS), "sizes": list(SIZES), "arms": list(ARMS),
        "encoders": dict(ENCODERS), "training_seeds": [0, 1, 2],
        "directories": list(DIRECTORIES),
        "copied_data": True, "copied_caches": False,
        "excluded": ["notebooks", "embedding payloads", "model weights", "existing fits",
                     "reference fits", "tests", ".git"],
        "research_executed": False, "newton_validated": False,
    }


def write_package(plan, destination):
    # publish() reads git_state from the module that defines it, so keep the two in step.
    mamba.git_state = git_state
    return mamba.publish(plan, destination, recipe="rinalmo_sizes", sources=_sources(),
                         directories=DIRECTORIES)
