"""Prepare the partner-table source only; stage the built tables separately."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import platform


def _load_recipe_support():
    path = Path(__file__).resolve().parents[1] / "coupled_mamba/package_spec.py"
    spec = importlib.util.spec_from_file_location("pair_tables_package_files", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The source-only copy rules are the Coupled Mamba recipe's; only the allowlist differs.
base = _load_recipe_support()
support = base.support

SCHEMA = "pair-tables.package.v1"
RECIPE = "execution/arcc/pair_tables/"
RUNTIME = (
    "README.md", "run_pair_tables.py", "newton_pair_tables.sbatch", "benchmark_kiba.py",
    "batches.tsv", "input-identity.json", "record_table_identity.py",
)
SHARED = (
    "Code/shared_code/__init__.py",
    "Code/shared_code/encoders.py",
    "Code/shared_code/sequences.py",
    "Code/shared_code/fusion/__init__.py",
    "Code/shared_code/fusion/coupled_mamba.py",
    "Code/shared_code/fusion/entity_embeddings.py",
    "Code/shared_code/fusion/heads.py",
    "Code/shared_code/fusion/isoformer_reference.py",
    "Code/shared_code/fusion/pair_models.py",
    "Code/shared_code/fusion/pair_sources.py",
    "Code/shared_code/fusion/pair_study.py",
    "Code/shared_code/fusion/pair_tasks.py",
    "Code/shared_code/fusion/pair_training.py",
    "Code/shared_code/fusion/run_identity.py",
    "Code/shared_code/fusion/token_embeddings.py",
)
# DNA with binding protein, the two protein with ligand affinity tables, the larger RNA
# with binding protein table, then RNA with small molecule twice: the hit calls, and the
# microarray Z-score they were made from.
TABLES = ("dapseq", "davis", "kiba", "npinter-matched", "robin-rna", "robin-rna-signal")
DIRECTORIES = ("inputs", "outputs/logs", "outputs/pair-tables-newton")


def _sources():
    pairs = {name: name for name in SHARED}
    pairs.update({RECIPE + name: name for name in RUNTIME})
    pairs["execution/arcc/requirements.txt"] = "requirements.txt"
    pairs["execution/arcc/newton_layout.py"] = "newton_layout.py"
    return pairs


def inventory(source_root):
    """Hash only the recipe's source allowlist, without opening scientific inputs."""
    root = base._root(source_root)
    files = base.file_entries(
        root, _sources(),
        lambda source: "scientific_python" if source in SHARED else "execution_runtime")
    return {
        "schema": SCHEMA, "experiment": "pair_tables", "source_root": str(root),
        "source_host": platform.node(), **base.git_state(root),
        "files": files, "total_bytes": sum(item["bytes"] for item in files),
        "tables": list(TABLES), "held_out": ["left", "right", "both"],
        "training_seeds": [0, 1, 2], "fits_per_batch": 6,
        "inputs": {table: f"inputs/{table}" for table in TABLES},
        "directories": list(DIRECTORIES),
        "copied_data": False, "copied_caches": False,
        "excluded": ["notebooks", "built tables", "embedding payloads", "model weights",
                     "existing fits", "tests", ".git"],
        "research_executed": False, "newton_validated": False,
    }


def write_package(plan, destination):
    return base.publish(plan, destination, recipe="pair_tables", sources=_sources(),
                        directories=DIRECTORIES)
