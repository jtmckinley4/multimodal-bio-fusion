"""Prepare the prediction-head source and benchmark CSVs; token caches stay on Newton."""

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
# package the three-stream trainer, a launcher and the same four benchmark CSVs.
mamba = _load_support("coupled_mamba/package_spec.py", "head_package_files")
support = mamba.support
git_state = mamba.git_state

SCHEMA = "prediction-heads.package.v1"
RECIPE = "execution/arcc/prediction_heads/"
RUNTIME = ("README.md", "run_prediction_heads.py", "newton_prediction_heads.sbatch", "batches.tsv")
# The modules that the three-stream trainer imports, and the replacement heads.
SHARED = (*mamba.SHARED, "Code/shared_code/fusion/prediction_heads.py")
BENCHMARKS = dict(mamba.BENCHMARKS)
# One row of the headline table per set; the launcher holds the same panel.
SETS = {
    "ecoli_proteins": ("ecoli_proteins", {}, "concat"),
    "ecoli_proteins_mrnafm": ("ecoli_proteins", {"rna": "mrnafm"}, "concat"),
    "cov_vac_degradation": ("cov_vac_degradation", {}, "cross"),
    "fungal_expression": ("fungal_expression", {}, "cross"),
    "mrna_stability": ("mrna_stability", {}, "concat"),
}
HEADS = ("attention_pooling", "textcnn_mean", "textcnn_mean_max", "mean_readout")
# The plan's critical ablations of H5, fitted on one declared set; see the launcher.
ABLATIONS = ("attention_pooling_one_query", "attention_pooling_no_skip",
             "attention_pooling_plain", "attention_pooling_sigmoid")
ABLATION_SET = "mrna_stability"
ENCODERS = {"dna": "ntv2_100m", "rna": "rnafm", "prot": "esm2_8m"}
DIRECTORIES = ("outputs/logs", "outputs/prediction-heads-newton")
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
    """Hash the recipe's allowlist: source, launcher and the four benchmark CSVs."""
    root = mamba._root(source_root)
    files = mamba.file_entries(root, _sources(), _role)
    return {
        "schema": SCHEMA, "experiment": "prediction_heads", "source_root": str(root),
        "source_host": platform.node(), **git_state(root),
        "files": files, "total_bytes": sum(item["bytes"] for item in files),
        "benchmarks": list(BENCHMARKS), "sets": {name: list(value) for name, value in SETS.items()},
        "heads": list(HEADS), "ablations": list(ABLATIONS), "ablation_set": ABLATION_SET,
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
    return mamba.publish(plan, destination, recipe="prediction_heads", sources=_sources(),
                         directories=DIRECTORIES)
