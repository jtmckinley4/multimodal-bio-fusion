"""Compare the six E. coli follow-up fusion predictors with native mRNA-FM."""

from datetime import datetime, timezone
import hashlib
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .. import datasets
from . import run_identity, swap_plan, swap_reporting, swap_results


SCHEMA = "ecoli.mrnafm-paired-report.v1"
BENCHMARK = "ecoli_proteins"
SEEDS = (0, 1, 2)
REFERENCE = "mrnafm/unimodal:rna"
REFERENCE_POLICY = "retrospective-highest-observed-three-seed-test-single"
_SWAP_ENCODERS = {"rnaernie": "ernie", "ernierna": "ernie", "nucleicbert": "nucleicbert"}
_HEADS = ("mil", "concat")


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def _fit_paths(config, mil_lambda, roots):
    fits = [("reference", "mrnafm", "unimodal:rna")]
    fits.extend((workspace, encoder, head) for encoder, workspace in _SWAP_ENCODERS.items() for head in _HEADS)
    for workspace, encoder, variant in fits:
        for seed in SEEDS:
            recipe = {**config, "seed": seed, "entropy_lambda": float(mil_lambda) if variant == "mil" else 0.0}
            folder = Path(BENCHMARK) / encoder
            relative = swap_plan.result_path(folder, BENCHMARK, variant, recipe)
            if relative.parent != folder:
                raise ValueError("The requested recipe does not produce a canonical fit filename")
            yield workspace, relative.as_posix(), roots[workspace] / relative, encoder, variant, recipe


def _settings(config, mil_lambda, draws, bootstrap_seed):
    return {
        "schema": SCHEMA, "benchmark": BENCHMARK, "seeds": list(SEEDS), "reference": REFERENCE,
        "reference_policy": REFERENCE_POLICY, "config": dict(config), "mil_lambda": float(mil_lambda),
        "draws": draws, "bootstrap_seed": bootstrap_seed,
        "comparisons": [
            {"encoder": encoder, "kind": "fixed-single", "comparison": f"{head} vs native mRNA-FM",
             "first": f"{encoder}/{head}", "second": REFERENCE}
            for encoder in _SWAP_ENCODERS for head in _HEADS
        ],
    }


def _report_name(identity):
    return f"{BENCHMARK}__{_digest(identity)[:20]}.json"


def _validate_report(saved, path, settings, sources):
    if not isinstance(saved, dict):
        raise ValueError("Saved mRNA-FM report must be a JSON object")
    identity, analysis = saved.get("identity"), saved.get("analysis")
    if not isinstance(identity, dict) or any(identity.get(key) != value for key, value in settings.items()):
        raise ValueError(f"Saved mRNA-FM report settings differ: {path.name}")
    if (path.name != _report_name(identity) or not isinstance(analysis, dict)
            or saved.get("analysis_sha256") != _digest(analysis)):
        raise ValueError(f"Saved mRNA-FM report fingerprints differ: {path.name}")
    if identity.get("sources") != sources:
        raise ValueError(f"Saved mRNA-FM report fit files differ: {path.name}")
    summaries, per_seed = analysis.get("seed_summary"), analysis.get("per_seed")
    names = [item["first"] for item in settings["comparisons"]]
    if (not isinstance(summaries, list) or not isinstance(per_seed, list)
            or any(not isinstance(row, dict) for row in summaries + per_seed)
            or analysis.get("issues") != [] or analysis.get("units") != "accuracy percentage points"
            or [row.get("first") for row in summaries] != names
            or [(row.get("first"), row.get("seed")) for row in per_seed]
            != [(name, seed) for name in names for seed in SEEDS]
            or any(row.get("second") != REFERENCE for row in summaries + per_seed)
            or any(row.get("status") != "complete" or row.get("available_seeds") != list(SEEDS)
                   for row in summaries)):
        raise ValueError(f"Saved mRNA-FM report requires all six contrasts and three seeds: {path.name}")
    for row in summaries + per_seed:
        if (row.get("valid_draws") != settings["draws"]
                or any(type(row.get(field)) not in (int, float) or not isfinite(row[field])
                       for field in ("first_score", "second_score", "difference", "ci_low", "ci_high"))
                or row["ci_low"] > row["ci_high"]):
            raise ValueError(f"Saved mRNA-FM report lacks complete paired intervals: {path.name}")


def build_report(report_dir, *, reference_root, ernie_root, nucleicbert_root, config, mil_lambda,
                 original_encoders, draws=2000, bootstrap_seed=0, repository=None):
    """Calculate or reuse the report on the 21 saved fits and canonical test rows."""
    roots = {"reference": Path(reference_root), "ernie": Path(ernie_root),
             "nucleicbert": Path(nucleicbert_root)}
    settings = _settings(config, mil_lambda, draws, bootstrap_seed)
    spec = datasets.DATASETS[BENCHMARK]
    rows = datasets.blf_benchmark_rows(BENCHMARK)
    context = swap_reporting.benchmark_context(
        rows, task=spec.task, label_column=spec.label_column, split_column=spec.split_column,
    )
    all_labels = rows[spec.label_column].to_numpy(dtype=np.int64)
    test = rows[spec.split_column].to_numpy() == "test"
    truth, groups = all_labels[test], rows["sequence"].to_numpy()[test]
    n_classes = int(all_labels.max()) + 1

    models = {}
    sources = {key: {} for key in roots}
    for workspace, relative, path, encoder, variant, recipe in _fit_paths(config, mil_lambda, roots):
        content = path.read_bytes()
        record = json.loads(content)
        inputs = run_identity.recorded_blf_inputs(record)
        if (record["benchmark"] != BENCHMARK or record["variant"] != variant or record["config"] != recipe
                or type(record["config"]["seed"]) is not int
                or inputs["encoders"] != {**original_encoders, "rna": encoder}):
            raise ValueError(f"Fit recipe or encoder mapping differs: {path}")
        for field, expected in context.items():
            if inputs[field] != expected:
                raise ValueError(f"Fit {field} differ from the canonical benchmark: {path}")
        sources[workspace][relative] = hashlib.sha256(content).hexdigest()
        models.setdefault(f"{encoder}/{variant}", {})[recipe["seed"]] = {"data": record}

    identity = {
        **settings, "sources": sources, "context": context, "truth": run_identity.array_record(truth),
        "groups_sha256": _digest(groups.tolist()), "task": spec.task, "n_classes": n_classes,
        "source_sha256": {Path(filename).name: hashlib.sha256(Path(filename).read_bytes()).hexdigest()
                          for filename in (__file__, datasets.__file__, run_identity.__file__,
                                           swap_plan.__file__, swap_reporting.__file__,
                                           swap_results.__file__)},
    }
    path = Path(report_dir) / _report_name(identity)
    if path.exists():
        saved = json.loads(path.read_bytes())
        _validate_report(saved, path, settings, sources)
        return saved, path, False

    analysis = swap_reporting.calculate(
        {"models": models, "comparisons": settings["comparisons"], "seeds": SEEDS},
        truth=truth, groups=groups, task=spec.task, context=context,
        draws=draws, bootstrap_seed=bootstrap_seed, n_classes=n_classes,
    )
    saved = {
        "identity": identity, "analysis": analysis, "analysis_sha256": _digest(analysis),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "producer": run_identity.producer_record(
            device="cpu", repository=repository, packages=("numpy", "scipy", "pandas"),
        ),
    }
    _validate_report(saved, path, settings, sources)
    encoded = json.dumps(saved, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encoded + "\n")
    return saved, path, True


def read_report(report_dir, *, reference_root, ernie_root, nucleicbert_root, config, mil_lambda,
                draws=2000, bootstrap_seed=0):
    """Read one complete matching report and check the saved fit bytes."""
    paths = sorted(Path(report_dir).glob(f"{BENCHMARK}__*.json"))
    if not paths:
        return None, None
    roots = {"reference": Path(reference_root), "ernie": Path(ernie_root),
             "nucleicbert": Path(nucleicbert_root)}
    sources = {key: {} for key in roots}
    for workspace, relative, fit, *_ in _fit_paths(config, mil_lambda, roots):
        sources[workspace][relative] = hashlib.sha256(fit.read_bytes()).hexdigest()
    settings = _settings(config, mil_lambda, draws, bootstrap_seed)
    matches, rejected = [], []
    for path in paths:
        try:
            saved = json.loads(path.read_bytes())
            _validate_report(saved, path, settings, sources)
        except ValueError as error:
            rejected.append(error)
        else:
            matches.append((saved, path))
    if len(matches) > 1:
        raise ValueError("More than one saved mRNA-FM report matches these settings and fits")
    if not matches:
        if len(rejected) == 1:
            raise rejected[0]
        raise ValueError("No saved mRNA-FM report matches these settings and fits")
    return matches[0]
