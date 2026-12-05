"""Read saved partner fits and report paired RPI2241 test AUROC differences."""

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from . import entity_embeddings, pair_sources, pair_study, pair_tasks, pair_training, run_identity, train


SCHEMA = "rpi2241-paired-auroc.v1"
REPORT_NAME = "rpi2241-paired-auroc-v1.json"
TRAINING_SEEDS = (0, 1, 2)
DRAWS = 2000
BOOTSTRAP_SEED = 0
# The dual split provides two one-side intervals, with protein grouping shown first.
GROUPING = {"both": ("right", "left"), "left": ("left",), "right": ("right",)}
CONTRASTS = tuple(
    (arm, reference)
    for reference in ("left_only", "right_only")
    for arm in pair_study.PANEL[2:]
) + tuple((arm, "concat") for arm in pair_study.PANEL[3:])


def saved_pair_context(root, result_set, frame, splits, recipe):
    """Check the table and recover fit settings and cache identities from records."""
    is_rpi2241 = frame.name == "rpi2241"
    declared = recipe if is_rpi2241 else recipe["tables"][frame.name]
    entities = declared["caches"] if is_rpi2241 else declared["entities"]
    split_records = {side: pair_study.split_record(split) for side, split in splits.items()}
    table_record = pair_study.table_record(frame)
    if table_record != declared["table"] or split_records != declared["recorded_splits"]:
        raise ValueError("The table or splits differ from the recorded recipe.")

    config = pair_training.PairConfig(**recipe["config"])
    for side, entry in entities.items():
        encoder = entity_embeddings.encoder_for(frame.modality(side), entry["encoder"])
        names, inputs = entity_embeddings.inputs_for(encoder, frame.sequences(side))
        if entity_embeddings.identity_fingerprint(names, inputs) != entry["input_sha256"]:
            raise ValueError(f"The {side} entities differ from the recorded inputs.")

    if result_set in {"historical", "laptop"}:
        return config, entities, None

    run_path = (root if is_rpi2241 else root / frame.name) / "run-inputs.json"
    run_bytes = run_path.read_bytes()
    run = json.loads(run_bytes)
    expected_schema = "rpi2241-newton.run.v1" if is_rpi2241 else "pair-tables-newton.run.v1"
    if run.get("schema") != expected_schema or run["splits"] != split_records:
        raise ValueError("The Newton run record does not match the selected recipe.")

    if is_rpi2241:
        caches = {
            side: {**entry, "revision": recipe["extraction_revisions"][side]}
            for side, entry in entities.items()
        }
    else:
        if run["table"] != table_record or run["config"] != {
                key: value for key, value in config.as_record().items() if key != "seed"}:
            raise ValueError("The Newton run table or fit settings differ from the recorded recipe.")
        caches = run["caches"]
        cache_keys = ("modality", "encoder", "revision", "entities", "input_sha256")
        for side, entry in entities.items():
            encoder = entity_embeddings.encoder_for(frame.modality(side), entry["encoder"])
            limit = entity_embeddings.token_limit(encoder, config.max_tokens)
            if (any(caches[side][key] != entry[key] for key in cache_keys)
                    or caches[side]["token_limit"] != limit):
                raise ValueError(f"The recorded {side} cache differs from the pinned inputs.")
    return config, caches, hashlib.sha256(run_bytes).hexdigest()


def read_fits(root, result_set, frame, splits, seeds, recipe_path):
    """Verify saved fits and retain the exact bytes that their hashes identify."""
    recipe = json.loads(recipe_path.read_bytes())
    base_config, caches, run_hash = saved_pair_context(root, result_set, frame, splits, recipe)
    records, issues = {}, []
    metric_bounds = (
        {"auroc": (0, 1), "auprc": (0, 1)}
        if frame.kind == "binding"
        else {"rmse": (0, np.inf), "spearman": (-1, 1), "concordance": (0, 1)}
    )
    for side, split in splits.items():
        test_rows = split["indices"]["test"].tolist()
        test_truth = frame.pairs.iloc[test_rows]["label"].tolist()
        for seed in seeds:
            config = replace(base_config, seed=seed)
            for key in pair_study.PANEL:
                path = pair_study.result_path(root, frame, key, config, held_out=side)
                expected = pair_study.study_identity(frame, split, key, config, caches)
                label = {"held_out": side, "seed": seed, "arm": key}
                try:
                    try:
                        raw = path.read_bytes()
                    except FileNotFoundError:
                        issues.append({**label, "issue": "missing"})
                        continue
                    fit = json.loads(raw)
                    if fit.get("schema") != pair_study.SCHEMA or fit["identity"] != expected:
                        raise ValueError("fit metadata differs from the recorded recipe")
                    execution = fit["producer"].get("partner_execution", {})
                    if run_hash is not None and execution.get("run_inputs_sha256") != run_hash:
                        raise ValueError("fit belongs to a different Newton run")
                    result = fit["result"]
                    predictions = np.asarray(result["test_score"], dtype=float)
                    if (result["test_rows"] != test_rows or result["test_truth"] != test_truth
                            or predictions.shape != (len(test_rows),)
                            or not np.isfinite(predictions).all()):
                        raise ValueError("saved predictions do not match the ordered test rows")
                    for metric, (low, high) in metric_bounds.items():
                        value = result["test"][metric]
                        if frame.kind == "affinity" and metric != "rmse" and (value is None or np.isnan(value)):
                            continue  # A constant scorer has undefined rank metrics.
                        if not np.isfinite(value) or not low <= value <= high:
                            raise ValueError(f"invalid saved test {metric}")
                    records[side, seed, key] = {
                        "fit": fit, "path": path, "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
                    issues.append({**label, "issue": f"incompatible: {error}"})
    return records, issues


def score_rows(records, frame):
    """Use the shared score and control display for the verified records."""
    rows = []
    for (side, seed, arm), entry in records.items():
        row, = pair_study.panel_table({"results": {arm: entry["fit"]}}, frame)
        rows.append({**row, "held_out": side, "seed": seed, "arm": arm})
    return rows


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def report_identity(records, frame, splits):
    """Bind the report to a complete three-seed cohort and its resampling units."""
    expected = {(split, seed, arm) for split in GROUPING
                for seed in TRAINING_SEEDS for arm in pair_study.PANEL}
    if frame.name != "rpi2241" or frame.kind != "binding" or set(records) != expected:
        raise ValueError("The paired report requires all 54 Newton RPI2241 fits.")
    run_hashes = {entry["fit"]["producer"].get("partner_execution", {}).get("run_inputs_sha256")
                  for entry in records.values()}
    if len(run_hashes) != 1 or None in run_hashes:
        raise ValueError("The fits must come from one recorded Newton run.")

    return {
        "schema": SCHEMA,
        "metric": "test_auroc",
        "training_seeds": list(TRAINING_SEEDS),
        "draws": DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "run_inputs_sha256": next(iter(run_hashes)),
        "table": pair_study.table_record(frame),
        "splits": {name: pair_study.split_record(splits[name]) for name in GROUPING},
        "grouping": {name: list(sides) for name, sides in GROUPING.items()},
        "groups_sha256": {side: _digest(frame.groups(side).tolist()) for side in pair_tasks.SIDES},
        "contrasts": [list(contrast) for contrast in CONTRASTS],
        "fit_sha256": {f"rpi2241/held_out_{split}/{arm}__seed{seed}.json": records[split, seed, arm]["sha256"]
                       for split, seed, arm in sorted(expected)},
    }


def _paired_rows(truth, predictions, seed_scores, groups):
    """Average seed-specific AUROCs within each paired group resample."""
    group_count = len(set(groups))
    if group_count < 2:
        raise ValueError("Paired intervals require at least two test groups.")

    undefined = 0

    def score_auroc(_task, labels, values):
        nonlocal undefined
        score = pair_tasks.auroc(labels, values)
        if not np.isfinite(score):
            undefined += 1
        return score

    comparisons = [(f"{arm}_vs_{reference}", arm, reference) for arm, reference in CONTRASTS]
    paired = train.seed_averaged_bootstrap(
        "binding", truth, predictions, comparisons, groups=groups,
        draws=DRAWS, seed=BOOTSTRAP_SEED, score_fn=score_auroc,
    )
    # AUROC is undefined only when a shared draw has one class. Every arm and seed
    # sees that same draw, and the observed test set is checked before resampling.
    invalid_draws, remainder = divmod(undefined, len(pair_study.PANEL) * len(TRAINING_SEEDS))
    if remainder or invalid_draws > DRAWS:
        raise ValueError("Unexpected undefined AUROC count.")
    for row, (arm, reference) in zip(paired, CONTRASTS, strict=True):
        gaps = seed_scores[arm] - seed_scores[reference]
        row.update({
            "arm": arm, "reference": reference,
            "first_score": float(np.mean(seed_scores[arm])),
            "second_score": float(np.mean(seed_scores[reference])),
            "seed_differences": gaps.tolist(),
            "seed_sd": float(np.std(gaps, ddof=1)),
            "valid_draws": DRAWS - invalid_draws,
        })
        if invalid_draws:
            row.update(ci_low=None, ci_high=None, first_wins=None)
    return paired


def calculate(records, frame, splits):
    """Calculate the fixed contrasts from verified test predictions."""
    summary, contrasts = [], []
    for split, grouped_sides in GROUPING.items():
        positions = splits[split]["indices"]["test"]
        truth = frame.pairs.iloc[positions]["label"].to_numpy()
        if set(truth) != {0, 1}:
            raise ValueError(f"Both test classes are required for the {split} split.")
        predictions, seed_scores = {}, {}
        for arm in pair_study.PANEL:
            results = [records[split, seed, arm]["fit"]["result"] for seed in TRAINING_SEEDS]
            predictions[arm] = [np.asarray(result["test_score"], dtype=float) for result in results]
            seed_scores[arm] = np.array([pair_tasks.auroc(truth, pred) for pred in predictions[arm]])
            recorded = [result["test"]["auroc"] for result in results]
            if not np.allclose(seed_scores[arm], recorded, rtol=0, atol=1e-12):
                raise ValueError(f"Saved test AUROC disagrees with predictions for {split}/{arm}.")
            summary.append({"held_out": split, "arm": arm,
                            "mean_auroc": float(np.mean(seed_scores[arm])),
                            "seed_auroc": seed_scores[arm].tolist()})

        for side in grouped_sides:
            groups = frame.groups(side)[positions]
            contrasts.extend({**row, "held_out": split, "grouped_by": frame.modality(side)}
                             for row in _paired_rows(truth, predictions, seed_scores, groups))
    return {"scores": summary, "contrasts": contrasts}


def read_report(path, records, frame, splits):
    """Read a report only when it belongs to the selected fits and method."""
    report = json.loads(path.read_bytes())
    if (report.get("identity") != report_identity(records, frame, splits)
            or report.get("analysis_sha256") != _digest(report["analysis"])):
        raise ValueError(f"The saved paired report is incompatible: {path}")
    return report["analysis"]


def publish_report(path, records, frame, splits, repository):
    """Write a new versioned analysis, preserving any existing report."""
    if path.is_file():
        return read_report(path, records, frame, splits), False
    identity = report_identity(records, frame, splits)
    for entry in records.values():
        if hashlib.sha256(entry["path"].read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"The saved fit changed after reading: {entry['path']}")
    analysis = calculate(records, frame, splits)
    producer = run_identity.producer_record(device="cpu", repository=repository,
                                            packages=("numpy", "pandas", "scipy"))
    sources = (Path(__file__), Path(pair_tasks.__file__), Path(train.__file__),
               Path(pair_study.__file__))
    producer["source_sha256"] = {source.name: hashlib.sha256(source.read_bytes()).hexdigest()
                                 for source in sources}
    report = {"identity": identity, "analysis": analysis, "analysis_sha256": _digest(analysis),
              "created_utc": datetime.now(timezone.utc).isoformat(), "producer": producer}
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return analysis, True


def main():
    """Build the RPI2241 report from the retained Newton cohort on CPU."""
    repo = Path(__file__).resolve().parents[3]
    stage = repo / "Code" / "stage4"
    root = stage / "results" / "partner_tasks_newton"
    recipe_path = repo / "execution" / "arcc" / "partner_tasks" / "input-identity.json"
    recipe = json.loads(recipe_path.read_bytes())
    frame = pair_sources.read_pair_dataset(stage / "data" / "pairs" / "rpi2241")
    splits = {side: pair_tasks.disjoint_split(frame, held_out=side, seed=recipe["split_seed"])
              for side in GROUPING}
    records, issues = read_fits(root, "newton", frame, splits, TRAINING_SEEDS, recipe_path)
    if issues:
        raise ValueError(f"Incomplete saved fits: {issues}")
    path = root / "reports" / REPORT_NAME
    analysis, written = publish_report(path, records, frame, splits, repo)
    print(f"{'Saved' if written else 'Verified'} {len(analysis['contrasts'])} paired contrasts: {path}")


if __name__ == "__main__":
    main()
