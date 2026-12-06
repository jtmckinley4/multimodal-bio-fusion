"""Paired test-AUROC intervals for the DAP-seq fusion models, from the saved Newton fits.

In DAP-seq the left partner is a DNA window and the right partner is a transcription factor.
This script reuses the reader and the calculation of the RPI2241 saved report
(Code/shared_code/fusion/partner_reporting.py): the same six models and eleven comparisons,
training seeds 0 to 2 averaged inside each of 2,000 draws, and whole groups resampled together
(genomic bins for DNA, factor families for protein). Only the pair table, the result set and
the report's name differ. It fits nothing and opens no embedding cache.

    python Code/stage4/dapseq_paired_report.py

The saved report is written once to Code/stage4/results/newton_pair_tables/reports/. An existing
report is verified against the current fits and never replaced.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "Code"))

from shared_code.fusion import (  # noqa: E402
    pair_sources, pair_study, pair_tasks, partner_reporting, run_identity, train,
)

TABLE = "dapseq"
SCHEMA = "dapseq-paired-auroc.v1"
REPORT_NAME = "dapseq-paired-auroc-v1.json"


def report_identity(records, frame, splits):
    """Bind the report to the complete three-seed DAP-seq cohort and its resampling units."""
    expected = {(split, seed, arm) for split in partner_reporting.GROUPING
                for seed in partner_reporting.TRAINING_SEEDS for arm in pair_study.PANEL}
    if frame.name != TABLE or frame.kind != "binding" or set(records) != expected:
        raise ValueError("The paired report requires all 54 Newton DAP-seq fits.")
    run_hashes = {entry["fit"]["producer"].get("partner_execution", {}).get("run_inputs_sha256")
                  for entry in records.values()}
    if len(run_hashes) != 1 or None in run_hashes:
        raise ValueError("The fits must come from one recorded Newton run.")
    return {
        "schema": SCHEMA,
        "metric": "test_auroc",
        "training_seeds": list(partner_reporting.TRAINING_SEEDS),
        "draws": partner_reporting.DRAWS,
        "bootstrap_seed": partner_reporting.BOOTSTRAP_SEED,
        "run_inputs_sha256": next(iter(run_hashes)),
        "table": pair_study.table_record(frame),
        "splits": {name: pair_study.split_record(splits[name]) for name in partner_reporting.GROUPING},
        "grouping": {name: list(sides) for name, sides in partner_reporting.GROUPING.items()},
        "groups_sha256": {side: partner_reporting._digest(frame.groups(side).tolist())
                          for side in pair_tasks.SIDES},
        "contrasts": [list(contrast) for contrast in partner_reporting.CONTRASTS],
        "fit_sha256": {f"{TABLE}/held_out_{split}/{arm}__seed{seed}.json": records[split, seed, arm]["sha256"]
                       for split, seed, arm in sorted(expected)},
    }


def write_or_verify(root, recipe_path, table_dir):
    """Write the saved report once, or verify the one already there.

    Returns the report path, its number of paired contrasts, and whether this call wrote it.
    """
    root, recipe_path = Path(root), Path(recipe_path)
    recipe = json.loads(recipe_path.read_bytes())
    frame = pair_sources.read_pair_dataset(table_dir)
    splits = {side: pair_tasks.disjoint_split(frame, held_out=side, seed=recipe["split_seed"])
              for side in partner_reporting.GROUPING}
    records, issues = partner_reporting.read_fits(
        root, "newton", frame, splits, partner_reporting.TRAINING_SEEDS, recipe_path,
    )
    if issues:
        raise ValueError(f"Incomplete saved fits: {issues}")
    identity = report_identity(records, frame, splits)
    path = root / "reports" / REPORT_NAME

    if path.is_file():
        report = json.loads(path.read_bytes())
        analysis = report.get("analysis")
        if (report.get("identity") != identity or analysis is None
                or report.get("analysis_sha256") != partner_reporting._digest(analysis)):
            raise ValueError(f"The saved paired report is incompatible: {path}")
        return path, len(analysis["contrasts"]), False

    for entry in records.values():
        if hashlib.sha256(entry["path"].read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"The saved fit changed after reading: {entry['path']}")
    analysis = partner_reporting.calculate(records, frame, splits)
    producer = run_identity.producer_record(device="cpu", repository=REPO,
                                            packages=("numpy", "pandas", "scipy"))
    sources = (Path(__file__), Path(partner_reporting.__file__), Path(pair_tasks.__file__),
               Path(train.__file__), Path(pair_study.__file__))
    producer["source_sha256"] = {source.name: hashlib.sha256(source.read_bytes()).hexdigest()
                                 for source in sources}
    report = {"identity": identity, "analysis": analysis,
              "analysis_sha256": partner_reporting._digest(analysis),
              "created_utc": datetime.now(timezone.utc).isoformat(), "producer": producer}
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: a report that already exists is never replaced.
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return path, len(analysis["contrasts"]), True


def main():
    stage = REPO / "Code" / "stage4"
    path, contrasts, written = write_or_verify(
        stage / "results" / "newton_pair_tables",
        REPO / "execution" / "arcc" / "pair_tables" / "input-identity.json",
        stage / "data" / "pairs" / TABLE,
    )
    print(f"{'Saved' if written else 'Verified'} {contrasts} paired contrasts: {path}")


if __name__ == "__main__":
    main()
