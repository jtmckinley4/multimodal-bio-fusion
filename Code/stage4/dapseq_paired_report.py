"""Verify or build the paired test AUROC report from saved DAP-seq fits.

The report uses the shared Partner Tasks calculation. It resamples genomic bins
for DNA or transcription-factor families for protein and keeps training seeds fixed.

    python Code/stage4/dapseq_paired_report.py
"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "Code"))

from shared_code.fusion import partner_reporting  # noqa: E402

TABLE = "dapseq"
SCHEMA = "dapseq-paired-auroc.v1"
REPORT_NAME = "dapseq-paired-auroc-v1.json"


def report_identity(records, frame, splits):
    """Bind the DAP-seq report to the selected fits and resampling units."""
    return partner_reporting.report_identity(records, frame, splits, table=TABLE)


def write_or_verify(root, recipe_path, table_dir):
    """Return the report path, contrast count, and whether a report was written."""
    return partner_reporting.write_or_verify(
        root, recipe_path, table_dir, REPO, table=TABLE, entrypoint=Path(__file__),
    )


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
