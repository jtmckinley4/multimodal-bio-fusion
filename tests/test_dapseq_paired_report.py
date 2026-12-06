"""Check the DAP-seq paired report script with invented pairs, fits, and comparisons."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))

from shared_code.fusion import pair_study, pair_tasks, partner_reporting

_SPEC = importlib.util.spec_from_file_location(
    "dapseq_paired_report", ROOT / "Code" / "stage4" / "dapseq_paired_report.py",
)
dapseq_paired_report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dapseq_paired_report)

COHORT = [(split, seed, arm) for split in partner_reporting.GROUPING
          for seed in partner_reporting.TRAINING_SEEDS for arm in pair_study.PANEL]


def invented_table(name="dapseq", families=("family-1", "family-2")):
    """Four pairs of a DNA window (left) with a transcription factor (right), and three splits."""
    pairs = pd.DataFrame(
        [("window-1", "factor-a", 1, "measured_positive"),
         ("window-2", "factor-a", 0, "artificial_sampled"),
         ("window-3", "factor-b", 1, "measured_positive"),
         ("window-4", "factor-b", 0, "artificial_sampled")],
        columns=("left", "right", "label", "provenance"),
    )
    frame = pair_tasks.PairFrame(
        name, pairs,
        {"window-1": "ACGT", "window-2": "ACGA", "window-3": "TTGA", "window-4": "GGCA"},
        {"factor-a": "MKL", "factor-b": "MRV"},
        left_groups={"window-1": "chr1:0", "window-2": "chr1:0",
                     "window-3": "chr2:0", "window-4": "chr2:10000"},
        right_groups={"factor-a": families[0], "factor-b": families[1]},
        left_modality="dna", right_modality="protein",
    )
    splits = {
        held_out: {"held_out": held_out, "seed": 42, "ratios": (0.7, 0.15, 0.15), "dropped": 0,
                   "indices": {part: np.array([row]) for row, part in enumerate(pair_tasks.SPLITS)}}
        for held_out in partner_reporting.GROUPING
    }
    return frame, splits


def invented_fits(folder=None, run="run-a"):
    """One record per split, training seed, and model; with ``folder``, each has a file behind it."""
    records = {}
    for split, seed, arm in COHORT:
        entry = {"fit": {"producer": {"partner_execution": {"run_inputs_sha256": run}}},
                 "sha256": f"{split}-{seed}-{arm}"}
        if folder is not None:
            entry["path"] = Path(folder) / f"{split}-{arm}__seed{seed}.json"
            entry["path"].write_text(json.dumps({"fit": [split, seed, arm]}), encoding="utf-8")
            entry["sha256"] = hashlib.sha256(entry["path"].read_bytes()).hexdigest()
        records[split, seed, arm] = entry
    return records


class DapseqReportIdentityTests(unittest.TestCase):
    def test_identity_binds_the_table_the_54_fits_and_the_resampling_units(self):
        frame, splits = invented_table()
        identity = dapseq_paired_report.report_identity(invented_fits(), frame, splits)

        self.assertEqual(identity["schema"], "dapseq-paired-auroc.v1")
        self.assertEqual(identity["table"]["name"], "dapseq")
        self.assertEqual(identity["table"]["modalities"], {"left": "dna", "right": "protein"})
        self.assertEqual(len(identity["fit_sha256"]), 54)
        self.assertIn("dapseq/held_out_right/interleaved_mamba__seed2.json", identity["fit_sha256"])
        # Both partners held out keeps one interval per side, with the protein groups first.
        self.assertEqual(identity["grouping"]["both"], ["right", "left"])
        self.assertEqual(identity["contrasts"],
                         [list(contrast) for contrast in partner_reporting.CONTRASTS])

        # Moving a transcription factor to another family changes the units that are resampled.
        regrouped, _ = invented_table(families=("family-1", "family-1"))
        other = dapseq_paired_report.report_identity(invented_fits(), regrouped, splits)
        self.assertNotEqual(identity["groups_sha256"]["right"], other["groups_sha256"]["right"])
        self.assertEqual(identity["groups_sha256"]["left"], other["groups_sha256"]["left"])

    def test_identity_refuses_another_table_a_missing_fit_and_mixed_runs(self):
        frame, splits = invented_table()
        other_table, _ = invented_table(name="rpi2241")
        one_missing = invented_fits()
        del one_missing["right", 2, "interleaved_mamba"]
        two_runs = invented_fits()
        two_runs["left", 0, "concat"]["fit"]["producer"]["partner_execution"]["run_inputs_sha256"] = "run-b"
        no_run = invented_fits()
        no_run["left", 0, "concat"]["fit"]["producer"] = {}

        for label, records, table in (
            ("another pair table", invented_fits(), other_table),
            ("a missing fit", one_missing, frame),
            ("fits from two recorded runs", two_runs, frame),
            ("a fit with no recorded run", no_run, frame),
        ):
            with self.subTest(label), self.assertRaises(ValueError):
                dapseq_paired_report.report_identity(records, table, splits)


class DapseqSavedReportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "newton_pair_tables"
        (self.root / "dapseq").mkdir(parents=True)
        self.recipe = Path(temporary.name) / "input-identity.json"
        self.recipe.write_text(json.dumps({"split_seed": 42}), encoding="utf-8")
        self.frame, self.splits = invented_table()
        self.records = invented_fits(self.root / "dapseq")
        self.analysis = {"scores": [], "contrasts": [
            {"comparison": "concat_vs_left_only", "difference": 0.25, "groups": 2},
        ]}
        self.report_path = self.root / "reports" / "dapseq-paired-auroc-v1.json"

    def run_script(self, records=None, issues=()):
        """Run the script's body on the invented table; returns its result and the calculation mock."""
        module = dapseq_paired_report
        with patch.object(module.pair_sources, "read_pair_dataset", return_value=self.frame), \
                patch.object(module.pair_tasks, "disjoint_split",
                             side_effect=lambda frame, held_out, seed: self.splits[held_out]), \
                patch.object(module.partner_reporting, "read_fits",
                             return_value=(self.records if records is None else records, list(issues))), \
                patch.object(module.partner_reporting, "calculate",
                             return_value=self.analysis) as calculate, \
                patch.object(module.run_identity, "producer_record",
                             return_value={"host": "invented"}):
            return module.write_or_verify(self.root, self.recipe, self.root / "table"), calculate

    def test_saved_report_is_written_once_then_verified_and_never_replaced(self):
        (path, contrasts, written), calculate = self.run_script()
        self.assertEqual((path, contrasts, written), (self.report_path, 1, True))
        calculate.assert_called_once()
        first_bytes = path.read_bytes()
        report = json.loads(first_bytes)
        self.assertEqual(report["identity"]["schema"], "dapseq-paired-auroc.v1")
        self.assertEqual(report["analysis"], self.analysis)
        self.assertEqual(report["analysis_sha256"], partner_reporting._digest(self.analysis))

        # A second run reads the saved report, checks it against the fits, and calculates nothing.
        (path, contrasts, written), calculate = self.run_script()
        self.assertEqual((contrasts, written), (1, False))
        calculate.assert_not_called()
        self.assertEqual(path.read_bytes(), first_bytes)

        # Fits that differ from the ones the report was made from are refused, not reported over.
        changed = dict(self.records)
        changed["left", 0, "concat"] = {**changed["left", 0, "concat"], "sha256": "another fit"}
        with self.assertRaises(ValueError):
            self.run_script(records=changed)
        self.assertEqual(path.read_bytes(), first_bytes)

    def test_a_saved_report_whose_analysis_was_edited_is_refused(self):
        (path, _, _), _ = self.run_script()
        report = json.loads(path.read_bytes())
        report["analysis"]["contrasts"][0]["difference"] = 0.5
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_script()

    def test_incomplete_or_changed_fits_write_no_report(self):
        with self.assertRaises(ValueError):
            self.run_script(issues=["dapseq/held_out_left/concat__seed1.json is missing"])
        self.assertFalse(self.report_path.exists())

        # A fit file that changed after it was read no longer matches its recorded checksum.
        self.records["both", 1, "bilinear"]["path"].write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_script()
        self.assertFalse(self.report_path.exists())


if __name__ == "__main__":
    unittest.main()
