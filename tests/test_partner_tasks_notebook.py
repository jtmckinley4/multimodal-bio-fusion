"""Check Partner Tasks display cells with invented fit scores and reports."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from IPython.display import Markdown
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))
from shared_code.fusion import paired_figures, pair_study, pair_tasks, partner_reporting


class PartnerTasksNotebookTests(unittest.TestCase):
    def setUp(self):
        notebook = json.loads((ROOT / "Code/stage4/partner_tasks.ipynb").read_text(encoding="utf-8"))
        self.cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]
                      if cell["cell_type"] == "code"}
        self.splits = {
            "both": {"indices": {"test": np.array([0, 1])}},
            "left": {"indices": {"test": np.array([0])}},
            "right": {"indices": {"test": np.array([1])}},
        }

    def display_saved_results(self, benchmark, held_out, *, missing_fit=None, reported_contrasts=None):
        pairs = pd.DataFrame({"left": ["left_a", "left_b"], "right": ["right_a", "right_b"],
                              "label": [1, 0]})
        modalities = {"left": "rna" if benchmark == "rpi2241" else "dna", "right": "protein"}
        frame = SimpleNamespace(kind="binding", pairs=pairs, modality=modalities.__getitem__)
        records, report_scores = {}, []
        split_scores = {"both": 0.50, "left": 0.60, "right": 0.70}
        for holdout, base_score in split_scores.items():
            for index, arm in reversed(list(enumerate(pair_study.PANEL))):
                scores = [base_score + index * 0.01 + seed * 0.02 for seed in (0, 1, 2)]
                report_scores.append({"held_out": holdout, "arm": arm, "seed_auroc": scores,
                                      "mean_auroc": np.mean(scores)})
                for seed, score in enumerate(scores):
                    fit_key = (holdout, seed, arm)
                    if fit_key != missing_fit:
                        records[fit_key] = {"fit": {
                            "result": {"arm": arm, "best_epoch": 2, "selection_metric": "auprc",
                                       "test": {"auroc": score, "auprc": score - 0.1}},
                            "controls": {"degree": {"auroc": 0.50}},
                        }}
        report = {
            "scores": report_scores,
            "contrasts": [
                {"held_out": holdout, "grouped_by": grouping, "arm": "bilinear",
                 "reference": "concat", "difference": 0.01, "ci_low": -0.02, "ci_high": 0.04,
                 "seed_sd": 0.0, "seed_differences": [0.01, 0.01, 0.01]}
                for holdout, grouping in (("both", "protein"), ("left", "rna"), ("right", "protein"))
            ],
        }
        if reported_contrasts is not None:
            report["contrasts"] = reported_contrasts
        issues = []
        if missing_fit is not None:
            holdout, seed, arm = missing_fit
            issues.append({"held_out": holdout, "seed": seed, "arm": arm, "issue": "missing"})

        reader = SimpleNamespace(
            read_fits=Mock(return_value=(records, issues)),
            score_rows=partner_reporting.score_rows,
            read_report=Mock(return_value=report) if benchmark == "rpi2241"
            else Mock(side_effect=AssertionError("RPI2241 report requested for a different benchmark")),
            REPORT_NAME=partner_reporting.REPORT_NAME,
            TRAINING_SEEDS=partner_reporting.TRAINING_SEEDS,
            GROUPING=partner_reporting.GROUPING,
            CONTRASTS=partner_reporting.CONTRASTS,
        )
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        data_root = root / "pairs"
        (data_root / benchmark).mkdir(parents=True)
        (data_root / benchmark / "dataset.json").touch()
        figures = []

        def capture_figure():
            figure = plt.gcf()
            figures.append(figure)
            self.addCleanup(plt.close, figure)

        plotting = Mock(wraps=plt)
        plotting.show.side_effect = capture_figure
        scope = {
            "TABLE": benchmark, "HELD_OUT": held_out, "RESULT_SET": "newton",
            "READ_SAVED_RESULTS": True, "RUN_TABLE_AUDIT": False, "RUN_EXTRACTION": False,
            "RUN_TRAINING": False, "RUN_CPU_COMPLETION": False, "RUN_ANALYSIS": False,
            "DATA_ROOT": data_root, "CODE_DIR": root / "Code",
            "SPLIT_SEED": 42, "NEWTON_RPI2241_ROOT": root / "rpi",
            "NEWTON_PAIR_TABLES_ROOT": root / "other", "RPI2241_RECIPE": "rpi-recipe",
            "PAIR_TABLES_RECIPE": "other-recipe", "display": Mock(), "Markdown": Markdown,
            "np": np, "pd": pd, "plt": plotting, "paired_figures": paired_figures,
            "pair_tasks": SimpleNamespace(
                HELD_OUT=pair_tasks.HELD_OUT, SIDES=pair_tasks.SIDES,
                disjoint_split=lambda frame, held_out, seed: self.splits[held_out],
            ),
            "pair_sources": SimpleNamespace(read_pair_dataset=Mock(return_value=frame)),
            "partner_reporting": reader,
        }
        displayed = {}
        with redirect_stdout(StringIO()):
            for cell in (
                "ff722476",  # Settings validation and result-set selection
                "partner-recorded-pair", "1c331985", "partner-test-scores-by-seed",
                "partner-three-seed-overview", "partner-raw-auroc-figure", "partner-raw-auroc-reading",
                "partner-dual-intervals-figure", "partner-evidence-interpretation", "partner-paired-lookup",
            ):
                scope["display"].reset_mock()
                exec(compile(self.cells[cell], f"partner_tasks:{cell}", "exec"), scope)
                displayed[cell] = [call.args[0] for call in scope["display"].call_args_list]

        recipe = "rpi-recipe" if benchmark == "rpi2241" else "other-recipe"
        reader.read_fits.assert_called_once_with(scope["RESULTS_ROOT"], "newton", frame,
                                                 self.splits, (0, 1, 2), recipe)
        return scope, reader, displayed, figures

    def test_rpi2241_reads_its_paired_report_and_filters_the_lookup_by_holdout(self):
        scope, reader, displayed, figures = self.display_saved_results("rpi2241", "right")
        records, frame, splits = scope["fit_records"], scope["frame"], scope["splits"]
        reader.read_report.assert_called_once_with(
            scope["NEWTON_RPI2241_ROOT"] / "reports" / partner_reporting.REPORT_NAME,
            records, frame, splits,
        )
        overview, = displayed["partner-three-seed-overview"]
        self.assertEqual(overview.index.tolist(), ["Both partners", "RNA", "Protein"])
        self.assertAlmostEqual(overview.loc["Protein", "RNA only"], 0.72)
        individual, = displayed["partner-test-scores-by-seed"]
        self.assertAlmostEqual(individual.loc[(1, "RNA only"), "Test AUROC"], 0.72)
        lookup, = displayed["partner-paired-lookup"]
        self.assertEqual(len(lookup), 1)
        self.assertEqual(lookup.loc[:, ["Predictor", "Reference", "Resampled groups"]].iloc[0].tolist(),
                         ["Bilinear", "Pooled concatenation", "Protein"])
        self.assertEqual(len(figures), 2)
        self.assertIn("RPI2241", figures[1].get_suptitle())

    def test_rpi2241_findings_follow_reported_bounds_and_keep_groupings_separate(self):
        report_row = {
            "held_out": "both", "grouped_by": "protein", "arm": "bilinear", "reference": "concat",
            "seed_sd": 0.0,
        }
        for difference, low, high, direction, above, below in (
            (0.031, 0.02, 0.04, "above zero", 1, 0),
            (-0.031, -0.04, -0.02, "below zero", 0, 1),
        ):
            with self.subTest(direction=direction):
                paired_row = {
                    **report_row, "difference": difference, "ci_low": low, "ci_high": high,
                    "seed_differences": [difference] * 3,
                }
                _, _, displayed, figures = self.display_saved_results(
                    "rpi2241", "both", reported_contrasts=[
                        paired_row,
                        {**paired_row, "grouped_by": "rna", "ci_low": -0.05, "ci_high": 0.05},
                        {**paired_row, "arm": "cross_attention", "ci_low": None, "ci_high": None},
                        {**paired_row, "held_out": "left", "grouped_by": "rna",
                         "ci_low": -0.05, "ci_high": 0.05},
                    ],
                )
                interpretation, = displayed["partner-evidence-interpretation"]
                both_held_out, one_partner_held_out = interpretation.data.split("**RNA held out**")
                protein_summary, rna_summary = both_held_out.split("- **RNA groups resampled.**")
                self.assertIn(f"Pooled concatenation reference (1 {direction}, 2 unavailable)", protein_summary)
                self.assertIn(f"Plotted mean difference {difference:+.3f} AUROC", protein_summary)
                self.assertIn("Pooled concatenation reference (1 include zero, 2 unavailable)", rna_summary)
                self.assertIn("Pooled concatenation reference (1 include zero, 2 unavailable)", one_partner_held_out)
                self.assertIn("all 4 contrast rows", interpretation.data)
                self.assertIn(f"Interval counts: {above} above zero, 0 include zero, {below} below zero",
                              [text.get_text() for text in figures[1].texts])
                lookup, = displayed["partner-paired-lookup"]
                protein_lookup = lookup.loc[
                    (lookup["Resampled groups"] == "Protein") & (lookup["Predictor"] == "Bilinear")
                ]
                self.assertEqual(protein_lookup["Test score difference"].tolist(), [difference])

    def test_dapseq_uses_selected_holdout_and_withholds_incomplete_mean(self):
        for holdout, means, missing in (("both", (0.52, 0.42), None),
                                        ("left", (0.62, 0.52), ("left", 2, "concat"))):
            with self.subTest(holdout=holdout):
                scope, reader, displayed, figures = self.display_saved_results(
                    "dapseq", holdout, missing_fit=missing,
                )
                reader.read_report.assert_not_called()
                self.assertEqual(scope["RESULTS_ROOT"], scope["NEWTON_PAIR_TABLES_ROOT"])
                self.assertEqual(displayed["partner-paired-lookup"], [])
                table, = displayed["partner-three-seed-overview"]
                self.assertEqual(table.columns.tolist(), ["Test AUROC", "Test AUPRC"])
                np.testing.assert_allclose(table.loc["DNA only"], means)
                figure, = figures
                self.assertIn("DAP-seq", figure.get_suptitle())
                holdout_label = "Both partners held out" if holdout == "both" else "DNA held out"
                self.assertIn(holdout_label, figure.get_suptitle())
                self.assertEqual([axis.get_xlabel() for axis in figure.axes], table.columns.tolist())
                predictors = [label.get_text() for label in figure.axes[0].get_yticklabels()]
                for axis, expected in zip(figure.axes, means):
                    plotted = next(points for points in axis.collections if points.get_label() == "Three-seed mean")
                    self.assertAlmostEqual(plotted.get_offsets()[0, 0], expected)
                    if missing:
                        row = predictors.index("Pooled concatenation")
                        self.assertTrue(np.ma.is_masked(plotted.get_offsets()[row, 0]))
                if missing:
                    self.assertNotIn("Pooled concatenation", table.index)
                    individual, = displayed["partner-test-scores-by-seed"]
                    self.assertIn((1, "Pooled concatenation"), individual.index)
                    self.assertNotIn((2, "Pooled concatenation"), individual.index)
                    findings = [output.data for output in displayed["partner-raw-auroc-reading"]]
                    self.assertTrue(any("needs a defined score for every training seed" in text
                                        for text in findings))
                    self.assertFalse(any("highest means" in text for text in findings))


if __name__ == "__main__":
    unittest.main()
