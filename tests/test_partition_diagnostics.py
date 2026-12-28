"""Synthetic saved records only. No transcript extraction, fitting or scoring of research data."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from stage4 import partition_diagnostics as diag  # noqa: E402


def fixture(seed, sizes=(2, 4)):
    routes = [
        ["R", 1, sizes[0], [], 0, 0, sizes[0] * 2],
        ["R", 1, sizes[1], [["P", 0]], sizes[1] * 2, 4, sizes[1] * 2],
        ["P", 2, 2, [], 0, 0, 12],
    ]
    return dict(
        identity=dict(task="regression", case="rnahl-human", inputs={"source": "abc"},
                      widths={"R": 4, "P": 2}, settings={"seed": seed}),
        split="val", best_epoch=0, training_counts={"R": {"P": 3}, "P": {"NULL": 3}},
        history=[dict(training_seconds=t, candidate_token_pairs=72, peak_allocated=None) for t in (2, 4)],
        evaluation_seconds=1,
        result=dict(rows=[3, 5, 7], groups=["a", "b", "c"], truth=[1, 2, 3],
                    score=1., predictions=[1, 2, 3], forced_null=[3, 2, 1],
                    forced_null_score=-1., routes=[routes] * 3),
    )


class TestPartitions(unittest.TestCase):
    def test_shuffled_edges(self):
        layout = SimpleNamespace(sequence_length=6, cds_start=2, cds_end=5)
        counts = diag.cut_stats([3, 2, 1], [2, 3, 1], layout)
        self.assertEqual((counts["cuts"], counts["moved"], counts["unchanged"]), (2, 1, 0))
        self.assertEqual((counts["start_preserved"], counts["end_preserved"]), (0, 1))
        self.assertEqual(diag.cut_stats([6], [6])["unchanged"], 1)
        with self.assertRaises(ValueError):
            diag.cut_stats([1, 5], [2, 4])

    def test_region_overlap_and_identity(self):
        layout = SimpleNamespace(sequence_length=6, cds_start=1, cds_end=4)
        fit = fixture(0)
        cohort = SimpleNamespace(identity={"sha256": "abc"}, groups=list("___a_b_c"), layouts=[layout]*8)
        with patch.object(diag.transcripts, "prepare", return_value=(cohort, {"val": [3, 5, 7]}, None)):
            layouts = diag.matched_layouts(fit, ".")
            cohort.identity["sha256"] = "other"
            with self.assertRaises(ValueError):
                diag.matched_layouts(fit, ".")
        rows = list(diag.region_rates(fit, layouts))
        self.assertEqual([r["Nucleotides"] for r in rows], [3, 9, 6])
        np.testing.assert_allclose([r["NULL rate"] for r in rows], [1, 1/3, 0])
        layout.sequence_length = 7
        with self.assertRaises(ValueError):
            list(diag.region_rates(fit, layouts))

    def test_cost_agreement_and_forced_null(self):
        fits = [fixture(i) for i in range(3)]
        routes, costs, scores, agreement = diag.summarize(fits)
        self.assertEqual(len(agreement), 3)
        self.assertEqual(agreement[0]["Active agreement"], 1)
        self.assertEqual(routes[0]["Accepted RMS"], 1)
        self.assertEqual(routes[0]["Dense pairs"], 72)
        self.assertEqual(routes[0]["Selected pairs"], 24)
        self.assertAlmostEqual(routes[0]["Reduction (%)"], 100 * 2/3)
        self.assertIsNone(costs[0]["Peak GPU GiB"])
        self.assertEqual((costs[0]["Training pairs"], costs[0]["s/epoch"]), (144, 3))
        self.assertEqual(scores[0]["D minus forced NULL"], 2)
        fits[0]["result"]["forced_null_score"] = 0
        with self.assertRaises(ValueError):
            diag.summarize(fits)

    def test_all_declined(self):
        fits = [fixture(i) for i in range(3)]
        for fit in fits:
            del fit["result"]["forced_null"]
            fit["result"]["routes"][0][1][3:6] = [[], 0, 0]
        routes, _, scores, agreement = diag.summarize(fits)
        self.assertIsNone(agreement[0]["Active agreement"])
        self.assertIsNone(routes[0]["Accepted RMS"])
        self.assertIsNone(scores[0]["D minus forced NULL"])
