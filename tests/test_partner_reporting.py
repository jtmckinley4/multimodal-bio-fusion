"""Check RPI2241 interval rules on invented scores without opening saved fits."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from shared_code.fusion import pair_study, pair_tasks, partner_reporting


class PartnerReportingTests(unittest.TestCase):
    def setUp(self):
        self.truth = np.array([0, 1, 0, 1])
        constant = np.zeros(4)
        self.predictions = {arm: [constant] * 3 for arm in pair_study.PANEL}
        self.predictions["concat"] = [self.truth, 1 - self.truth, [.1, .4, .2, .15]]
        self.seed_scores = {
            arm: np.array([pair_tasks.auroc(self.truth, scores) for scores in predictions])
            for arm, predictions in self.predictions.items()
        }

    def concat_interval(self, groups):
        with patch.object(partner_reporting, "DRAWS", 32):
            rows = partner_reporting._paired_rows(
                self.truth, self.predictions, self.seed_scores, np.array(groups),
            )
        return next(row for row in rows if row["comparison"] == "concat_vs_left_only")

    def test_observed_gap_averages_seed_scores(self):
        row = self.concat_interval(["first", "first", "second", "second"])
        self.assertEqual(row["valid_draws"], 32)
        self.assertEqual(row["seed_differences"], [0.5, -0.5, 0.25])
        self.assertAlmostEqual(row["difference"], 1 / 12)
        self.assertLessEqual(row["ci_low"], row["ci_high"])

    def test_undefined_auc_draws_withhold_interval(self):
        row = self.concat_interval(["negative", "positive", "negative", "positive"])
        self.assertLess(0, row["valid_draws"])
        self.assertLess(row["valid_draws"], 32)
        self.assertAlmostEqual(row["difference"], 1 / 12)
        for field in ("ci_low", "ci_high", "first_wins"):
            self.assertIsNone(row[field])
