"""Check RPI2241 reporting with invented inputs, labels, and scores."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from shared_code.fusion import (entity_embeddings, pair_study, pair_tasks,
                                pair_training, partner_reporting)


class PartnerSavedContextTests(unittest.TestCase):
    def test_historical_and_laptop_read_the_same_context_without_a_newton_manifest(self):
        pairs = pd.DataFrame(
            [("a", "x", 1, "measured_positive"),
             ("b", "y", 0, "artificial_sampled"),
             ("c", "z", 1, "measured_positive")],
            columns=("left", "right", "label", "provenance"),
        )
        frame = pair_tasks.PairFrame(
            "rpi2241", pairs, {"a": "AAC", "b": "AGC", "c": "GGU"},
            {"x": "GGA", "y": "AAA", "z": "LML"},
        )
        split = {
            "held_out": "both", "seed": 42, "ratios": (0.7, 0.15, 0.15), "dropped": 0,
            "indices": {name: np.array([index]) for index, name in enumerate(pair_tasks.SPLITS)},
        }
        caches = {}
        for side in pair_tasks.SIDES:
            encoder = entity_embeddings.encoder_for(frame.modality(side))
            names, inputs = entity_embeddings.inputs_for(encoder, frame.sequences(side))
            caches[side] = {"encoder": encoder.key,
                            "input_sha256": entity_embeddings.identity_fingerprint(names, inputs)}
        config = pair_training.PairConfig(seed=0, microbatch=8)
        recipe = {
            "table": pair_study.table_record(frame),
            "recorded_splits": {"both": pair_study.split_record(split)},
            "config": config.as_record(),
            "caches": caches,
        }

        with TemporaryDirectory() as temporary:
            for result_set in ("historical", "laptop"):
                with self.subTest(result_set=result_set):
                    context = partner_reporting.saved_pair_context(
                        Path(temporary), result_set, frame, {"both": split}, recipe,
                    )
                    self.assertEqual(context, (config, caches, None))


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
