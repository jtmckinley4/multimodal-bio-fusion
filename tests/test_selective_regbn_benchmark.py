"""Exercise the bounded Newton timing loop on tiny CPU fixtures only."""

import unittest
from unittest.mock import patch

from test_selective_correction import fixture, training
from execution.arcc.selective_correction import benchmark_regbn as bench


class BenchmarkTests(unittest.TestCase):
    def test_training_partition_only(self):
        for task, arm in (("classification", "R2"), ("regression", "R3")):
            data = fixture()
            row = data.row
            data.task = task
            data.outputs = 3 if task == "classification" else 1
            data.indices = {"train": list(range(24)), "val": [24], "test": [25]}
            data.labels = [i % 3 for i in range(26)]

            def training_row(i):
                self.assertIn(i, data.indices["train"])
                return row(i % 12)

            data.row = training_row
            cfg = training.Settings("R", 0, 1, 1, 3e-5, batch=2, mina_regbn=True,
                                    grid={"R": 8, "P": 8, "D": 8})
            trial = training.Trial(data, cfg, "cpu")
            log = []
            with patch.object(trial, "fit", side_effect=AssertionError), \
                 patch.object(trial, "evaluate", side_effect=AssertionError), \
                 patch.object(bench.torch, "save", side_effect=AssertionError):
                bench.benchmark(trial, arm, lambda phase, record: log.append((phase, record)))
            self.assertEqual([phase for phase, _ in log],
                             ["build"] + ["batch"] * 12 + ["inference", "host_copy", "summary"])
            self.assertEqual(log[-1][1]["batches_measured"], 12)
            self.assertEqual(set(log[1][1]["active_rows_after"]), {"D", "P"})
            for _, record in log[1:13]:
                self.assertEqual(set(record["penalty_checks"]), {"D", "P"})
                for check in record["penalty_checks"].values():
                    self.assertIn("reference_penalty", check)
                    self.assertIn("status", check)
            self.assertGreater(log[-2][1]["size_gib"], 0)

    def test_refuse_small_cohort_or_legacy_solver(self):
        for flattened in (False, True):
            cfg = training.Settings("R", 0, 1, 1, 3e-5, mina_regbn=flattened,
                                    grid={"R": 8, "P": 8, "D": 8})
            with self.assertRaises(ValueError):
                bench.benchmark(training.Trial(fixture(), cfg, "cpu"), "R2", print)
