"""Synthetic checks for the Newton residual gate release decision."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from execution.arcc.fusion_variants import verify_gate_pilot as pilot


class GatePilotTests(unittest.TestCase):
    def test_budget(self):
        pilot.check_runtime([1500] * 6)
        for elapsed in ([1501] * 6, [1] * 5, [1] * 5 + [5401], [1] * 5 + [0]):
            with self.assertRaises(ValueError):
                pilot.check_runtime(elapsed)

    def test_accounting(self):
        with patch.object(pilot.subprocess, "check_output") as read:
            read.return_value = "123|COMPLETED|0:0|110\n"
            self.assertEqual(pilot.accounting(["123"]), {"123": 110})
            for text in ("", "123|FAILED|1:0|110", "123|COMPLETED|1:0|110"):
                read.return_value = text
                with self.assertRaises(ValueError):
                    pilot.accounting(["123"])

    def test_integrity_without_performance_selection(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit.json"
            weights = path.with_suffix(".weights.pt")
            weights.write_bytes(b"test")
            labels = {"val": [0, 2], "test": [2, 1]}
            data = dict(epochs=1, config=dict(max_epochs=2), best_epoch=0, seconds=10,
                        history=[dict(epoch=0, train_loss=1., val_score=.5)], val_score=.5,
                        validation=dict(truth=[0, 2], prediction=[1, 2], peak_fit_gpu_bytes_this_session=1000),
                        test_score=0., test_truth=[2, 1], test_prediction=[1, 2],
                        model_artifact=dict(file=weights.name, size_bytes=4, sha256=pilot.digest(weights)))
            pilot.check_output(path, data, labels, 12)
            for change in (dict(test_prediction=[1]), dict(test_score=.5), dict(test_truth=[1, 2]),
                           dict(seconds=float("nan")), dict(best_epoch=1), dict(test_prediction=[3, 2]),
                           dict(validation=dict(data["validation"], peak_fit_gpu_bytes_this_session=80*1024**3))):
                with self.assertRaises(ValueError):
                    pilot.check_output(path, {**data, **change}, labels, 12)
            weights.write_bytes(b"edit")
            with self.assertRaises(ValueError):
                pilot.check_output(path, data, labels, 12)
