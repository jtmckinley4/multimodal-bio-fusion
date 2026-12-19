"""Compare the unchanged pair scorer with the opt-in KIBA execution path."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from test_pair_training import PT, PTR, config, matched_task


class KibaExecutionTests(unittest.TestCase):
    def setUp(self):
        self.frame, self.embeddings = matched_task(16, 12)
        self.frame.kind = "affinity"
        self.split = PT.disjoint_split(self.frame, held_out="left", seed=11)
        self.config = config(max_epochs=3, batch_size=12, microbatch=5)
        self.kw = dict(d_model=8, d_state=3, hidden=8, chunk=4, layers=2)

    def fit(self, **options):
        return PTR.fit("interleaved_mamba", self.frame, self.split, self.embeddings,
                       self.config, model_kwargs=self.kw, log=None, **options)

    def test_token_order_predictions_and_gradients(self):
        torch.manual_seed(42)
        left, right = torch.randn(3, 7, 5), torch.randn(3, 4, 6)
        lm, rm = torch.rand(3, 7) > .3, torch.rand(3, 4) > .4
        lm[:, 0] = rm[:, 0] = True
        for order in ("left_right", "right_left"):
            model = PTR.build("interleaved_mamba", {"left": 5, "right": 6},
                              order=order, **self.kw)
            def run(fast):
                torch.manual_seed(23)
                model.zero_grad()
                model.fast_scan, model.checkpoint_scan = fast, not fast
                joined, mask = model.join(left, right, lm, rm)
                pred, _ = model(left, right, lm, rm)
                pred.square().sum().backward()
                return [joined, mask, pred, *(p.grad for p in model.parameters())]
            torch.testing.assert_close(run(False), run(True), atol=0, rtol=0)

    def test_resumed_training_matches_reference(self):
        reference = self.fit()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "epoch.pt"
            save = PTR._save_epoch
            def interrupt(file, record):
                save(file, record)
                raise InterruptedError
            with patch.object(PTR, "_save_epoch", interrupt), self.assertRaises(InterruptedError):
                self.fit(fast_mamba=True, recovery=(path, "same"))
            with self.assertRaisesRegex(ValueError, "Different fit"):
                self.fit(fast_mamba=True, recovery=(path, "other"))
            resumed = self.fit(fast_mamba=True, recovery=(path, "same"))
            torch.testing.assert_close(reference.pop("model").state_dict(),
                                       resumed.pop("model").state_dict(), atol=0, rtol=0)
            self.assertEqual(reference, resumed)
