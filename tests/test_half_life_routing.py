"""No fits. Check the routing math, fold boundaries and saved-only controls."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from shared_code.fusion import half_life_routing as h


class RoutingTests(unittest.TestCase):
    def test_partitions(self):
        g = np.repeat(np.arange(40), 2)
        p = dict(cohort=dict(groups=g.tolist()), sha256="parent",
                 positions=dict(train=list(range(60)), val=list(range(60, 70)), test=list(range(70, 80))))
        result = h.partitions(p)
        self.assertEqual(result, h.partitions(p))
        self.assertEqual(sorted(i for k, v in result.items() if k != "validation"
                                for i in v["positions"]["test"]), list(range(60)))
        for split in result.values():
            parts = [set(g[v]) for v in split["positions"].values()]
            self.assertEqual(sum(map(len, parts)), len(set.union(*parts)))
            self.assertFalse(set.union(*parts) & set(g[70:]))
        p["cohort"]["groups"][61] = 0
        with self.assertRaises(ValueError):
            h.partitions(p)

    def test_tie_and_leave_group_out(self):
        t = np.array([1., 2., 2., 3.])
        x = h.percentiles(t, ["a", "a", "b", "c"], np.array([0., 2., 4.]))
        np.testing.assert_allclose(x, [0, .25, .5, 1, 0, .5, 1])

    def test_biology(self):
        layout = SimpleNamespace(sequence_length=6, cds_start=0, cds_end=6, residue_end=3)
        b = h.biology("ATGTAA", layout)
        self.assertEqual(b["GC3"], 1.)
        self.assertEqual(b[h.BIO[0]], 0)
        self.assertTrue(np.isnan(b[h.BIO[1]]))

    def test_selection(self):
        paths = torch.tensor([[.8, .55, .52]]).repeat(3, 1)
        gain, labels = h.targets(paths, torch.full((3,), .5))
        torch.testing.assert_close(gain[0], torch.tensor([.0875, .0896]))
        self.assertEqual(labels.tolist(), [2]*3)
        chosen, w = h.route(torch.tensor([[0., -1.], [1., 1.], [-1., 2.]]), paths, "gain")
        torch.testing.assert_close(chosen, paths.diag())
        torch.testing.assert_close(w, torch.eye(3))
        chosen, _ = h.route(torch.eye(3), paths, "winner")
        torch.testing.assert_close(chosen, paths.diag())
        blend, _ = h.route(torch.zeros_like(paths), paths, "blend")
        torch.testing.assert_close(blend, paths.mean(1))
        for name in ("gain", "winner", "blend"):
            scores = torch.zeros(3, 2 if name == "gain" else 3, requires_grad=True)
            loss = h.objective_loss(scores, paths, torch.full((3,), .5), name)
            self.assertTrue(torch.isfinite(torch.autograd.grad(loss, scores)[0]).all())

    def test_paired_and_routes(self):
        y = np.arange(60.)
        predictions = {"RNA": y, "attention": y, "concatenation": -y, "choice": y}
        report = dict(predictions=predictions, routers={"choice": dict(weights=[[1, 0, 0]]*60)})
        reports = dict.fromkeys(range(3), report)
        t = h.paired(reports, y, np.repeat(np.arange(30), 2), [("choice", "concatenation")], 25)
        np.testing.assert_allclose(t[["mean", "low", "high"]].values, 2.)
        self.assertEqual(h.diagnostics(report, y, "choice", 0).closer.sum(), 60)
        with self.assertRaises(ValueError):
            h.paired({0: report}, y, np.arange(60), [], 25)

    def test_rank_gain_sign(self):
        y = torch.arange(4.)
        p = torch.stack((y.flip(0), y, y.flip(0)), dim=1)
        gains = h.rank_gains(p, y)
        torch.testing.assert_close(gains[:, 0], torch.tensor([.75, .25, .25, .75]))
        self.assertEqual(h.objective_loss(gains, p, y, "rank", gains).item(), 0)
        torch.testing.assert_close(h.route(gains, p, "rank")[0], y)


if __name__ == "__main__":
    unittest.main()
