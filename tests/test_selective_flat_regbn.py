"""Dense SVD oracle for Mina §9.2. Synthetic data only."""

import copy
from dataclasses import replace
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_selective_correction import fixture, training, runner
import torch
from torch.nn import functional as F

from shared_code.fusion.selective import flat_regbn, redundancy, report


class UpdateComparison(unittest.TestCase):
    def test_isolation(self):
        cfg = training.Settings("R", 0, 1, 1, 3e-5, grid={"D": 8, "R": 8, "P": 8}, mina_regbn=True)
        other = replace(cfg, regbn_update="github")
        self.assertEqual((cfg.result_folder, other.result_folder), ("P1", "P1-github-update"))
        trial = training.Trial(fixture(), other, "cpu")
        for arm in ("R2", "R3"):
            self.assertEqual(trial.build(arm).filters["D"].update, "github")
        with self.assertRaises(ValueError):
            trial.build("R1")
        with self.assertRaises(ValueError):
            replace(other, mina_regbn=False)

    def test_paired_rows_and_identity(self):
        panel = {"R2": [dict(arm="R2", split="val", result=dict(rows=[0], groups=[1], truth=[0]),
                             identity=dict(source="same", settings=dict(mina_regbn=True, seed=i,
                                                                      regbn_update="mina")))
                        for i in range(3)]}
        other = copy.deepcopy(panel)
        for fit in other["R2"]:
            fit["identity"]["update_revision"] = redundancy.REVISION
            fit["identity"]["settings"]["regbn_update"] = "github"
        self.assertEqual(set(report.matched_updates(panel, other, "R2")), {"Mina", "GitHub"})
        for key, value in (("source", "different"), ("update_revision", "wrong")):
            with patch.dict(other["R2"][1]["identity"], {key: value}), self.assertRaises(ValueError):
                report.matched_updates(panel, other, "R2")
        other["R2"][2]["result"]["rows"] = [2]
        with self.assertRaises(ValueError):
            report.matched_updates(panel, other, "R2")

    @unittest.skipUnless(os.getenv("REGBN_SOURCE"), "supply the pinned upstream files")
    def test_factored_update_against_pinned_method(self):
        upstream = redundancy.estimator(os.environ["REGBN_SOURCE"])(
            gpu="cpu", f_num_channels=2, g_num_channels=2, f_layer_dim=[], g_layer_dim=[],
            normalize_input=True, normalize_output=False, affine=False)
        basis = torch.tensor([[1., -1.], [-1., 1.], [1., -1.]])
        solver = flat_regbn.Projection(3, 2, 4, "github")
        # Reuse an epoch counter across batches, change LR, then enter epoch 1.
        for epoch, lr, start, scale in [(0, 3e-5, 0, 1e-7), (0, .1, 1, 1.), (1, .01, 0, .2)]:
            ids = torch.tensor([start, start + 1])
            b = torch.eye(2) * scale
            current = basis[ids].T @ b
            upstream.update_W(current, epoch)
            with patch.object(flat_regbn, "solve", return_value=(b, 1., False)):
                out = solver.project(basis, basis, ids, basis[ids], lr, epoch=epoch)
            torch.testing.assert_close(out, basis @ current)
            torch.testing.assert_close(basis.T @ solver.coeff, upstream.W, atol=1e-11, rtol=2e-5)
        solver.eval()
        before = copy.deepcopy(solver.state_dict())
        torch.testing.assert_close(solver.project(basis, basis, None, None, None), basis @ upstream.W)
        torch.testing.assert_close(before, solver.state_dict(), atol=0, rtol=0)


def dense(g, f, selected=None):
    """Explicit SVD and full matrix norm, independent of the batch Gram solver."""
    u, s, vh = torch.linalg.svd(g.double(), full_matrices=False)
    keep = s > s.max() * max(g.shape) * torch.finfo(s.dtype).eps
    s = s[keep]
    left, right = vh.T[:, keep], u[:, keep].T @ f.double()

    def matrix(lam):
        return (left * (s / (s.square() + lam))) @ right

    if selected is not None:
        return matrix(selected), selected
    if matrix(0).norm() <= 1:
        return matrix(0), 0.
    lo, hi = 0., 1.
    while matrix(hi).norm() > 1:
        hi *= 2
    for _ in range(75):
        mid = (lo + hi) / 2
        if matrix(mid).norm() > 1:
            lo = mid
        else:
            hi = mid
    return matrix(hi), hi


class FlatRegBNTests(unittest.TestCase):
    def test_grid_and_memory(self):
        grid = flat_regbn.default_grid("stability")
        widths = {"D": 512, "R": 1280, "P": 320}
        self.assertEqual(grid, flat_regbn.default_grid("ecoli-rna"))
        self.assertEqual(flat_regbn.default_grid("rpi-rna"), {"P": 1022, "R": 1022})
        self.assertGreater(redundancy.matrix_bytes(widths, "R", grid), 439 * 1024**3)
        self.assertLess(flat_regbn.history_bytes(widths, grid, 16940), 45 * 1024**3)
        with self.assertRaises(ValueError):
            runner.settings_for("stability", 0, mina_regbn=True)
        with self.assertRaises(ValueError):
            runner.settings_for("stability", 0, grid=grid, mina_regbn=True, map_limit=0)

    def test_released_acceptance_bounds(self):
        choose = flat_regbn.choose_penalty
        self.assertEqual(choose([]), 0.)
        self.assertEqual(choose([(0., 0.), (-1., 0.), (1e8, 0.), (20., .5)]), 0.)
        self.assertEqual(choose([(10., .49), (20., .3), (1., float("nan"))]), 20.)
        self.assertEqual(choose([(10., .499999)]), 10.)

    def test_median_start_and_selection(self):
        with patch.object(torch.optim.LBFGS, "step", autospec=True) as step:
            starts = []
            def observe(opt, closure):
                starts.append(opt.param_groups[0]["params"][0].item())
                self.assertEqual(opt.defaults["lr"], 1.)
                self.assertEqual(opt.defaults["max_iter"], 25)
                self.assertEqual(opt.defaults["tolerance_grad"], 1e-5)
            step.side_effect = observe
            # ||W|| = 6/(1+lambda) so the median start is the exact minimizer.
            selected = flat_regbn.search(torch.ones(1), torch.tensor([36.]), [2., 8.])
            self.assertEqual(starts, [1., 100., 1000., 5.])
            self.assertEqual(selected, 5.)

    def test_large_penalty_with_small_raw_gradient(self):
        g = torch.eye(3, dtype=torch.float64) * 640
        f = g * 2
        w, expected = dense(g, f)
        check = {}
        b, penalty, fallback = flat_regbn.solve(g, f, diagnostics=check)
        self.assertFalse(fallback)
        self.assertEqual(check["status"], "verified")
        self.assertAlmostEqual(check["reference_penalty"], expected, delta=1e-6)
        self.assertAlmostEqual(penalty, expected, delta=1.)
        torch.testing.assert_close(g.T @ b, w, rtol=1e-6, atol=1e-9)

    def test_bisection_reports_without_replacing_estimate(self):
        values = torch.ones(1, dtype=torch.float64)
        for target, selected, status in [(6., 0., "search_rejected"), (6., 4., "norm_mismatch"),
                                         (.1, 0., "no_positive_root"), (2e8, 0., "root_outside_bounds")]:
            check = flat_regbn.verify_penalty(values, values * target**2, selected)
            self.assertEqual(check["status"], status)
            self.assertEqual(check["penalty"], selected)
            self.assertEqual(check["reference_penalty"] is None, target != 6.)

    def test_constraint_and_fallback(self):
        torch.manual_seed(21)
        for scale in (0.01, 10.):
            g = torch.randn(4, 17, dtype=torch.float64)
            g[3] = g[0]
            f = torch.randn(4, 8, dtype=torch.float64) * scale
            explicit, penalty = dense(g, f)
            b, lam, fallback = flat_regbn.solve(g, f)
            self.assertEqual(fallback, scale < 1)
            self.assertAlmostEqual(lam, penalty, delta=1e-5 * max(1, penalty))
            explicit, _ = dense(g, f, lam)
            torch.testing.assert_close(g.T @ b, explicit, rtol=1e-10, atol=1e-12)
        with self.assertRaises(ValueError):
            flat_regbn.solve(torch.zeros_like(g), f)

    def test_training_and_inference(self):
        for pair in (False, True):
            data = fixture(pair)
            grid = {"P": 8, "R": 11} if pair else {"D": 8, "R": 8, "P": 8}
            cfg = training.Settings("P" if pair else "R", 2, 1, 1, 0.01,
                                    grid=grid, mina_regbn=True, map_limit=100)
            trial = training.Trial(data, cfg, "cpu")
            for arm in ("R2", "R3"):
                net = trial.build(arm)
                head = copy.deepcopy(net.predict).eval()
                net.predict = torch.nn.Identity()
                state = {}
                for step, ids in enumerate(([0, 3, 1], [2, 0], [1], [3, 2, 1, 0], [5, 4]), 1):
                    learn = step < 5
                    lr = 0.03 / step
                    if not learn:
                        saved = copy.deepcopy(net.state_dict())
                        net = trial.build(arm)
                        net.predict = torch.nn.Identity()
                        net.load_state_dict(saved)
                    net.train(learn)
                    rows = [data.row(i) for i in ids]
                    actual, _ = net(rows, ids=ids, lr=lr)
                    expected = [dict(row) for row in rows]
                    for name, solver in net.filters.items():
                        x, y = [redundancy.fixed_grid(rows, m, grid[m]).flatten(1)
                                for m in (cfg.anchor, name)]
                        if learn:
                            w, _ = dense(F.layer_norm(x, x.shape[1:]), F.layer_norm(y, y.shape[1:]),
                                         solver.penalties[-1])
                            prev, m, v = state.get(name, (torch.zeros_like(w), 0., 0.))
                            change = (w - prev).abs().mean().item()
                            m, v = .9*m + .1*change, .99*v + .01*change**2
                            alpha = lr * m / (1-.9**step) / math.sqrt(v/(1-.99**step) + 1e-8)
                            torch.testing.assert_close(solver.moments, torch.tensor([m, v], dtype=torch.float64),
                                                       atol=1e-9, rtol=1e-5)
                            self.assertEqual(solver.updates.item(), step)
                            history = (1-alpha)*w + alpha*prev
                            state[name] = history, m, v
                            torch.testing.assert_close(net.basis.T @ solver.coeff,
                                                       history.float(), atol=2e-6, rtol=1e-5)
                        else:
                            w = state[name][0]
                        if arm == "R3":
                            x = x[:, getattr(net, "input_perm"+name)] * getattr(net, "input_sign"+name)
                        shift = x.double() @ w
                        if arm == "R3":
                            shift = shift[:, getattr(net, "perm"+name)] * getattr(net, "sign"+name)
                        for row, delta in zip(expected, shift.float()):
                            row[name] = row[name] - delta.view(-1, grid[name]).T[:len(row[name])]
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-6)
                    preds = [head(z) for z in (actual, expected)]
                    torch.testing.assert_close(*preds, atol=3e-6, rtol=1e-5)
                    grads = [torch.autograd.grad(p.sum(), tuple(head.parameters())) for p in preds]
                    torch.testing.assert_close(*grads, atol=1e-5, rtol=1e-4)
                    if not learn:
                        torch.testing.assert_close(saved, net.state_dict(), rtol=0, atol=0)

    def test_resume(self):
        cfg = training.Settings("R", 0, 2, 2, .001, batch=2,
                                grid={"D": 8, "R": 8, "P": 8}, mina_regbn=True)
        trial = training.Trial(fixture(), cfg, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            full = trial.build("R2")
            full_record = trial.fit(full)
            first = training.Trial(trial.data, replace(cfg, epochs=1), "cpu")
            first.fit(first.build("R2"), path)
            resumed = trial.build("R2")
            record = trial.fit(resumed, path, resume=True)
            for epoch, reference in zip(record["history"], full_record["history"]):
                self.assertEqual(epoch["regbn_penalty_checks"], reference["regbn_penalty_checks"])
                self.assertEqual(len(epoch["regbn_penalty_checks"]["D"]), 2)
            for name, solver in full.filters.items():
                self.assertEqual(solver.penalties, resumed.filters[name].penalties)
                self.assertEqual(len(solver.penalties), 4)
            self.assertEqual([e["validation"] for e in full_record["history"]],
                             [e["validation"] for e in record["history"]])
            torch.testing.assert_close(full.state_dict(), resumed.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(trial.evaluate(full, "val")["predictions"],
                                       trial.evaluate(resumed, "val")["predictions"])
