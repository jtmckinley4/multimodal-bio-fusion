"""Synthetic tests only. No encoder downloads, benchmark training or Slurm calls."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))
from shared_code.fusion.selective import blocks, inputs, model, training  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "selective_runner", ROOT / "execution/arcc/selective_correction/run.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def fixture(pair=False):
    torch.manual_seed(41)
    widths = {"R": 6, "P": 4} if pair else {"D": 5, "R": 6, "P": 4}
    rows = [
        {m: torch.randn(7 + i % 2 + (int(pair and m == "R") * 3), w) for m, w in widths.items()}
        for i in range(12)
    ]
    return inputs.Cohort(
        "binding" if pair else "classification",
        1 if pair else 3,
        {"train": list(range(4)), "val": list(range(4, 8)), "test": list(range(8, 12))},
        list(range(12)),
        [i % (2 if pair else 3) for i in range(12)],
        rows.__getitem__,
        {},
    )


class TestSelective(unittest.TestCase):
    def setUp(self):
        self.cfg = training.Settings("P", 0, 1, 1, 0.001, batch=4, target=4, dr=4, da=8)

    def test_partner_similarity(self):
        check = inputs.similarity_screen(
            {"train": {"ABC", "BCD"}, "val": {"ABE"}, "test": {"BC"}}, 2
        )
        self.assertAlmostEqual(check["val"]["max"], 1 / 3)
        self.assertAlmostEqual(check["test"]["max"], 0.5)

    def test_grid(self):
        dna = torch.arange(4.0).reshape(4, 1)
        rna = torch.arange(9.0).reshape(9, 1)
        prot = torch.zeros(3, 1)
        row = blocks.align(dna, rna, prot, "rnafm")
        np.testing.assert_array_equal(row["D"].flatten().numpy(), [0, 0, 2])
        self.assertEqual(row["R"].flatten().tolist(), [1, 4, 7])
        self.assertTrue(torch.equal(blocks.align(dna, row["R"], prot, "mrnafm")["R"], row["R"]))

    def test_cuts(self):
        kwargs = dict(tokens=[(i, i + 1) for i in range(12)], cds=(1, 10))
        self.assertEqual(
            blocks.partition(12, 4, policy="P2", **kwargs),
            [(0, 1), (1, 4), (4, 7), (7, 10), (10, 12)],
        )
        self.assertIn((1, 5), blocks.partition(12, 4, policy="P3", **kwargs))
        parts = blocks.partition(12, 4, policy="P4", motifs=[(2, 6)], **kwargs)
        self.assertEqual(parts[0], (0, 2))
        self.assertEqual(
            sorted(b - a for a, b in parts),
            sorted(
                b - a
                for a, b in blocks.partition(
                    12, 4, policy="P4", motifs=[(2, 6)], shuffle_seed=7, **kwargs
                )
            ),
        )
        with self.assertRaises(ValueError):
            blocks.partition(
                12, policy="P3", tokens=[(i * 2, i * 2 + 2) for i in range(12)], cds=(1, 10)
            )

    def test_router_and_anchor(self):
        """Check that gradients reach the router and declining every update is exact."""
        for pair in (True, False):
            trial = training.Trial(fixture(pair), self.cfg, "cpu")
            ids = [0, 1]
            rows, _ = trial.load(ids, "train", "D")
            for arm in ["D"] if pair else ["T3", "D"]:
                net = trial.build(arm)
                bases = torch.randn(2, 3)
                pred, _ = net(rows, bases=bases)
                pred.sum().backward()
                for layer in (net.query, net.key, net.null):
                    self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
                net.eval()
                ref = bases if arm == "T3" else net.predict([net.normalize(row) for row in rows])
                # Both bypassing the router and choosing NULL through it
                # must recover T0 for T3 or the unchanged predictor input for D.
                self.assertTrue(torch.equal(net(rows, bases=bases, force_null=True)[0], ref))
                net.offset.fill_(1e6)
                self.assertTrue(torch.equal(net(rows, bases=bases)[0], ref))
                net.offset.fill_(-1e6)
                a, r = net(rows, bases=bases)
                b, s = net(rows, bases=bases)
                self.assertTrue(torch.equal(a, b))
                self.assertEqual(r, s)
                self.assertTrue(torch.allclose(net(rows[:1], bases=bases[:1])[0], a[:1], atol=1e-6))

    def test_frozen_predictions_and_diagnostics(self):
        from shared_code.fusion.selective import report

        trial = training.Trial(fixture(), self.cfg, "cpu")
        anchor = trial.build("T0")
        saved = {k: v.clone() for k, v in anchor.state_dict().items()}
        for split in ("train", "val"):
            trial.cache_anchor(anchor, split)
        net = trial.build("T3")
        trial.fit(net)
        for key, value in anchor.state_dict().items():
            self.assertTrue(torch.equal(saved[key], value))
        self.assertTrue(all(p.grad is None for p in anchor.parameters()))
        result = trial.evaluate(net, "val", force=True)
        self.assertEqual(result["correction_ratio"], 0)
        diag, _ = report.diagnostics(
            [
                dict(
                    result=trial.evaluate(net, "val"),
                    identity={"settings": {"seed": 0}, "task": "classification"},
                )
            ]
        )
        self.assertTrue(diag)
        self.assertTrue(all(0 <= d["null_rate"] <= 1 for d in diag))

    def test_grouped_comparisons(self):
        import json

        from shared_code.fusion.selective import report

        truth = [0, 1] * 22
        with tempfile.TemporaryDirectory() as tmp:
            for seed in range(3):
                dest = Path(tmp) / f"seed{seed}"
                dest.mkdir()
                for arm in ("A1", "D"):
                    preds = [[1 - y, y] for y in truth] if arm == "D" else [[1, 0]] * 44
                    fit = dict(
                        arm=arm,
                        split="val",
                        identity={"settings": {"seed": seed}, "task": "classification"},
                        result=dict(
                            truth=truth,
                            rows=list(range(44)),
                            groups=[i // 2 for i in range(44)],
                            predictions=preds,
                            score=1 if arm == "D" else 0.5,
                            forced_null=preds,
                        ),
                    )
                    (dest / f"{arm}.json").write_text(json.dumps(fit))
            p = report.read_panel(tmp, ["A1", "D"])
            row = report.compare(p, [("D", "A1")], draws=50, margin=0.01)[0]
            self.assertEqual(row["groups"], 22)
            self.assertEqual(row["interval"], [0.5, 0.5])
            self.assertTrue(row["noninferior"])
            fit["result"]["groups"][1] = 100
            (dest / "D.json").write_text(json.dumps(fit))
            with self.assertRaises(ValueError):
                report.read_panel(tmp, ["A1", "D"])
        self.assertEqual(report.holm({"a": 0.02, "b": 0.03}), {"a": 0.04, "b": 0.04})

    def test_recovery(self):
        from dataclasses import replace
        from unittest.mock import patch

        trial = training.Trial(fixture(), replace(self.cfg, epochs=2), "cpu")
        reference = trial.build("D")
        trial.fit(reference)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "epoch.pt"
            original = training.os.replace

            def interrupted(src, dst):
                original(src, dst)
                raise InterruptedError()

            with (
                patch.object(training.os, "replace", interrupted),
                self.assertRaises(InterruptedError),
            ):
                trial.fit(trial.build("D"), file, "version")
            with self.assertRaises(ValueError):
                trial.fit(trial.build("D"), file, "different", True)
            recovered = trial.build("D")
            trial.fit(recovered, file, "version", True)
            for name, value in reference.state_dict().items():
                self.assertTrue(torch.equal(value, recovered.state_dict()[name]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda(self):
        widths = {"D": 256, "R": 640, "P": 320}
        net = model.Fusion(widths, 3, "D").cuda()
        rows = [{m: torch.randn(n, d, device="cuda") for m, d in widths.items()} for n in (33, 65)]
        with torch.autocast("cuda", dtype=torch.float16):
            prediction, _ = net(rows)
        self.assertTrue(torch.isfinite(prediction).all())
        prediction.float().sum().backward()
        self.assertTrue(torch.isfinite(net.query.weight.grad).all())

    def test_calibration_and_shuffle(self):
        self.assertEqual(float(training.calibrate([torch.tensor([1.0, 2.0, 3.0, 4.0])], 0.5)), 2)
        donors = training.donors([2, 4, 7], 0)
        self.assertEqual(set(donors), set(donors.values()))
        self.assertTrue(all(i != j for i, j in donors.items()))
        self.assertEqual(model.temperature(50, 100), 0.5)

    def test_all_arms_and_saved_replay(self):
        for pair in (False, True):
            trial = training.Trial(fixture(pair), self.cfg, "cpu")
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                arms = (
                    (() if pair else model.STAGE0)
                    + tuple(a for a in model.FEATURE if not pair or a != "C")
                    + ("R0", "R1")
                )
                for arm in arms:
                    runner.run(trial, folder, arm, {}, "fit")
                    self.assertFalse((folder / f"{arm}-test.json").exists())
                    runner.run(trial, folder, arm, {}, "test")
                with self.assertRaises(ValueError):
                    runner.load_fit(folder, "D", {"different": True}, trial)
                with self.assertRaises(FileExistsError):
                    runner.run(trial, folder, "D", {}, "fit")

    @unittest.skipUnless(os.getenv("REGBN_SOURCE"), "supply the pinned upstream files")
    def test_regbn(self):
        trial = training.Trial(fixture(), self.cfg, "cpu", regbn=os.environ["REGBN_SOURCE"])
        for arm in ("R2", "R3"):
            net = trial.build(arm)
            trial.fit(net)
            previous = {m: f.W.clone() for m, f in net.filters.items()}
            trial.evaluate(net, "val")
            for m, f in net.filters.items():
                self.assertTrue(torch.equal(f.W, previous[m]))
                self.assertGreater(float(f.W.norm()), 0)


if __name__ == "__main__":
    unittest.main()
