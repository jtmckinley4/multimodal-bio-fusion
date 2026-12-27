"""Small CPU fixtures exercise the Newton checks without any benchmark inputs."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


from test_selective_correction import fixture, runner, training
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from execution.arcc.selective_correction import regbn_checks as checks


class RegBNChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.cfg = training.Settings("R", 0, 1, 2, .001, batch=2,
                                     grid=dict(D=8, R=8, P=8), mina_regbn=True)
        self.trial = training.Trial(fixture(), self.cfg, "cpu")
        self.identity = dict(settings=asdict(self.cfg), case="ecoli-rna")
        self.capacity = 10**9

    def fit(self, arm, run=runner.run):
        checks.fit_arm(self.trial, self.folder, arm, self.identity, run, self.capacity)

    def test_interruption_and_reuse(self):
        def interrupted(*args, **kwargs):
            runner.run(*args, **kwargs)
            raise InterruptedError

        # Stand in for the CUDA allocator counter on CPU, retaining the real solver.
        def measured(*args, **kwargs):
            runner.run(*args, **kwargs)
            path = args[1] / (args[2] + ".json")
            meta = json.loads(path.read_text())
            meta["history"][0]["peak_allocated"] = 100
            path.write_text(json.dumps(meta))

        with self.assertRaises(InterruptedError):
            self.fit("R2", interrupted)
        for arm in checks.ARMS:
            self.fit(arm, measured)
            self.fit(arm, lambda *a, **kw: self.fail("retrained completed fit"))
        evidence, elapsed = checks.panel(self.folder, self.identity, self.trial.data, self.capacity)
        receipt = dict(files=evidence, checks=checks.inputs.digest(checks.__file__), wall_seconds=2)
        checks.permit_children(receipt, evidence, elapsed)
        for bad in (dict(files={}), dict(wall_seconds=checks.LIMIT), dict(checks="changed")):
            with self.assertRaises(ValueError):
                checks.permit_children(dict(receipt, **bad), evidence, elapsed)
        path = self.folder / "R2.json"
        for field in ("identity", "loss", "memory", "penalty", "prediction", "fallback"):
            meta = json.loads(path.read_text())
            row = meta["history"][0]
            if field == "identity":
                meta["identity"]["case"] = "stability"
            elif field == "loss":
                row["loss"] = float("nan")
            elif field == "memory":
                row["peak_allocated"] = self.capacity
            elif field == "penalty":
                row["regbn_penalty_checks"]["D"].pop()
            elif field == "prediction":
                meta["result"]["predictions"].pop()
            else:
                row["regbn_fallbacks"]["P"] = 1
            with self.assertRaises(ValueError, msg=field):
                checks.verify(meta, "R2", self.identity, self.trial.data, self.capacity)
        (self.folder / "R2.pt").write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            self.fit("R2")

    def test_ecoli_batch_policy(self):
        options = dict(mina_regbn=True, grid=self.cfg.grid)
        for seed in range(3):
            cfg = runner.settings_for("ecoli-rna", seed, **options)
            self.assertTrue(asdict(cfg)["redistribute_tail"])
            self.assertEqual(cfg.result_folder, "P1-17-17")
            for epoch in (0, 1, 46):
                ids = range(3010)
                before = list(training.batches(ids, 32, seed + epoch))
                after = list(training.batches(ids, 32, seed + epoch,
                                              redistribute_tail=cfg.redistribute_tail))
                self.assertEqual(after[:-2], before[:-2])
                self.assertEqual([len(b) for b in after], [32] * 93 + [17, 17])
                self.assertEqual(after[-2] + after[-1], before[-2] + before[-1])
        self.assertEqual(runner.settings_for("ecoli-rna", 0, regbn_update="github",
                                             **options).result_folder, "P1-17-17-github-update")
        for cfg in (runner.settings_for("ecoli-rna", 0),
                    runner.settings_for("stability", 0, **options),
                    runner.settings_for("rpi-rna", 0, **options)):
            self.assertFalse(cfg.redistribute_tail)
            self.assertNotIn("redistribute_tail", asdict(cfg))
            self.assertEqual(cfg.result_folder, "P1")
        self.assertEqual(len(list(training.batches(range(16940), 32))[-1]), 12)
        with self.assertRaises(ValueError):
            list(training.batches(range(33), 32, redistribute_tail=True))

    def test_same_tail_reaches_all_four_models(self):
        data = fixture()
        data.indices = dict(train=list(range(34)), val=list(range(34, 38)), test=list(range(38, 42)))
        data.labels = [i % 3 for i in range(42)]
        data.groups = list(range(42))
        row = data.row
        data.row = lambda i: row(i % 4)
        cfg = runner.settings_for("ecoli-rna", 1, mina_regbn=True, grid=self.cfg.grid)
        trial = training.Trial(data, cfg, "cpu")
        expected = list(training.batches(range(34), 32, 1, redistribute_tail=True))
        for arm in checks.ARMS:
            model = trial.build(arm)
            with patch.object(trial, "forward", side_effect=InterruptedError) as call:
                with self.assertRaises(InterruptedError):
                    trial.fit(model)
                self.assertEqual(call.call_args.args[1], expected[0])
                self.assertEqual(call.call_args.args[2], "train")

    def test_reject_before_optimizer_and_checkpoint(self):
        trial = self.trial
        trial.checked_regbn = True
        forward = trial.forward
        for arm in ("R2", "R3"):
            model = trial.build(arm)
            def invalid(*args, **kwargs):
                output = forward(*args, **kwargs)
                model.filters["D"].penalty_checks[-1].update(
                    status="no_positive_root", penalty=0., reference_penalty=None)
                return output

            path = self.folder / (arm + ".checkpoint.pt")
            with patch.object(trial, "forward", invalid), patch.object(training.torch.optim.Adam, "step") as step:
                with self.assertRaisesRegex(ValueError, arm + " epoch 1 batch 1 size 2 D: status=no_positive_root"):
                    trial.fit(model, path)
                step.assert_not_called()
                self.assertFalse(path.exists())

    def test_independent_projection_checks(self):
        good = dict(status="verified", penalty=1., reference_penalty=1., projection_norm=1.)
        training.verify_projection(good, "valid")
        for change in (dict(penalty=0.), dict(reference_penalty=None),
                       dict(reference_penalty=1.01), dict(projection_norm=1.001),
                       dict(projection_norm=float("nan")), dict(status="search_rejected")):
            with self.assertRaises(ValueError):
                training.verify_projection(dict(good, **change), "invalid")
