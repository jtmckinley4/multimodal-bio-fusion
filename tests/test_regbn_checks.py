"""Small CPU fixtures exercise the Newton checks without any benchmark inputs."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest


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
