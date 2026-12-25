"""Synthetic validation records, no model fitting or scheduler calls."""
import json
import tempfile
import unittest
from pathlib import Path

from test_selective_correction import inputs
from execution.arcc.selective_correction import stage0_gate


class Stage0Gate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for seed in range(3):
            root = self.folder / f"seed{seed}"
            root.mkdir()
            settings = dict(anchor="P", seed=seed, policy="P1", target=32,
                            shuffle="positions", randomized=False)
            identity = dict(settings=settings, case="ecoli-protein", source="code",
                            cohort="same", task="classification",
                            inputs=dict(encoders=dict(dna="ntv2_100m", rna="rnafm", prot="esm2_8m")))
            for i in range(6):
                arm = f"T{i}"
                weights = root / f"{arm}.pt"
                weights.write_bytes(arm.encode())
                n = 20 + (seed if arm == "T3" else 0)
                result = dict(rows=list(range(40)), groups=list(range(40)), truth=[0]*40,
                              predictions=[[1,0,0]]*n + [[0,1,0]]*(40-n), score=n/40,
                              forced_null=[[1,0,0]]*20 + [[0,1,0]]*20, all_null=False)
                record = dict(identity=identity, arm=arm, split="val", result=result,
                              weights_sha256=inputs.digest(weights),
                              dependencies=dict(T0=inputs.digest(root / "T0.pt")),
                              anchor_checks={"T0 frozen without gradients": True,
                                             "Separate parameters": True, "T0 state unchanged": True})
                (root / f"{arm}.json").write_text(json.dumps(record))

    def check(self):
        return stage0_gate.evaluate(self.folder, "code", "cpu")["passed"]

    def change(self, arm, field, **values):
        path = self.folder / "seed2" / f"{arm}.json"
        record = json.loads(path.read_text())
        record[field].update(values)
        path.write_text(json.dumps(record))

    def test_inclusive_mean_and_strict_shuffle(self):
        self.assertTrue(self.check())
        self.change("T4", "result", predictions=[[1,0,0]]*23 + [[0,1,0]]*17, score=23/40)
        self.assertFalse(self.check())

    def test_small_gain(self):
        self.change("T3", "result", predictions=[[1,0,0]]*21 + [[0,1,0]]*19, score=21/40)
        self.assertFalse(self.check())

    def test_integrity(self):
        for field, bad in (("anchor_checks", {"T0 state unchanged": False}),
                           ("result", {"forced_null": []}), ("dependencies", {"T0": "wrong"}),
                           ("result", {"rows": list(reversed(range(40)))})):
            with self.subTest(field=field):
                path = self.folder / "seed2/T3.json"
                before = path.read_bytes()
                self.change("T3", field, **bad)
                with self.assertRaises(ValueError):
                    self.check()
                path.write_bytes(before)
        (self.folder / "seed1/T5.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.check()
