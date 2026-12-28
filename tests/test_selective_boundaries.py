"""Contract checks on invented arrays only. Never call FIMO, extract features or train."""

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))
from shared_code.fusion.selective import (  # noqa: E402
    inputs,
    motifs,
    training,
    transcripts,
    redundancy,
)


def fixture():
    rows = [
        {"R": torch.arange(55.0).reshape(11, 5) + i, "P": torch.ones(2, 4) * i}
        for i in range(6)
    ]
    return inputs.Cohort(
        "regression",
        1,
        dict(train=[0, 1], val=[2, 3], test=[4, 5]),
        np.arange(6).tolist(),
        list(range(6)),
        rows.__getitem__,
        {"source": "mock"},
        lambda i: {"R": "AAUGCUUAGCC", "P": "ML"},
        [(1, 7)] * 6,
    )


class TestBoundaries(unittest.TestCase):
    def test_codon_cuts_on_nucleotide_transcripts_only(self):
        data = fixture()
        cfg = training.Settings("R", 0, 1, 1, 0.001, target=4, policy="P2")
        trial = training.Trial(data, cfg, "cpu")
        _, spans = trial.load([0], "train", "D")
        self.assertEqual(spans[0], {"R": [(0, 1), (1, 4), (4, 7), (7, 11)], "P": [(0, 2)]})
        data.texts = lambda i: {"R": "AAA"}
        with self.assertRaisesRegex(ValueError, "one RNA vector per nucleotide"):
            trial.load([0], "train", "D")
        data.regions = None
        with self.assertRaisesRegex(ValueError, "requires transcript coordinates"):
            trial.load([0], "train", "D")

    def test_regions(self):
        data = fixture()
        cfg = training.Settings("R", 0, 1, 1, 0.001, target=4, policy="P3")
        rows, spans = training.Trial(data, cfg, "cpu").load([0], "train", "D")
        self.assertEqual(
            spans[0], {"R": [(0, 1), (1, 5), (5, 7), (7, 11)], "P": [(0, 2)]}
        )
        self.assertEqual(len(rows[0]["R"]), 11)
        data.regions = None
        with self.assertRaises(ValueError):
            training.Trial(data, cfg, "cpu").load([0], "train", "D")

    def test_gtex(self):
        from shared_code.datasets import GTEX_TISSUES

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "mock.csv"
            with file.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "gene_id",
                        "split",
                        "RNA",
                        "5UTR",
                        "CDS",
                        "3UTR",
                        "Protein",
                        *GTEX_TISSUES,
                    ]
                )
                for i in range(6):
                    w.writerow(
                        [
                            f"g{i}",
                            "train" if i < 4 else "test",
                            "AATGGCTG",
                            "A",
                            "ATGGCT",
                            "G",
                            "MA",
                            *([i] * 30),
                        ]
                    )
            cohort, indices, labels = transcripts.gtex(file)
            self.assertEqual(indices["test"], [4, 5])
            self.assertEqual(len(indices["val"]), 1)
            self.assertEqual(cohort.layouts[0].cds_start, 1)
            self.assertEqual(training.score("expression", labels, labels), 1.0)
            self.assertEqual(
                len(
                    transcripts.region.plan_chunks(
                        cohort, window_lengths={"rnafm": 1022, "esm2_8m": 1022}
                    )
                ),
                2,
            )

    def test_coordinates(self):
        tsv = "sequence_name\tstart\tstop\tp-value\ns0\t6\t3\t1e-6\ns0\t4\t8\t1e-5\n"
        seq = {"s0": "A" * 10, "s1": "C" * 8}
        self.assertEqual(
            motifs.parse_hits(io.StringIO(tsv), seq, 0.0001), {"s0": [[2, 8]], "s1": []}
        )
        with self.assertRaises(ValueError):
            motifs.parse_hits(io.StringIO(tsv + "s0\t5\t13\t0\n"), seq, 0.0001)

    def test_scan(self):
        def fake(cmd, stdout, check):
            self.assertIn("--norc", cmd)
            self.assertEqual(Path(cmd[-1]).read_text(), ">s0\nAAUGCUUAGCC\n")
            stdout.write("sequence_name\tstart\tstop\tp-value\ns0\t3\t6\t1e-8\n")

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "library.meme"
            file.write_text("MEME version 5\nALPHABET= ACGU\n")
            out = Path(tmp) / "motifs.json"
            with (
                patch.object(motifs.shutil, "which", return_value=sys.executable),
                patch.object(motifs.subprocess, "run", side_effect=fake),
            ):
                motifs.annotate(fixture(), ["R=" + str(file)], 0.0001, out, "fixture")
            ann = json.loads(out.read_text())["rows"]
            ann["1"]["R"]["motifs"] = []
            cfg = training.Settings("R", 0, 1, 1, 0.001, target=4, policy="P4")
            _, spans = training.Trial(fixture(), cfg, "cpu", ann).load(
                [0, 1], "train", "D"
            )
            self.assertEqual(spans[0]["R"][0], (0, 2))
            self.assertEqual(spans[1]["R"][0], (0, 4))
            self.assertEqual(spans[0]["P"], spans[1]["P"])

    def test_shuffle(self):
        data = fixture()
        for mode in ("positions", "examples"):
            cfg = training.Settings("P", 0, 1, 1, 0.001, shuffle=mode)
            rows, _ = training.Trial(data, cfg, "cpu").load([0], "train", "T4")
            self.assertTrue(torch.equal(rows[0]["P"], data.row(0)["P"]))
            expected = data.row(int(mode == "examples"))["R"]
            self.assertTrue(torch.equal(rows[0]["R"].sort(0).values, expected))

    def test_null_calibration(self):
        data = fixture()
        trial = training.Trial(
            data, training.Settings("R", 0, 1, 1, 0.001, target=4), "cpu"
        )
        net = trial.build("D")
        with torch.no_grad():
            net.query.weight.zero_()
        # All scores equal. The log candidate count makes the expected mass one half.
        self.assertAlmostEqual(trial.calibrate(net), 0.5, places=6)
        self.assertTrue(torch.isfinite(net.offset))

    def test_coding_motifs(self):
        data = fixture()
        data.row = lambda i: {m: torch.ones(5, 3) for m in ("D", "R", "P")}
        data.texts = lambda i: dict(D="A" * 15, R="A" * 15, P="K" * 5)
        cfg = training.Settings("R", 0, 1, 1, 0.001, target=2, policy="P4")
        ann = {"0": {"R": {"motifs": [[5, 8]]}}}
        trial = training.Trial(data, cfg, "cpu", ann)
        _, spans = trial.load([0], "train", "D")
        self.assertNotEqual(spans[0]["R"], spans[0]["D"])
        ann["0"]["R"]["tokens"] = [[0, 15]]
        with self.assertRaises(ValueError):
            trial.load([0], "train", "D")

    def test_limits(self):
        with self.assertRaises(ValueError):
            redundancy.Redundancy(
                {"R": 640, "P": 320}, 1, "R2", "P", lengths={"R": 1024, "P": 1024}
            )
        with self.assertRaises(ValueError):
            redundancy.fixed_grid([fixture().row(0)], "R", 2)

    @unittest.skipUnless(os.getenv("REGBN_SOURCE"), "use pinned RegBN")
    def test_pinned_update_direction(self):
        solver = redundancy.estimator(os.environ["REGBN_SOURCE"])(
            gpu="cpu",
            f_num_channels=2,
            g_num_channels=2,
            f_layer_dim=[],
            g_layer_dim=[],
            normalize_input=True,
            normalize_output=False,
            affine=False,
        )
        current = torch.ones_like(solver.W)
        solver.update_W(current, 0)
        # With a unit first change the corrected moment ratio is approximately one.
        torch.testing.assert_close(solver.W, current * 0.02, atol=1e-5, rtol=1e-4)

    @unittest.skipUnless(os.getenv("REGBN_SOURCE"), "use pinned RegBN")
    def test_inference_equation(self):
        rows = [fixture().row(i) for i in (0, 1)]
        for lengths in (None, {"R": 12, "P": 3}):
            for arm in ("R2", "R3"):
                model = redundancy.Redundancy(
                    {"R": 5, "P": 4},
                    1,
                    arm,
                    "P",
                    os.environ["REGBN_SOURCE"],
                    lengths=lengths,
                )
                model.eval()
                model.predict = torch.nn.Identity()
                solver = model.filters["R"]
                solver.W.copy_(
                    torch.arange(solver.W.numel()).reshape_as(solver.W).float()
                )
                before = solver.W.clone()
                out, _ = model(rows)
                g = (
                    rows[1]["P"].mean(0)
                    if not lengths
                    else redundancy.fixed_grid(rows, "P", 3)[1].flatten()
                )
                if arm == "R3":
                    g = g[model.input_permR] * model.input_signR
                shift = g @ before
                if arm == "R3":
                    shift = shift[model.permR] * model.signR
                if lengths:
                    shift = shift.reshape(5, 12).T[:11]
                torch.testing.assert_close(out[1]["R"], rows[1]["R"] - shift)
                self.assertTrue(torch.equal(solver.W, before))
                self.assertTrue(torch.equal(out[1]["P"], rows[1]["P"]))


if __name__ == "__main__":
    unittest.main()
