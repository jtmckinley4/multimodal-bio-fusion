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

    def test_unresolved_boundaries_preserve_tokens_and_frame(self):
        tokens = [(2 * i, 2 * i + 2) for i in range(12)]
        for rule in ("P2", "P3"):
            issues = []
            parts = blocks.partition(12, 3, policy=rule, tokens=tokens, cds=(1, 10), unresolved=issues)
            self.assertEqual(issues, [dict(boundary="CDS start", coordinate=1, token=0, span=(0, 2))])
            self.assertIn(5, [end for _, end in parts])
            self.assertEqual(parts[0], (0, 2 if rule == "P2" else 3))
            self.assertEqual([i for a, b in parts for i in range(a, b)], list(range(12)))
            for invalid in ((-2, 10), (1, 26), (1, 9)):
                with self.assertRaises(ValueError):
                    blocks.partition(12, policy=rule, tokens=tokens, cds=invalid)
        with self.assertWarnsRegex(UserWarning, "unresolved motif start"):
            parts = blocks.partition(12, 3, policy="P4", tokens=tokens, motifs=[(1, 10)])
        self.assertEqual(parts[0], (0, 5))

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

    def test_logj_counts_do_not_change_calibrated_predictions(self):
        trial = training.Trial(fixture(), self.cfg, "cpu")
        trial.cache_anchor(trial.build("T0"), "val")
        for arm in ("T3", "T4"):
            net = trial.build(arm).eval()
            with torch.no_grad():
                # Zero partner scores and four candidates. NULL wins a log(4) tie,
                # while the calibrated offset accepts a partner for every block.
                net.query.weight.zero_()
                if net.query.bias is not None:
                    net.query.bias.zero_()
                net.null.weight.zero_()
                net.null.bias.fill_(-np.log(4))
                net.offset.zero_()
                expected, routes = trial.forward(net, trial.data.indices["val"], "val")
                result = trial.evaluate(net, "val")
                self.assertEqual(result["logj_null_count"], 8)
                self.assertTrue(all(r[3] for row in routes for r in row))
                self.assertEqual(result["routes"], routes)
                self.assertEqual(result["predictions"], expected.tolist())
                net.null.bias.fill_(-2)
                self.assertEqual(trial.evaluate(net, "val")["logj_null_count"], 0)

    def test_validation_inspection(self):
        """Only invented rows and temporary records. No optimizer or training loop."""
        from dataclasses import asdict
        from unittest.mock import patch
        from execution.arcc.selective_correction import inspection

        case = "ecoli-protein"
        cfg = runner.settings_for(case, 0, target=4, dr=4, da=8)
        data = fixture()
        data.texts = lambda i: {"P": "A" * 7, "D": "GCT" * 7, "R": "GCU" * 7}
        trial = training.Trial(data, cfg, "cpu")
        identity = dict(case=case, settings=asdict(cfg), task=data.task, outputs=data.outputs,
                        widths=trial.widths, source=runner.source(), inputs=data.evidence,
                        cohort=runner.fingerprint([data.indices, data.groups, data.labels]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            inspection.run.inputs, "coding", return_value=data
        ):
            def read():
                return inspection.validation_example(case, cfg, tmp, tmp)

            folder = Path(tmp) / "seed0"
            self.assertNotIn("base", read())
            with self.assertRaises(ValueError):
                inspection.validation_example(case, cfg, tmp, tmp, -1)
            # Store fixture weights without fitting. Exercise the real reader and runner.
            with patch.object(trial, "fit", return_value={}):
                runner.run(trial, folder, "T0", identity, "fit")
                self.assertNotIn("trace", read())
                runner.run(trial, folder, "T3", identity, "fit")
            example = read()
            self.assertTrue(example["checks"]["T0 state unchanged"])
            self.assertEqual(example["trace"]["scores"].shape, (2, 4))
            self.assertEqual(example["row"], data.indices["val"][0])
            (folder / "T3.pt").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                read()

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

    def test_two_way_checks_partner_identity(self):
        from unittest.mock import patch, Mock
        import pandas as pd
        from execution.arcc.selective_correction import sensitivity as s

        frame = Mock()
        frame.groups.side_effect = {"left": np.array(["a", "b", "a"]),
                                    "right": np.array(["x", "y", "z"])}.__getitem__
        frame.pairs = pd.DataFrame({"label": [0, 0, 1]})
        result = dict(rows=[2, 0], truth=[1, 0], groups=["z", "x"])
        evidence = dict(held="right", split_seed=42, source={})
        record = dict(identity=dict(case="rpi-protein", task="binding", inputs=evidence),
                      split="val", result=result)
        split = {"indices": {"val": np.array([2, 0])}}
        with (
            tempfile.TemporaryDirectory() as table,
            patch.object(s.pair_sources, "read_pair_dataset", return_value=frame),
            patch.object(s.pair_tasks, "disjoint_split", return_value=split),
            patch.object(s.pair_study, "table_record", return_value="table"),
            patch.object(s.pair_study, "split_record", return_value="split"),
            patch.object(s.json, "loads", return_value={"table": "table", "recorded_splits": {"right": "split"}}),
        ):
            rna, protein = s.partner_groups(record, table)
            self.assertEqual((rna.tolist(), protein.tolist()), (["a", "a"], ["z", "x"]))
            for key, wrong in (("rows", [0, 2]), ("truth", [0, 1]), ("groups", ["x", "z"])):
                with patch.dict(result, {key: wrong}), self.assertRaises(ValueError):
                    s.partner_groups(record, table)
            with patch.dict(evidence, source={"groups.json": "changed"}), self.assertRaises(ValueError):
                s.partner_groups(record, table)

    def test_two_way_auroc_matches_repeated_rows(self):
        from execution.arcc.selective_correction import sensitivity

        rng = np.random.default_rng(8)
        rna = np.repeat(np.arange(20), 3)
        protein = np.arange(60) % 23
        y = np.arange(60) % 2
        panel = {
            arm: [dict(result=dict(truth=y, predictions=rng.integers(5, size=60)))
                  for _ in range(3)] for arm in ("D", "A1", "E")
        }
        pairs = [("D", "A1"), ("D", "E")]
        rows = sensitivity.two_way(panel, pairs, rna, protein, draws=50, seed=13)
        # Independent check using literal row replication and the primary rank scorer.
        rng = np.random.default_rng(13)
        expected = []
        for _ in range(50):
            rr = rng.choice(20, 20)
            pp = rng.choice(23, 23)
            ids = [i for r in rr for p in pp
                   for i in np.flatnonzero((rna == r) & (protein == p))]
            scores = {
                a: np.array([training.score("binding", y[ids], f["result"]["predictions"][ids])
                             for f in fits]) for a, fits in panel.items()
            }
            expected.append([(scores[a] - scores[b]).mean() for a, b in pairs])
        for i, row in enumerate(rows):
            self.assertEqual((row["RNA groups"], row["Protein groups"]), (20, 23))
            self.assertEqual(row["Two-way valid draws"], 50)
            np.testing.assert_allclose(row["Two-way 95%"], np.quantile(expected, [.025, .975], axis=0)[:, i])

    def test_two_way_withholds_unreliable_intervals(self):
        from execution.arcc.selective_correction import sensitivity

        y = np.arange(40) == 0
        panel = {arm: [dict(result=dict(truth=y, predictions=y))] * 3 for arm in ("D", "E")}
        def check(groups):
            return sensitivity.two_way(panel, [("D", "E")], np.arange(40), groups,
                                       draws=50, seed=42)[0]

        row = check(np.arange(40))
        self.assertTrue(0 < row["Two-way valid draws"] < 48)
        self.assertIsNone(row["Two-way 95%"])
        self.assertEqual(check(np.arange(40) % 19)["Two-way valid draws"], 0)
        with self.assertRaises(ValueError):
            check(np.arange(39))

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

    def test_independent_validation_cutoff(self):
        from shared_code.fusion.selective import report

        epoch = dict(validation=0.6, expected_validation_null=0.42,
                     validation_margins=[2, 1, 2, 3, 0])
        fit = dict(split="val", arm="T3", best_epoch=1, offset=2,
                   history=[dict(validation=0.5), epoch, dict(validation=0.6)],
                   result=dict(routes=[[None] * 3, [None] * 2]))
        check = report.verify_cutoff(fit)
        self.assertEqual(check["Rank"], 3)
        self.assertEqual(check["At or below cutoff"], 4)
        with self.assertRaisesRegex(ValueError, "Reconstructed cutoff"):
            report.verify_cutoff(dict(fit, offset=1))
        with self.assertRaises(ValueError):
            report.verify_cutoff(dict(fit, split="test"))
        with self.assertRaises(ValueError):
            report.verify_cutoff(dict(fit, best_epoch=2))
        for rate, expected in [(0, -1), (1, 3)]:
            epoch["expected_validation_null"] = rate
            check = report.verify_cutoff(dict(fit, offset=expected))
            self.assertEqual(check["Recomputed"], expected)
        epoch["validation_margins"].pop()
        with self.assertRaises(ValueError):
            report.verify_cutoff(fit)
        del epoch["validation_margins"]
        self.assertEqual(report.verify_cutoff(fit)["Status"], "Margins not recorded")

    def test_source_excludes_only_the_notebook_display_helper(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "Code/shared_code"
            shared.mkdir(parents=True)
            launcher = root / "run.py"
            launcher.write_text("v1")
            with patch.object(runner, "ROOT", root), patch.object(runner, "__file__", str(launcher)):
                baseline = runner.source()
                (shared / "notebook.py").write_text("display")
                self.assertEqual(runner.source(), baseline)
                (shared / "model.py").write_text("model")
                modified = runner.source()
                self.assertNotEqual(modified, baseline)
                launcher.write_text("v2")
                self.assertNotEqual(runner.source(), modified)

    def test_attention_computational_checks(self):
        from execution.arcc.selective_correction import check_attention

        data = fixture(True)
        data.labels[:4] = [1, 0, 0, 0]
        data.row = dict(enumerate(data.row(i) for i in data.indices["train"])).__getitem__
        trial = training.Trial(data, self.cfg, "cpu")
        result = check_attention.check(trial, (1, 2, 4), repeats=1)
        self.assertEqual(result["positive_weight"], 3)
        self.assertEqual(sorted(result["training_rows"]), data.indices["train"])
        self.assertEqual(len(result["measurements"]), 3)

    def test_query_norm_logging_preserves_predictions(self):
        from shared_code.fusion.selective import report

        trial = training.Trial(fixture(True), self.cfg, "cpu")
        for arm in ("D", "E"):
            net = trial.build(arm)
            if arm == "E":
                net.random_rates = {"P": {"R": 1}, "R": {"P": 1}}
            original = trial.evaluate(net, "val")
            logged = trial.evaluate(net, "val", record_norms=True)
            norms = logged.pop("query_norms")
            self.assertEqual(original, logged)
            rows, spans = trial.load(logged["rows"], "val", arm)
            for row, cuts, values in zip(rows, spans, norms, strict=True):
                z = net.normalize(row)
                expected = [float(z[m][a:b].norm()) for m in net.queries for a, b in cuts[m]]
                np.testing.assert_allclose(values, expected)
            self.assertEqual(len(report.block_effects(dict(
                result=dict(logged, query_norms=norms), identity=dict(widths=trial.widths)
            ))), 20)

    def test_route_supplements(self):
        from shared_code.fusion.selective import report

        # E records the selected cost twice. Dense attention would use 2*3*2 pairs.
        routes = [["R", 1, 2, [["P", 0]], 4, 4., 4], ["R", 1, 1, [], 0, 0., 0],
                  ["P", 2, 2, [["R", 1]], 2, 2., 2]]
        result = dict(rows=[9], routes=[routes], query_norms=[[8., 1., 0.]])
        fit = dict(identity=dict(widths={"R": 2, "P": 2}, settings=dict(seed=0)),
                   history=[dict(expected_validation_null=0.35)], best_epoch=0,
                   training_counts={"R": {"NULL": 1, "P": 2}, "P": {"R": 1}}, result=result)
        effects = report.block_effects(fit)
        overall, rna, protein = report.route_summary(fit, effects)
        self.assertEqual(overall["Reduction (%)"], 50)
        self.assertEqual(overall["Training NULL"], 0.25)
        self.assertEqual(overall["Validation target"], 0.35)
        self.assertIsNone(rna["Validation target"])
        self.assertEqual(overall["Inference NULL"], 1/3)
        self.assertEqual(rna["Mean RMS"], 1)
        self.assertEqual(rna["Mean relative norm"], 0.25)
        self.assertIsNone(protein["Mean relative norm"])
        del result["query_norms"]
        old = next(report.route_summary(fit, report.block_effects(fit)))
        self.assertIsNone(old["Mean relative norm"])
        self.assertEqual(old["Mean RMS"], overall["Mean RMS"])

    def test_agreement_excludes_null_and_conditions_on_candidates(self):
        from shared_code.fusion.selective import report

        def routes(choices):
            return {(i, "R", 0): dict(layout=(("P", 2 if i < 4 else 3),), length=2,
                                      choice=() if j is None else (("P", j),))
                    for i, j in enumerate(choices)}

        left = routes([0, 0, 1, 1, 0, None, None])
        right = routes([0, 1, 0, 1, 0, None, 1])
        row = next(report.active_agreement({0: left, 1: right}))
        self.assertEqual(row["Activity agreement"], 6/7)
        self.assertEqual(row["Both active"], 5)
        self.assertEqual(row["Active agreement"], 3/5)
        self.assertEqual(row["Expected by chance"], 3/5)
        self.assertEqual(row["Adjusted agreement"], 0)
        for choice in (None, 0):
            fixed = routes([choice] * 7)
            self.assertIsNone(next(report.active_agreement({0: fixed, 1: fixed}))["Adjusted agreement"])
        with self.assertRaises(ValueError):
            list(report.active_agreement({0: left, 1: routes([1])}))

    def test_d_validation_record(self):
        import json
        from shared_code.fusion.selective import report

        trial = training.Trial(fixture(True), self.cfg, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            runner.run(trial, folder, "D", {}, "fit")
            record = json.loads((folder / "D.json").read_text())
        checked = report.verify_cutoff(record)
        self.assertEqual(checked["Status"], "Verified")
        self.assertEqual(checked["Blocks"], 20)
        with self.assertRaises(ValueError):
            report.verify_cutoff(dict(record, split="test"))
        with self.assertRaisesRegex(ValueError, "Reconstructed cutoff"):
            report.verify_cutoff(dict(record, offset=record["offset"] + 1))
        epoch = record["history"][record["best_epoch"]]
        epoch["validation_null_probabilities"][0] = 1.
        with self.assertRaisesRegex(ValueError, "disagree"):
            report.verify_cutoff(record)

    def test_saved_validation_margins(self):
        from shared_code.fusion.selective import report

        trial = training.Trial(fixture(), self.cfg, "cpu")
        for arm in ("T3", "T4"):
            net = trial.build(arm)
            captured = []
            probabilities = []
            rate = trial.calibrate(net, capture=captured, capture_probabilities=probabilities)
            margins = torch.cat(captured).tolist()
            self.assertEqual(len(margins), 8)
            epoch = dict(validation=0.5, expected_validation_null=rate, validation_margins=margins)
            fit = dict(split="val", arm=arm, offset=float(net.offset), best_epoch=0,
                       history=[epoch], result=dict(routes=[[None] * 2 for _ in range(4)]))
            self.assertEqual(report.verify_cutoff(fit)["Status"], "Cutoff only")
            epoch["validation_null_probabilities"] = probabilities
            checked = report.verify_cutoff(fit)
            self.assertEqual(checked["Status"], "Verified")
            self.assertAlmostEqual(checked["Recomputed target"], rate)
            probabilities[0] = 1.0 if probabilities[0] < 0.5 else 0.0
            with self.assertRaisesRegex(ValueError, "saved target"):
                report.verify_cutoff(fit)
            probabilities.pop()
            with self.assertRaisesRegex(ValueError, "Invalid validation"):
                report.verify_cutoff(fit)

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
