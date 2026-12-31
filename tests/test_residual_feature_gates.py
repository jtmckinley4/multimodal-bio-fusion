"""Synthetic contracts only. No data access, optimizer steps or experiment runs."""
from pathlib import Path
from dataclasses import asdict
from tempfile import TemporaryDirectory
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from shared_code.fusion import blf, train
from shared_code.fusion.residual_gates import diagnostics as diag, panel, results
from shared_code.fusion.residual_gates.visualize_mgelu import GateStudy


class ResidualGateTests(unittest.TestCase):
    def setUp(self):
        self.dims = {"dna": 3, "rna": 4, "prot": 2}
        self.x = {k: torch.randn(2, 8, w) for k, w in self.dims.items()}
        self.mask = torch.arange(8)[None, :] < torch.tensor([[6], [8]])

    def build(self, v):
        torch.manual_seed(13)
        return blf.BioLangFusion(self.dims, panel.DESIGNS[v], 3, channels=4, tconv="equation")

    def test_centered_context_mean_and_gradient(self):
        def row(n, dna):
            return ({"dna": torch.randn(dna, 3), "rna": torch.randn(3*n, 4),
                     "prot": torch.randn(n, 2)}, n, 0)
        # Odd trim, missing last DNA position, padding and unequal batch sizes.
        batches = [blf.collate([row(5, 3), row(8, 4)]), blf.collate([row(7, 3)])]
        model = self.build(panel.CENTERED)
        baseline = self.build("context_mgelu")
        torch.testing.assert_close(model.fusion.layer.state_dict(), baseline.fusion.layer.state_dict())
        torch.testing.assert_close(model.head.state_dict(), baseline.head.state_dict())
        with self.assertRaisesRegex(ValueError, "training rows"):
            model(batches[0])
        loader = torch.utils.data.DataLoader(batches, batch_size=None)
        rng = torch.get_rng_state()
        with patch.object(blf, "loader", return_value=loader) as read:
            model.fusion.router_center.prepare("fixture", model.grid, 2)
            read.assert_called_once_with("fixture", "train", batch_size=2, shuffle=False)
        torch.testing.assert_close(torch.get_rng_state(), rng)
        def direct():
            rows = []
            for batch in batches:
                grid, mask = diag.place(model, batch)
                rows.append(torch.cat([grid[m] for m in panel.ORDER], -1)[mask])
            return torch.cat(rows).mean(0)
        torch.testing.assert_close(diag.router_mean(model), direct())
        with torch.no_grad():
            model.grid.dna_upsample.weight.add_(0.3)
            model.grid.dna_upsample.bias.add_(0.4)
        mu = diag.router_mean(model)
        torch.testing.assert_close(mu, direct())
        params = tuple(model.grid.parameters())
        torch.testing.assert_close(torch.autograd.grad(mu.sum(), params),
                                   torch.autograd.grad(direct().sum(), params))
        restored = self.build(panel.CENTERED).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(diag.router_mean(restored), mu)
        self.assertIn((panel.CENTERED, "context_mgelu"), results.CONTRASTS)
        self.assertNotEqual(results.tag("ecoli_proteins", panel.CENTERED, 0),
                            results.tag("ecoli_proteins", "context_mgelu", 0))

    @torch.no_grad()
    def test_centered_router_only_and_replay(self):
        batch = blf.collate([({"dna": torch.randn(4, 3), "rna": torch.randn(3*n, 4),
                               "prot": torch.randn(n, 2)}, n, i) for i, n in enumerate((5, 8))])
        model = self.build(panel.CENTERED).eval()
        layer = model.fusion.layer
        center = model.fusion.router_center
        center.positions.fill_(10)
        center.fixed_mean.fill_(0.75)
        grid, mask = diag.place(model, batch)
        joint = torch.cat([grid[m] for m in panel.ORDER], -1)
        h = (joint - diag.router_mean(model)).masked_fill(~mask[..., None], 0.)
        expected = []
        for m in panel.ORDER:
            layer.scales[m].fill_(0.5)
            gate = layer.gates[m]
            logits = gate.activation.router(h.transpose(1, 2)).transpose(1, 2)
            raw = gate.activation._evaluate(gate.score(joint), logits)
            expected.append(grid[m] * (1 + 0.5*raw))
            stats = diag.mixture(layer, m, grid, mask, diag.router_mean(model))
            self.assertAlmostEqual(stats["weight_1"], logits.softmax(-1)[mask][:, 0].mean().item(), places=6)
        scores = model(batch)[0]
        torch.testing.assert_close(scores, model.head(torch.cat(expected, -1), mask))
        labels = batch.labels.numpy()
        pred = scores.argmax(1).numpy()
        fit = SimpleNamespace(config={"batch_size": 2}, val_score=float(np.mean(pred == labels)),
                              extra_fields={"validation": {"truth": labels, "prediction": pred}})
        details = {}
        with patch.object(blf, "loader", return_value=[batch]):
            diag.inspect_validation(model, SimpleNamespace(key="fixture", task="classification"),
                                    fit, "cpu", GateStudy(), details=details)
        self.assertEqual(len(details["summaries"]), 3)
        self.assertEqual(set(details["profiles"]), set(panel.ORDER))

    def test_common_initialization_and_gradients(self):
        self.assertEqual(len(panel.PANEL), 10)
        self.assertEqual(len(set(panel.DESIGNS.values())), 11)
        baseline = self.build("masked_concat")
        reference = self.build("gelu").fusion.layer
        for x in self.x.values():
            x[~self.mask] = float("nan")
        joined = torch.cat(list(self.x.values()), -1).masked_fill(~self.mask[..., None], 0)
        for v in panel.PANEL:
            with self.subTest(variant=v):
                model = self.build(v)
                torch.testing.assert_close(model.grid.state_dict(), baseline.grid.state_dict())
                torch.testing.assert_close(model.head.state_dict(), baseline.head.state_dict())
                y, aux = model.fusion(self.x, self.mask)
                self.assertEqual(aux, {})
                torch.testing.assert_close(y, joined, rtol=0, atol=0)
                layer = model.fusion.layer
                if layer is None:
                    continue
                y.sum().backward()
                for m, gate in layer.gates.items():
                    torch.testing.assert_close(gate.score.state_dict(), reference.gates[m].score.state_dict())
                    self.assertEqual(gate.score.weight.grad.abs().sum(), 0)
                    self.assertTrue(torch.isfinite(layer.scales[m].grad))
                    with torch.no_grad():
                        layer.scales[m].fill_(0.3)
                model.zero_grad()
                model.fusion(self.x, self.mask)[0].sum().backward()
                for gate in layer.gates.values():
                    self.assertGreater(gate.score.weight.grad.abs().sum(), 0)

    @torch.no_grad()
    def test_replay_and_disable(self):
        streams = SimpleNamespace(key="fixture", task="classification")
        batch = blf.collate([({"dna": torch.randn(5,3), "rna": torch.randn(3*n,4),
                              "prot": torch.randn(n,2)}, n, i) for i,n in enumerate((6,8))])
        for v in panel.VARIANTS:
            model = self.build(v).eval()
            for scale in model.fusion.layer.scales.values():
                scale.fill_(0.5)
            fitted = model(batch)[0].argmax(1).tolist()
            fit = SimpleNamespace(config={"batch_size": 2}, val_score=float(np.mean(np.array(fitted)==[0,1])),
                                  extra_fields={"validation":{"truth":[0,1],"prediction":fitted}})
            study = GateStudy() if v in diag.GAUSSIAN else None
            with patch.object(blf, "loader", return_value=[batch]):
                rows, effects = diag.inspect_validation(model, streams, fit, "cpu", study)
            self.assertEqual(len(effects), 5)
            self.assertEqual(model(batch)[0].argmax(1).tolist(), fitted)
            self.assertEqual(effects[-1]["score"], float(np.mean(
                self.build("masked_concat").eval()(batch)[0].argmax(1).numpy()==[0,1])))
            for row in diag.summarize(rows):
                self.assertEqual(row["n"], 14*self.dims[row["modality"]])
                if study is not None:
                    self.assertTrue(1 <= row["effective_components"] <= 3.00001)
                    self.assertTrue(study.groups)

    @torch.no_grad()
    def test_mean_intervention_and_profiles(self):
        def batch(n, label):
            return ({"dna": torch.randn(5, 3), "rna": torch.randn(3*n, 4),
                     "prot": torch.randn(n, 2)}, n, label)
        training = [blf.collate([batch(6, 0), batch(8, 1)]), blf.collate([batch(7, 2)])]
        val = blf.collate([batch(8, 1), batch(6, 0)])
        streams = SimpleNamespace(key="fixture", task="classification")
        for v in panel.VARIANTS:
            model = self.build(v).eval()
            layer = model.fusion.layer
            for scale in layer.scales.values():
                scale.fill_(.4)
            fitted = model(val)[0].argmax(1).numpy()
            fit = SimpleNamespace(config={"batch_size": 2}, val_score=float(np.mean(fitted==[1,0])),
                                  extra_fields={"validation":{"truth":[1,0],"prediction":fitted}})
            details = {}
            with patch.object(blf, "loader", side_effect=[training, [val]]) as loader:
                _, effects = diag.inspect_validation(model, streams, fit, "cpu", details=details)
            self.assertEqual([c.args[1] for c in loader.call_args_list], ["train", "val"])
            self.assertEqual(len(effects), 6)
            self.assertEqual(len(details["overlap"]), 9 if v in diag.GAUSSIAN else 0)
            expected = {m: [] for m in panel.ORDER}
            for b in training:
                x, valid = panel.aligned(*diag.place(model, b))
                _, g = layer(x, valid, return_gates=True)
                for m in panel.ORDER:
                    expected[m].append(g[m][valid[m]].flatten())
            grid, mask = diag.place(model, val)
            parts = []
            for r in details["summaries"]:
                m = r["modality"]
                avg = torch.cat(expected[m]).double().mean().item()
                self.assertAlmostEqual(avg, r["training_mean"])
                parts.append(grid[m].masked_fill(~mask[...,None], 0.) * (1 + .4*avg))
                self.assertEqual(details["profiles"][m][0].shape, (401,))
                self.assertAlmostEqual(sum(r[k] for k in ("between_sequences", "between_features",
                    "sequence_feature", "within_sequence")), r["gate_sd"]**2)
            constant = model.head(torch.cat(parts, -1), mask).argmax(1).numpy()
            np.testing.assert_array_equal(constant, details["predictions"]["training_mean"])
            np.testing.assert_array_equal(model(val)[0].argmax(1).numpy(), fitted)

    def test_variance_masks_and_batches(self):
        # Two sequences with lengths 2 and 1, channel offsets +/-1, position offsets +/-2.
        state = {}
        for x, mask in [([[-3,-1],[1,3]], [True,True]), ([[2,4],[90,91]], [True,False])]:
            diag.accumulate_variation(state, {m:torch.tensor([x],dtype=torch.float32) for m in panel.ORDER},
                                      {m:torch.tensor([mask]) for m in panel.ORDER})
        parts = diag.variance_parts(state["dna"], np.std([-3,-1,1,3,2,4]))
        np.testing.assert_allclose(list(parts.values()), [2,1,0,8/3], atol=1e-12)
        with self.assertRaises(ValueError):
            diag.variance_parts(state["dna"], 0.)

    def test_curve_overlap_and_intervals(self):
        bc = list(diag.gaussian_overlap([0,0,8], [1,1,1], [.3,.3,.4]))
        self.assertEqual(bc[0]["affinity"], 1.)
        self.assertAlmostEqual(bc[1]["affinity"], np.exp(-8))
        runs = {s: dict(truth=np.zeros(4), predictions={"none":np.zeros(4),
                        "training_mean":np.array([1,1,0,0])},
                        profiles={m: (np.ones(3)*s,np.ones(3)) for m in panel.ORDER}) for s in range(3)}
        distances = list(diag.curve_distances(runs))
        self.assertEqual(len(distances), 9)
        self.assertEqual(distances[0]["gate_rmse"], 1.)
        self.assertEqual(distances[0]["multiplier_rmse"], 0.)
        groups = np.array([0,0,1,1])
        row = diag.intervention_intervals(runs, "classification", groups, draws=50)[0]
        self.assertEqual((row["groups"], row["difference"], row["valid_draws"]), (2,.5,50))
        self.assertEqual(diag.intervention_intervals({0:runs[0]}, "classification", groups), [])
        runs[1]["truth"][0] = 1
        with self.assertRaises(AssertionError):
            diag.intervention_intervals(runs, "classification", groups)

    def test_paired_matching(self):
        def fit(p):
            return SimpleNamespace(extra_fields={"validation":{"truth":[0,1],"prediction":p},
                "identity":{"inputs":{"targets":{"task":"classification"}}}}, val_score=float(p[1]))
        saved = {"masked_concat":{i:fit([0,0]) for i in range(3)}, "gelu":{0:fit([0,1])}}
        self.assertEqual(results.compare(saved), [])
        saved["gelu"].update({1:fit([0,1]),2:fit([0,1])})
        self.assertEqual(results.compare(saved, draws=20)[0]["difference"], .5)
        saved["gelu"][1].extra_fields["validation"]["truth"].reverse()
        with self.assertRaises(ValueError):
            results.compare(saved, draws=20)

    def test_sequence_exposure_and_order(self):
        rows = pd.DataFrame(dict(sequence=["AU", "TA", "AT", "TA", "AA", "AA"],
                                 length=[2]*6, Split=["train", "val"] + ["test"]*4))
        ri = results.run_identity
        inputs = {"rows": ri._rows_record(rows, ("sequence", "length")),
                  "splits": {s: ri.array_record(np.flatnonzero(rows.Split == s), np.int64)
                             for s in ("train", "val", "test")}}
        groups, unseen, audit = results.sequence_groups(rows, "test", inputs)
        self.assertEqual(groups.tolist(), ["AT", "TA", "AA", "AA"])
        self.assertEqual(unseen.tolist(), [2, 3])
        self.assertEqual(audit["shared_with_train"], 1)
        self.assertEqual(audit["unseen_sequences"], 1)
        with self.assertRaises(ValueError):
            results.sequence_groups(rows.iloc[::-1], "test", inputs)
        with self.assertRaises(ValueError):
            results.sequence_groups(rows.assign(Split="val"), "test", inputs)

    def test_clustered_errors_and_subset(self):
        def fits(pred):
            return {s: SimpleNamespace(extra_fields={"validation": {"truth": [0]*4, "prediction": pred},
                      "identity": {"inputs": {"targets": {"task": "classification"}}}}, val_score=.5)
                    for s in results.SEEDS}
        saved = {"masked_concat": fits([1, 0, 0, 1]), "mgelu": fits([0, 1, 0, 2])}
        groups = np.array(["a", "a", "b", "c"])
        r = results.compare(saved, groups=groups, draws=20)[0]
        self.assertEqual((r["wins"], r["groups"], r["ci_low"], r["ci_high"]), (0, 3, 0, 0))
        self.assertEqual(r["errors"][0], dict(fixed=1, introduced=1, both_correct=1, both_wrong=1))
        sub = results.compare(saved, rows=[0, 2], groups=groups, draws=20)[0]
        self.assertEqual((sub["wins"], sub["groups"], sub["difference"]), (3, 2, .5))
        self.assertEqual(sub["seed_differences"], [.5]*3)

    def test_screening(self):
        rule = results.decision
        self.assertTrue(rule(.025, .001, .04, .025).startswith("Advance"))
        self.assertIn("meets minimum", rule(.030, .025, .04, .025))
        self.assertIn("uncertain", rule(.010, 0, .02, .010))
        self.assertEqual(rule(.008, .001, .009, .010), "Useful gain excluded")
        self.assertEqual(rule(.008, .001, .009, None), "Positive difference")
        self.assertEqual(rule(.015, None, None, .010), "Interval unavailable")

    def test_undefined_spearman_draws(self):
        def fits(pred):
            return {s: SimpleNamespace(extra_fields={"validation": {"truth": [0, 1], "prediction": pred},
                      "identity": {"inputs": {"targets": {"task": "regression"}}}}, val_score=1.)
                    for s in results.SEEDS}
        from scipy.stats import ConstantInputWarning
        with self.assertWarns(ConstantInputWarning):
            r = results.compare({"mgelu": fits([0, 1]), "gelu": fits([1, 0])}, draws=20)[0]
        self.assertLess(r["valid_draws"], 20)
        self.assertIsNone(r["ci_low"])
        self.assertNotIn("errors", r)

    def test_saved_record_and_target_guard(self):
        from test_run_identity import IdentityTests
        fixture = IdentityTests()
        fixture.setUp()
        fixture.rows["Split"] = ["train", "val", "val", "test"]
        cfg = results.config(0)
        key, variant = "mrna_stability", panel.DESIGNS["mgelu"]
        identity = fixture.make(benchmark=key, config=cfg, variant=variant)
        fit = train.Result(variant, key, asdict(cfg), 1, 0, val_score=1., test_score=0., seconds=1.)
        fit.extra_fields.update(identity=identity, validation={"truth":[2.,3.],"prediction":[1.,2.]})
        with TemporaryDirectory() as directory:
            path = Path(directory) / (results.tag(key, "mgelu", 0) + ".json")
            fit.save(path)
            self.assertEqual(results.read_panel(directory, key)["mgelu"][0].variant, variant)
            fit.extra_fields["validation"]["truth"].reverse()
            fit.save(path)
            with self.assertRaises(ValueError):
                results.read_panel(directory, key)
