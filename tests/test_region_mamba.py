"""Checks on the Coupled Mamba arms of the full-transcript half-life and efficiency study."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))

from shared_code.fusion import coupled_mamba, region_training as study  # noqa: E402

SETTINGS = {"projection_width": 600, "scorer_width": 600, "n_heads": 8, "dropout": 0.1,
            "projection_activation": "tanh", "projection_norm": "none",
            "update_norm": "none", "control_bottleneck": 1}
WIDTHS = {"rna": 640, "prot": 320}


def batch_of(rows=2, length=12, coding=(2, 9), real=None):
    torch.manual_seed(0)
    masks = {name: torch.ones(rows, length, dtype=torch.bool) for name in WIDTHS}
    region = torch.zeros(rows, length, dtype=torch.bool)
    region[:, coding[0]:coding[1]] = True
    if real is not None:
        masks["rna"][0, real:] = False
    return SimpleNamespace(
        streams={name: torch.randn(rows, length, width) for name, width in WIDTHS.items()},
        masks=masks, region=region)


class RegionMambaPanelTests(unittest.TestCase):
    def test_the_recurrence_arms_are_additional_and_change_no_existing_panel(self):
        core = study.fit_panel()
        optional = study.fit_panel(include_optional=True)
        with_mamba = study.fit_panel(include_mamba=True)
        added = [spec for spec in with_mamba if spec not in core]
        # Every earlier spec is still there, in the order it was in; only new ones joined.
        self.assertEqual(tuple(spec for spec in with_mamba if spec not in added), core)
        self.assertEqual(set(core) - set(optional), set())
        self.assertEqual(len(added), 8)
        self.assertEqual({spec.grid for spec in added}, {study.MAMBA_GRID})
        self.assertEqual({spec.rna_encoder for spec in added}, {"rnafm", "rinalmo"})
        self.assertEqual({(spec.method, spec.mask) for spec in added}, set(study.MAMBA))
        for panel in ("focused", "expanded"):
            with self.assertRaisesRegex(ValueError, "without optional or Mamba"):
                study.fit_panel(panel_scope=panel, include_mamba=True)

    def test_every_recurrence_arm_names_a_design_the_reference_study_declared(self):
        self.assertEqual(set(study.MAMBA_DESIGNS), set(coupled_mamba.DESIGNS))
        self.assertEqual(study.MAMBA_STREAMS, ("rna", "prot"))
        for spec in study.fit_panel(include_mamba=True):
            if spec.method in study.MAMBA_DESIGNS:
                self.assertIn(spec.key.split("__")[2], coupled_mamba.DESIGNS)


class RegionMambaModelTests(unittest.TestCase):
    def model(self, method):
        torch.manual_seed(1)
        return study.RegionModel(WIDTHS, method, SETTINGS, 100).eval()

    def test_each_design_predicts_one_value_per_transcript(self):
        for method in study.MAMBA_DESIGNS:
            prediction, aux = self.model(method)(batch_of())
            self.assertEqual(tuple(prediction.shape), (2, 1))
            self.assertTrue(torch.isfinite(prediction).all())
            self.assertEqual(aux, {})

    def test_the_readout_is_the_studys_own_shared_width_and_head(self):
        model = self.model("coupled_mamba")
        self.assertEqual(model.fusion.out_width, SETTINGS["projection_width"])
        self.assertEqual(model.mix.out_features, SETTINGS["projection_width"])
        # The region indicator is an input of the final mix, as it is for concat_mask.
        self.assertEqual(model.mix.in_features, SETTINGS["projection_width"] + 1)
        self.assertEqual(model.fusion.modalities, study.MAMBA_STREAMS)

    def test_coupling_changes_the_prediction_without_changing_the_parameter_count(self):
        coupled, uncoupled = self.model("coupled_mamba"), self.model("uncoupled_mamba")
        self.assertEqual(sum(p.numel() for p in coupled.parameters()),
                         sum(p.numel() for p in uncoupled.parameters()))
        batch = batch_of()
        self.assertFalse(torch.allclose(coupled(batch)[0], uncoupled(batch)[0]))
        self.assertTrue(coupled.fusion.COUPLED)
        self.assertFalse(uncoupled.fusion.COUPLED)
        self.assertEqual(coupled.fusion.LAYERS, uncoupled.fusion.LAYERS)
        self.assertEqual(self.model("mamba_bottleneck").fusion.LAYERS, 0)

    def test_positions_outside_the_transcript_cannot_change_a_prediction(self):
        model = self.model("coupled_mamba")
        batch = batch_of(real=7)
        prediction = model(batch)[0]
        for name in WIDTHS:
            batch.streams[name][0, 7:] += 100.0
        torch.testing.assert_close(model(batch)[0], prediction, rtol=1e-4, atol=1e-5)

    def test_the_protein_stream_is_read_only_where_the_transcript_codes(self):
        model = self.model("coupled_mamba")
        batch = batch_of()
        prediction = model(batch)[0]
        batch.streams["prot"][:, 9:] += 100.0
        torch.testing.assert_close(model(batch)[0], prediction, rtol=1e-4, atol=1e-5)
        batch.streams["prot"][:, 3] += 100.0
        self.assertFalse(torch.allclose(model(batch)[0], prediction))

    def test_the_counted_parameters_are_the_built_ones(self):
        config = SimpleNamespace(entropy_lambda=0, channels=100, seed=0, batch_size=32)
        for spec in study.fit_panel(include_mamba=True):
            if spec.method not in study.MAMBA_DESIGNS:
                continue
            streams = SimpleNamespace(spec=spec, widths=WIDTHS)
            counted = study._parameter_counts(streams, config, SETTINGS)
            built = sum(p.numel() for p in
                        study.RegionModel(WIDTHS, spec.method, SETTINGS, 100).parameters())
            self.assertEqual(counted["total"], built, spec.key)

    def test_an_unknown_method_is_still_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "Unknown A6 method"):
            study.RegionModel(WIDTHS, "interleaved_mamba", SETTINGS, 100)

    def test_training_mode_recomputes_the_scan_and_reaches_every_parameter(self):
        model = study.RegionModel(WIDTHS, "coupled_mamba", SETTINGS, 100).train()
        model(batch_of())[0].sum().backward()
        missing = [name for name, parameter in model.named_parameters()
                   if parameter.requires_grad and parameter.grad is None]
        self.assertEqual(missing, [])


class CoupledMambaStreamSelectionTests(unittest.TestCase):
    """The reference study's three streams are unchanged by the two-stream use."""

    def test_the_default_is_still_the_three_codon_streams(self):
        for design, made in coupled_mamba.DESIGNS.items():
            model = made({"dna": 16, "rna": 24, "prot": 32})
            self.assertEqual(model.modalities, coupled_mamba.MODALITIES)
            self.assertEqual(sorted(model.project), sorted(coupled_mamba.MODALITIES))
            self.assertEqual(
                sum(p.numel() for p in model.parameters()),
                coupled_mamba.declared_parameters(design, {"dna": 16, "rna": 24, "prot": 32})
                ["total"])

    def test_a_named_stream_without_a_width_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no input width for \\['dna'\\]"):
            coupled_mamba.CoupledMambaFusion({"rna": 8}, modalities=("rna", "dna"))
        with self.assertRaisesRegex(ValueError, "each one once"):
            coupled_mamba.CoupledMambaFusion({"rna": 8}, modalities=("rna", "rna"))
        with self.assertRaisesRegex(ValueError, "is not one of"):
            coupled_mamba.declared_parameters("interleaved_mamba", {"rna": 8})

    def test_two_streams_run_the_same_scan_and_reach_every_parameter(self):
        torch.manual_seed(2)
        model = coupled_mamba.CoupledMambaFusion({"rna": 8, "prot": 12}, out_width=16,
                                                 modalities=("rna", "prot")).train()
        mask = torch.ones(2, 7, dtype=torch.bool)
        mask[1, 5:] = False
        fused, aux = model({"rna": torch.randn(2, 7, 8), "prot": torch.randn(2, 7, 12)}, mask)
        self.assertEqual(tuple(fused.shape), (2, 7, 16))
        # Masked positions leave the fusion at zero, as they do for three streams.
        self.assertTrue(torch.equal(fused[1, 5:], torch.zeros(2, 16)))
        self.assertEqual(aux, {})
        fused.sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))


if __name__ == "__main__":
    unittest.main()
