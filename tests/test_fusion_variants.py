"""Check the fusion variants asked for on the December 1 deck, on small tensors.

Each variant is meant to differ from an existing design in one stated way. These checks assert
that one way, and that every variant can be built, trained and saved by name.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared_code.fusion import coupled_mamba as CM, fusion_variants as FV, heads, train  # noqa: E402
import test_fusion_model  # noqa: E402  (its stub cache, built with the real shard writer)

WIDTHS = {"dna": 12, "rna": 9, "prot": 6}
CODONS, AT = 12, 5


def random_streams(batch, codons, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {m: torch.randn(batch, codons, w, generator=generator) for m, w in WIDTHS.items()}


def build(name):
    torch.manual_seed(0)
    return heads.FUSIONS[name](WIDTHS).eval()


def change_after_moving_one_codon(model):
    streams = random_streams(1, CODONS)
    moved = {m: s.clone() for m, s in streams.items()}
    for m in moved:
        moved[m][:, AT] += 5.0
    mask = torch.ones(1, CODONS, dtype=torch.bool)
    with torch.no_grad():
        return (model(moved, mask)[0] - model(streams, mask)[0]).abs().amax(dim=-1)[0]


class RegistrationTests(unittest.TestCase):
    def test_every_variant_is_reachable_by_name_beside_the_original_designs(self):
        self.assertEqual(set(FV.VARIANTS), {
            "coupled_mamba_state64", "coupled_mamba_layers3", "coupled_mamba_bidirectional",
            "coupled_mamba_width256", "coupled_mamba_width512", "coupled_mamba_state128",
            "projected_concat", "normalized_concat", "gelu_gate",
            "projected_concat_512", "projected_concat_600"})
        for name, design in FV.VARIANTS.items():
            self.assertIs(heads.FUSIONS[name], design)
        self.assertEqual(set(CM.DESIGNS), {"coupled_mamba", "uncoupled_mamba", "mamba_bottleneck"})

    def test_the_swept_recurrence_arms_move_one_argument_each(self):
        """The December 9 arms: hidden width 256 and 512, state size 128.

        Each is the December 1 recurrence with one constructor argument changed, so a score
        difference is attributable to that argument. The two December 1 arms keep their own
        classes and keys, so their fits still match the keys that produced them.
        """
        self.assertEqual(set(FV.MAMBA_SWEEP),
                         {"coupled_mamba_width256", "coupled_mamba_width512",
                          "coupled_mamba_state128"})
        for name, settings in FV.MAMBA_SWEEP.items():
            with self.subTest(name=name):
                self.assertEqual(len(settings), 1)
                built = sum(p.numel() for p in heads.FUSIONS[name](WIDTHS).parameters())
                declared = CM.declared_parameters("coupled_mamba", WIDTHS, **settings)["total"]
                self.assertEqual(built, declared)

    def test_the_swept_arms_are_larger_than_the_default_and_differ_from_each_other(self):
        default = sum(p.numel() for p in heads.FUSIONS["coupled_mamba"](WIDTHS).parameters())
        sizes = {n: sum(p.numel() for p in heads.FUSIONS[n](WIDTHS).parameters())
                 for n in FV.MAMBA_SWEEP}
        self.assertEqual(len(set(sizes.values())), len(sizes), f"arms collide: {sizes}")
        for name, size in sizes.items():
            with self.subTest(name=name):
                self.assertGreater(size, default)
        self.assertGreater(sizes["coupled_mamba_width512"], sizes["coupled_mamba_width256"])

    def test_the_december_one_arms_are_unchanged(self):
        self.assertIs(FV.VARIANTS["coupled_mamba_state64"], FV.CoupledMambaState64)
        self.assertIs(FV.VARIANTS["coupled_mamba_layers3"], FV.CoupledMambaThreeLayers)
        self.assertEqual(FV.CoupledMambaThreeLayers.LAYERS, FV.PAPER_LAYERS)

    def test_every_variant_returns_the_shared_width_and_zeroes_padding(self):
        streams = random_streams(2, CODONS)
        mask = torch.ones(2, CODONS, dtype=torch.bool)
        mask[1, 7:] = False
        for name in FV.VARIANTS:
            with torch.no_grad():
                fused, _ = build(name)(streams, mask)
            self.assertEqual(tuple(fused.shape), (2, CODONS, heads.SHARED_WIDTH), name)
            self.assertEqual(float(fused[1, 7:].abs().max()), 0.0, name)
            self.assertTrue(bool(torch.isfinite(fused).all()), name)


class CoupledMambaVariantTests(unittest.TestCase):
    def test_the_state_variant_changes_the_state_size_and_nothing_else(self):
        base, variant = build("coupled_mamba"), build("coupled_mamba_state64")
        self.assertEqual({block.d_state for layer in base.layers for block in layer.values()}, {16})
        self.assertEqual({block.d_state for layer in variant.layers for block in layer.values()}, {64})
        self.assertEqual(len(variant.layers), len(base.layers))

    def test_the_depth_variant_has_three_layers_and_the_same_state_size(self):
        base, variant = build("coupled_mamba"), build("coupled_mamba_layers3")
        self.assertEqual((len(base.layers), len(variant.layers)), (2, 3))
        self.assertEqual({block.d_state for layer in variant.layers for block in layer.values()}, {16})

    def test_reversing_real_positions_twice_returns_the_input_and_keeps_padding(self):
        x = torch.arange(2 * 6 * 1, dtype=torch.float32).reshape(2, 6, 1)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
        flipped = FV.reverse_real_positions(x, mask)
        self.assertEqual(flipped[0, :, 0].tolist(), [5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(flipped[1, :, 0].tolist(), [8.0, 7.0, 6.0, 9.0, 10.0, 11.0])
        self.assertTrue(torch.equal(FV.reverse_real_positions(flipped, mask), x))

    def test_only_the_bidirectional_variant_lets_a_codon_see_downstream(self):
        for name in ("coupled_mamba", "coupled_mamba_state64", "coupled_mamba_layers3"):
            self.assertEqual(float(change_after_moving_one_codon(build(name))[:AT].max()), 0.0, name)
        change = change_after_moving_one_codon(build("coupled_mamba_bidirectional"))
        self.assertGreater(float(change[:AT].min()), 1e-6)
        self.assertGreater(float(change[AT + 1:].min()), 1e-6)

    def test_the_bidirectional_variant_has_a_second_stack_of_the_same_size(self):
        base, variant = build("coupled_mamba"), build("coupled_mamba_bidirectional")
        count = lambda module: sum(p.numel() for p in module.parameters())  # noqa: E731
        self.assertEqual(count(variant.backward_layers), count(variant.layers))
        self.assertEqual(count(variant) - count(base), count(base.layers))

    def test_padding_cannot_reach_a_real_codon_in_either_direction(self):
        model = build("coupled_mamba_bidirectional")
        short = random_streams(1, 7)
        padded = {m: torch.cat([s, torch.randn(1, 5, s.shape[-1])], dim=1) for m, s in short.items()}
        mask = torch.zeros(1, 12, dtype=torch.bool)
        mask[:, :7] = True
        with torch.no_grad():
            alone = model(short, torch.ones(1, 7, dtype=torch.bool))[0]
            beside = model(padded, mask)[0][:, :7]
        self.assertLess(float((alone - beside).abs().max()), 1e-5)


class ConcatenationAndGateTests(unittest.TestCase):
    def test_projection_width_only_changes_the_intermediate_dimension(self):
        for name, width in (("projected_concat", 128), ("projected_concat_512", 512),
                            ("projected_concat_600", 600)):
            model = build(name)
            self.assertIsInstance(model, FV.ProjectedConcatFusion)
            self.assertNotIn(nn.LayerNorm, self.kinds(model))
            for side, size in WIDTHS.items():
                linear, activation = model.project[side]
                self.assertEqual((linear.in_features, linear.out_features), (size, width))
                self.assertIsInstance(activation, nn.Tanh)
            self.assertEqual((model.fuse.in_features, model.fuse.out_features), (3 * width, 600))
            count = width * (sum(WIDTHS.values()) + 3 + 3 * 600) + 600
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)

    @staticmethod
    def kinds(model):
        return {type(module) for module in model.modules()}

    def test_the_two_concatenations_split_projection_from_normalization(self):
        projected, normalized = build("projected_concat"), build("normalized_concat")
        self.assertNotIn(nn.LayerNorm, self.kinds(projected))
        self.assertEqual(set(projected.project), set(WIDTHS))
        self.assertEqual({p[0].out_features for p in projected.project.values()}, {CM.D_MODEL})
        self.assertIn(nn.LayerNorm, self.kinds(normalized))
        # RNA and protein keep their own widths, as in BioLangFusion's concatenation.
        self.assertEqual(normalized.fuse.in_features, heads.SHARED_WIDTH + WIDTHS["rna"] + WIDTHS["prot"])
        bottleneck = build("mamba_bottleneck")
        self.assertEqual(projected.fuse.in_features, bottleneck.fuse.in_features)

    def test_the_gelu_gate_uses_no_softmax_or_sigmoid_and_no_weights_between_streams(self):
        gate = build("gelu_gate")
        self.assertEqual(set(gate.project), set(WIDTHS))
        self.assertEqual(self.kinds(gate) - {FV.GELUGateFusion, nn.ModuleDict}, {nn.Linear})
        # One stream's input cannot change another stream's contribution.
        streams = random_streams(1, CODONS)
        mask = torch.ones(1, CODONS, dtype=torch.bool)
        moved = {m: s.clone() for m, s in streams.items()}
        moved["dna"] += 3.0
        with torch.no_grad():
            difference = gate(moved, mask)[0] - gate(streams, mask)[0]
            dna_only = (nn.functional.gelu(gate.project["dna"](moved["dna"]))
                        - nn.functional.gelu(gate.project["dna"](streams["dna"])))
        self.assertLess(float((difference - dna_only).abs().max()), 1e-5)

    def test_no_concatenation_or_gate_mixes_positions(self):
        for name in ("projected_concat", *FV.PROJECTION_WIDTHS, "normalized_concat", "gelu_gate"):
            change = change_after_moving_one_codon(build(name))
            self.assertEqual(float(torch.cat([change[:AT], change[AT + 1:]]).max()), 0.0, name)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_fusion_model.PipelineTests(
            "test_a_batch_carries_padded_streams_and_their_real_token_counts")
        self.fixture.setUp()

    def tearDown(self):
        self.fixture.tearDown()

    def test_every_variant_trains_and_saves_a_fit_by_name(self):
        streams = self.fixture.streams()
        config = train.TrainConfig(max_epochs=1, batch_size=2, channels=3,
                                   early_stopping_patience=1, tconv="equation")
        with tempfile.TemporaryDirectory() as out:
            for name in (*FV.VARIANTS, "coupled_mamba@mean_readout"):
                result = train.run(streams, name, config, "cpu", out, log=None)
                self.assertEqual(result.variant, name)
            self.assertEqual(len(list(Path(out).glob("*.json"))), len(FV.VARIANTS) + 1)


if __name__ == "__main__":
    unittest.main()
