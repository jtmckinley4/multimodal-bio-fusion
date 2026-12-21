"""Check the swept recurrence arms Mina asked for on 2026-12-09.

Her comments name hidden width 256 and 512, state size 64 and 128, and the number of
layers. The defaults were hardcoded, so these arms did not exist. What has to stay true
once they do:

Every fit identity written before these arms existed must be unchanged, or a saved
result silently stops matching the key that produced it. A swept arm must move exactly
one setting, or a difference cannot be attributed to the setting that caused it. The
declared parameter count must keep matching the built model, which is the invariant the
existing suite already enforces and the one most likely to break when a dimension
becomes variable. And the bottleneck control must refuse a depth, because taking one
would turn the control into the thing it controls for.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from shared_code.fusion import coupled_mamba as CM  # noqa: E402
from shared_code.fusion import region_training as RT  # noqa: E402

WIDTHS = {"rna": 640, "prot": 320}
STREAMS = ("rna", "prot")
SETTINGS = {"projection_width": 600, "scorer_width": 128, "n_heads": 4, "dropout": 0.1,
            "projection_activation": "tanh", "projection_norm": "none",
            "update_norm": "none", "control_bottleneck": 64}


class TestTheSweptSettings(unittest.TestCase):
    def test_the_declared_arms_are_the_ones_she_named(self):
        self.assertEqual([h.token for h in RT.MAMBA_HYPER],
                         ["w256", "w512", "s64", "s128", "l3"])

    def test_each_arm_moves_exactly_one_setting(self):
        for setting in RT.MAMBA_HYPER:
            with self.subTest(token=setting.token):
                moved = sum(getattr(setting, k) != v for k, v in RT.MAMBA_DEFAULTS.items())
                self.assertEqual(moved, 1)

    def test_moving_two_settings_at_once_is_refused(self):
        with self.assertRaises(ValueError):
            RT.MambaHyper(d_model=256, d_state=64)

    def test_the_defaults_carry_no_token(self):
        self.assertEqual(RT.MambaHyper().token, "default")
        self.assertEqual(RT.mamba_hyper("default").kwargs(), RT.MAMBA_DEFAULTS)

    def test_an_undeclared_token_is_refused(self):
        with self.assertRaises(ValueError):
            RT.mamba_hyper("w999")

    def test_state_and_depth_do_not_apply_to_the_bottleneck(self):
        self.assertFalse(RT.MambaHyper(d_state=64).applies_to("mamba_bottleneck"))
        self.assertFalse(RT.MambaHyper(layers=3).applies_to("mamba_bottleneck"))
        self.assertTrue(RT.MambaHyper(d_model=256).applies_to("mamba_bottleneck"))
        for token in ("w256", "s64", "l3"):
            self.assertTrue(RT.mamba_hyper(token).applies_to("coupled_mamba"))


class TestFitKeysAreStable(unittest.TestCase):
    def test_every_pre_existing_key_is_unchanged(self):
        # Position is not asserted: the protein-only spec is appended last, so the swept
        # arms are not a simple tail. What must hold is that every earlier spec survives
        # and that the swept arms are additions rather than replacements.
        before = RT.fit_panel(include_mamba=True)
        after = RT.fit_panel(include_mamba=True, include_mamba_hyper=True)
        self.assertTrue(set(before) <= set(after))
        self.assertTrue(set(s.key for s in before) <= set(s.key for s in after))
        self.assertEqual(len(after) - len(before),
                         len([s for s in after if s.hyper != "default"]))
        self.assertEqual(len(set(s.key for s in after)), len(after), "a swept key collides")

    def test_a_default_spec_writes_the_key_it_always_wrote(self):
        self.assertEqual(RT.FitSpec("rnafm", "codon_pool", "coupled_mamba", "true").key,
                         "rnafm__codon_pool__coupled_mamba__true")

    def test_a_swept_spec_names_its_arm_in_the_key(self):
        self.assertEqual(
            RT.FitSpec("rnafm", "codon_pool", "coupled_mamba", "true", "w256").key,
            "rnafm__codon_pool__coupled_mamba__true__w256")

    def test_the_panel_adds_only_unpermuted_applicable_arms(self):
        added = [s for s in RT.fit_panel(include_mamba=True, include_mamba_hyper=True)
                 if s.hyper != "default"]
        self.assertTrue(added)
        self.assertTrue(all(s.mask == "true" for s in added))
        self.assertTrue(all(RT.mamba_hyper(s.hyper).applies_to(s.method) for s in added))
        self.assertFalse(any(s.method == "mamba_bottleneck" and s.hyper in ("s64", "s128", "l3")
                             for s in added))

    def test_the_swept_panel_requires_the_mamba_panel(self):
        with self.assertRaises(ValueError):
            RT.fit_panel(include_mamba_hyper=True)


class TestTheBuiltModel(unittest.TestCase):
    def test_declared_counts_match_the_built_model_at_every_arm(self):
        for design in ("coupled_mamba", "uncoupled_mamba", "mamba_bottleneck"):
            for token in ("default", "w256", "w512", "s64", "s128", "l3"):
                setting = RT.mamba_hyper(token)
                if not setting.applies_to(design):
                    continue
                with self.subTest(design=design, token=token):
                    kwargs = setting.kwargs()
                    if design == "mamba_bottleneck":
                        kwargs.pop("layers")
                    model = CM.DESIGNS[design](WIDTHS, modalities=STREAMS, **kwargs)
                    built = sum(p.numel() for p in model.parameters())
                    declared = CM.declared_parameters(design, WIDTHS, modalities=STREAMS,
                                                      **kwargs)["total"]
                    self.assertEqual(built, declared)

    def test_the_default_model_is_byte_for_byte_the_model_it_always_was(self):
        a = CM.CoupledMambaFusion(WIDTHS, modalities=STREAMS)
        b = CM.CoupledMambaFusion(WIDTHS, modalities=STREAMS, layers=None)
        self.assertEqual(sum(p.numel() for p in a.parameters()),
                         sum(p.numel() for p in b.parameters()))
        self.assertEqual(a.layers_requested, CM.N_LAYERS)
        self.assertEqual(len(a.layers), CM.N_LAYERS)

    def test_depth_changes_the_number_of_layers_actually_built(self):
        model = CM.CoupledMambaFusion(WIDTHS, modalities=STREAMS, layers=3)
        self.assertEqual(len(model.layers), 3)

    def test_the_bottleneck_refuses_a_depth(self):
        with self.assertRaises(ValueError):
            CM.MambaBottleneckFusion(WIDTHS, modalities=STREAMS, layers=3)
        with self.assertRaises(ValueError):
            CM.declared_parameters("mamba_bottleneck", WIDTHS, modalities=STREAMS, layers=3)

    def test_a_negative_depth_is_refused(self):
        with self.assertRaises(ValueError):
            CM.CoupledMambaFusion(WIDTHS, modalities=STREAMS, layers=-1)

    def test_region_models_build_at_every_arm_and_differ_in_size(self):
        sizes = {}
        for token in ("default", "w256", "w512", "s64", "s128", "l3"):
            model = RT.RegionModel(WIDTHS, "coupled_mamba", SETTINGS, 100, token)
            sizes[token] = sum(p.numel() for p in model.parameters())
        self.assertEqual(len(set(sizes.values())), len(sizes), f"arms collide: {sizes}")
        self.assertGreater(sizes["w512"], sizes["w256"], )
        self.assertGreater(sizes["s128"], sizes["s64"])
        self.assertGreater(sizes["l3"], sizes["default"])

    def test_a_region_model_refuses_an_arm_that_cannot_change_it(self):
        with self.assertRaises(ValueError):
            RT.RegionModel(WIDTHS, "mamba_bottleneck", SETTINGS, 100, "l3")


if __name__ == "__main__":
    unittest.main()
