"""Checks on the interleaved Mamba aggregation for the GTEx pilot's unaligned streams."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))

from shared_code.fusion import isoformer, isoformer_mamba as mamba  # noqa: E402

WIDTHS = {"dna": 64, "rna": 48, "prot": 80}
LENGTHS = {"dna": 20, "rna": 14, "prot": 9}


def batch_of(lengths, *, rows=2, trimmed=None):
    """Streams and masks for ``rows`` rows, optionally shortening one stream of row 0."""
    torch.manual_seed(0)
    streams = {name: torch.randn(rows, length, WIDTHS[name])
               for name, length in lengths.items()}
    masks = {name: torch.ones(rows, length, dtype=torch.bool)
             for name, length in lengths.items()}
    if trimmed:
        for name, keep in trimmed.items():
            masks[name][0, keep:] = False
    return SimpleNamespace(streams=streams, masks=masks)


class InterleavedMambaTests(unittest.TestCase):
    def model(self, variant="dna+rna+prot@interleaved_mamba", **kwargs):
        torch.manual_seed(1)
        return mamba.build(WIDTHS, 30, variant, **kwargs).eval()

    def test_it_predicts_one_value_per_tissue_for_every_stream_selection(self):
        for variant in ("dna+rna+prot", "dna+prot", "rna+prot", "rna"):
            model = self.model(f"{variant}@interleaved_mamba")
            self.assertEqual(model.variant, f"{variant}@interleaved_mamba")
            prediction, aux = model(batch_of(LENGTHS))
            self.assertEqual(tuple(prediction.shape), (2, 30))
            self.assertTrue(torch.isfinite(prediction).all())
            self.assertEqual(aux, {})

    def test_a_rows_prediction_does_not_depend_on_the_other_rows_in_its_batch(self):
        """Padding sits after every real token, so a batch's longest row cannot reach a
        shorter one. This is the property that makes a saved prediction reproducible."""
        model = self.model()
        padded = batch_of(LENGTHS, rows=2, trimmed={"dna": 6, "prot": 3})
        alone = SimpleNamespace(
            streams={name: value[:1] for name, value in padded.streams.items()},
            masks={name: value[:1] for name, value in padded.masks.items()})
        together = model(padded)[0][0]
        separate = model(alone)[0][0]
        torch.testing.assert_close(together, separate, rtol=1e-4, atol=1e-5)

    def test_masked_positions_cannot_change_a_prediction(self):
        model = self.model()
        batch = batch_of(LENGTHS, trimmed={"rna": 5})
        prediction = model(batch)[0]
        batch.streams["rna"][0, 5:] += 100.0
        torch.testing.assert_close(model(batch)[0], prediction, rtol=1e-4, atol=1e-5)

    def test_the_declared_order_of_the_streams_changes_what_the_recurrence_carries(self):
        forward = self.model("dna+prot@interleaved_mamba", bidirectional=False)
        torch.manual_seed(1)
        reversed_order = mamba.build(WIDTHS, 30, "prot+dna@interleaved_mamba",
                                     bidirectional=False).eval()
        batch = batch_of(LENGTHS)
        self.assertFalse(torch.allclose(forward(batch)[0], reversed_order(batch)[0]))

    def test_reading_both_directions_doubles_the_blocks_and_the_pooled_width(self):
        one = self.model(bidirectional=False)
        both = self.model(bidirectional=True)
        self.assertEqual(both.expression.in_features, 2 * one.expression.in_features)
        self.assertEqual(sum(len(layer) for layer in both.layers),
                         2 * sum(len(layer) for layer in one.layers))

    def test_the_counted_parameters_are_the_built_ones(self):
        for variant in ("dna+rna+prot", "dna+rna", "prot"):
            for bidirectional in (True, False):
                model = self.model(f"{variant}@interleaved_mamba", bidirectional=bidirectional)
                counted = mamba.declared_parameters(
                    WIDTHS, 30, tuple(variant.split("+")), bidirectional=bidirectional)
                self.assertEqual(counted["total"],
                                 sum(p.numel() for p in model.parameters()))

    def test_a_variant_without_a_design_still_builds_the_pilots_own_aggregation(self):
        self.assertEqual(mamba.split_variant("dna+rna+prot"), ("dna+rna+prot", None))
        model = mamba.build(WIDTHS, 30, "dna+rna+prot")
        self.assertIsInstance(model, isoformer.IsoFormer)
        self.assertEqual(model.variant, "dna+rna+prot")

    def test_the_recurrence_accepts_a_width_the_attention_has_to_refuse(self):
        """Eight attention heads need widths divisible by eight; a scan needs nothing."""
        widths = {"dna": 65, "rna": 48}
        with self.assertRaisesRegex(ValueError, "divisible"):
            isoformer.build(widths, 30, "dna+rna")
        built = mamba.build(widths, 30, "dna+rna@interleaved_mamba")
        self.assertEqual(built.project["dna"][0].in_features, 65)

    def test_an_unknown_design_or_a_missing_stream_is_refused_by_name(self):
        for variant in ("dna+rna@coupled_mamba", "@interleaved_mamba"):
            with self.assertRaises(ValueError):
                mamba.split_variant(variant)
        with self.assertRaisesRegex(ValueError, "no width given for \\['atac'\\]"):
            mamba.build(WIDTHS, 30, "dna+atac@interleaved_mamba")
        with self.assertRaisesRegex(ValueError, "each one once"):
            mamba.build(WIDTHS, 30, "dna+dna@interleaved_mamba")

    def test_the_scan_is_the_one_coupled_mamba_runs_for_three_streams(self):
        """One stream means the pooled state is that stream's own, so there is one scan."""
        from shared_code.fusion import coupled_mamba

        torch.manual_seed(3)
        delta = torch.rand(2, 5, 6) * 0.1
        u, b, c = torch.randn(2, 5, 6), torch.randn(2, 5, 4), torch.randn(2, 5, 4)
        A, D = -torch.rand(6, 4), torch.ones(6)
        state = torch.zeros(2, 6, 4)
        single = coupled_mamba.scan_chunk(True, [state], [delta], [u], [b], [c], [A], [D])
        tripled = coupled_mamba.scan_chunk(True, [state], [delta] * 3, [u] * 3, [b] * 3,
                                           [c] * 3, [A] * 3, [D] * 3)
        for one in tripled[0]:
            torch.testing.assert_close(one, single[0][0])

    def test_training_mode_recomputes_the_scan_and_still_reaches_every_parameter(self):
        model = self.model().train()
        prediction, _ = model(batch_of(LENGTHS))
        prediction.sum().backward()
        missing = [name for name, parameter in model.named_parameters()
                   if parameter.requires_grad and parameter.grad is None]
        self.assertEqual(missing, [])


class InterleavedMambaIdentityTests(unittest.TestCase):
    """A saved fit of one aggregation must never be read as a fit of the other."""

    def setUp(self):
        import pandas as pd
        from shared_code.fusion import token_embeddings as tokens

        self.rows = pd.DataFrame({"DNA": ["AC"] * 4, "RNA": ["AU"] * 4,
                                  "Protein": ["M"] * 4, "a": [1., 2., 3., 4.]})
        self.caches = {}
        for name, column in isoformer.STREAM_COLUMN.items():
            self.caches[name] = {
                "width": 8, "n_sequences": len(self.rows), "revision": None,
                "shards": [{"name": "shard_00000.npz", "sha256": "a" * 64}],
                "encoder": isoformer.STREAM_ENCODER[name],
                "input_sha256": tokens.input_fingerprint(
                    self.rows[column].str.replace("U", "T").tolist())}

    def identity(self, variant, **extra):
        from dataclasses import replace
        from shared_code.fusion import run_identity, train

        config = replace(train.TrainConfig(), seed=0)
        return run_identity.isoformer_identity(
            rows=self.rows, benchmark="gtex", variant=variant, config=config,
            encoders=isoformer.STREAM_ENCODER, caches=self.caches, tissues=("a",),
            split_indices={"train": [1, 0], "val": [2], "test": [3]},
            loader_settings={"budget": 1000}, **extra)

    def test_the_recorded_contract_and_builder_name_the_aggregation_that_ran(self):
        pilot = self.identity("dna+rna+prot")["model"]
        recurrent = self.identity("dna+rna+prot@interleaved_mamba")["model"]
        self.assertEqual(pilot["contract"], "isoformer-frozen-pilot-v1")
        self.assertEqual(pilot["builder"], "shared_code.fusion.isoformer.builder")
        self.assertEqual(recurrent["contract"], "isoformer-interleaved-mamba-v1")
        self.assertEqual(recurrent["builder"], "shared_code.fusion.isoformer_mamba.builder")
        # Same streams, different reader: the modalities carry no suffix either way.
        self.assertEqual(recurrent["modalities"], pilot["modalities"])
        self.assertEqual(recurrent["modalities"], ["dna", "rna", "prot"])
        self.assertNotEqual(self.identity("dna+rna+prot"),
                            self.identity("dna+rna+prot@interleaved_mamba"))

    def test_each_aggregation_accepts_only_its_own_settings(self):
        self.assertEqual(self.identity("dna+rna@interleaved_mamba")["model"]["kwargs"],
                         {"d_model": 128, "expand": 2, "d_state": 16, "d_conv": 4,
                          "layers": 2, "bidirectional": True, "chunk": 32})
        changed = self.identity("dna+rna@interleaved_mamba",
                                model_kwargs={"bidirectional": False})
        self.assertIs(changed["model"]["kwargs"]["bidirectional"], False)
        with self.assertRaisesRegex(ValueError, "interleaved_mamba model settings"):
            self.identity("dna+rna@interleaved_mamba", model_kwargs={"n_heads": 8})
        with self.assertRaisesRegex(ValueError, "IsoFormer model settings"):
            self.identity("dna+rna", model_kwargs={"bidirectional": False})

    def test_the_recorded_builder_is_the_one_that_builds_the_model(self):
        from shared_code.fusion import run_identity

        made = self.identity("dna+rna@interleaved_mamba")
        run_identity.validate_model_request(made, mamba.builder)
        with self.assertRaisesRegex(ValueError, "builder"):
            run_identity.validate_model_request(made, isoformer.builder)

    def test_loaders_accept_the_variant_name_and_ignore_its_aggregation(self):
        self.assertEqual(
            isoformer._materialized_modalities(
                tuple(isoformer.split_aggregation("dna+prot@interleaved_mamba")[0].split("+"))),
            ("dna", "prot"))


if __name__ == "__main__":
    unittest.main()
