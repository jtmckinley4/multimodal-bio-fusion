"""Checks on Stage A: a prediction head trained on a frozen fusion."""

from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))

from shared_code.fusion import blf, frozen_heads  # noqa: E402
from shared_code.fusion.train import TrainConfig  # noqa: E402


def batch_of(rows=12, codons=9, widths=None):
    """One batch in the shape the codon grid reads, with a shorter last row."""
    widths = widths or {"dna": 12, "rna": 9, "prot": 6}
    torch.manual_seed(0)
    lengths = torch.full((rows,), codons)
    lengths[-1] = codons - 3
    streams = {"dna": torch.randn(rows, codons * 3, widths["dna"]),
               "rna": torch.randn(rows, codons * 3, widths["rna"]),
               "prot": torch.randn(rows, codons, widths["prot"])}
    tokens = {"dna": lengths * 3, "rna": lengths * 3, "prot": lengths}
    labels = torch.linspace(0.0, 1.0, rows)
    batch = SimpleNamespace(streams=streams, tokens=tokens, codons=lengths, labels=labels)
    batch.to = lambda device: batch
    return batch, widths


class RepresentationTests(unittest.TestCase):
    def test_the_fused_seam_is_what_the_prediction_head_reads(self):
        batch, widths = batch_of()
        model = blf.BioLangFusion(widths, "concat", 1, channels=8, tconv="equation").eval()
        z, mask = frozen_heads.representation(model, batch)
        # Z is the head's own input, so reading the head on it reproduces the forward pass.
        # The model is evaluated first: a frozen fusion is read with dropout off, which is
        # what representation does internally and what Stage A needs it to do.
        torch.testing.assert_close(model.head(z, mask), model(batch)[0], rtol=1e-5, atol=1e-6)
        self.assertEqual(z.shape[-1], model.fusion.out_width)
        self.assertEqual(mask.shape, (z.shape[0], z.shape[1]))
        self.assertFalse(bool(mask[-1, -1]))      # the short row keeps its padding

    def test_a_single_encoder_model_has_the_same_seam(self):
        batch, widths = batch_of()
        for model in (blf.Unimodal(widths, "rna", 1, channels=8).eval(),
                      blf.GriddedUnimodal(widths, "rna", 1, channels=8,
                                          tconv="equation").eval()):
            z, mask = frozen_heads.representation(model, batch)
            torch.testing.assert_close(model.head(z, mask), model(batch)[0],
                                       rtol=1e-5, atol=1e-6)

    def test_reading_the_representation_leaves_the_model_as_it_was(self):
        batch, widths = batch_of()
        model = blf.BioLangFusion(widths, "concat", 1, channels=8, tconv="equation")
        model.train()
        before = [p.detach().clone() for p in model.parameters()]
        frozen_heads.representation(model, batch)
        self.assertTrue(model.training)          # evaluation mode is restored
        for first, after in zip(before, model.parameters()):
            self.assertTrue(torch.equal(first, after))

    def test_a_model_without_a_known_seam_is_refused(self):
        class Other(nn.Module):
            def forward(self, batch):
                return None, {}

        with self.assertRaisesRegex(TypeError, "no fusion seam"):
            frozen_heads.representation(Other(), batch_of()[0])

    def test_splits_are_padded_to_one_block_per_split(self):
        batch, widths = batch_of()
        model = blf.BioLangFusion(widths, "concat", 1, channels=8, tconv="equation")
        held = frozen_heads.represent_splits(model, {"train": [batch, batch], "val": [batch]})
        self.assertEqual(held["train"]["z"].shape[0], 2 * batch.labels.shape[0])
        self.assertEqual(held["val"]["z"].shape[0], batch.labels.shape[0])
        self.assertEqual(held["train"]["mask"].shape, held["train"]["z"].shape[:2])
        self.assertEqual(held["train"]["labels"].shape[0], held["train"]["z"].shape[0])


class FrozenFitTests(unittest.TestCase):
    def held(self, rows=40, width=16, length=7):
        """A frozen representation whose first feature carries the label."""
        rng = np.random.default_rng(0)
        held = {}
        for split, count in (("train", rows), ("val", rows // 2), ("test", rows // 2)):
            labels = rng.normal(size=count)
            z = torch.tensor(rng.normal(size=(count, length, width)), dtype=torch.float32)
            z[:, :, 0] = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
            mask = torch.ones(count, length, dtype=torch.bool)
            held[split] = {"z": z, "mask": mask,
                           "labels": torch.tensor(labels, dtype=torch.float32)}
        return held

    def config(self, **changed):
        return TrainConfig(**{"lr": 0.01, "batch_size": 8, "max_epochs": 6,
                              "early_stopping_patience": 3, "channels": 4, "seed": 0,
                              **changed})

    def test_a_head_learns_a_readable_representation_and_records_its_fit(self):
        record = frozen_heads.fit_frozen_head("mean_readout", self.held(), task="regression",
                                              config=self.config())
        self.assertEqual((record["schema"], record["stage"]), (frozen_heads.SCHEMA, "A"))
        self.assertEqual(record["head"], "mean_readout")
        self.assertGreater(record["test_score"], 0.5)
        self.assertEqual(len(record["test_prediction"]), len(record["test_truth"]))
        self.assertLessEqual(record["best_epoch"], record["epochs"])
        self.assertGreater(record["parameters"], 0)

    def test_the_same_seed_gives_the_same_fit_and_another_seed_does_not(self):
        first = frozen_heads.fit_frozen_head("mean_readout", self.held(), task="regression",
                                             config=self.config())
        again = frozen_heads.fit_frozen_head("mean_readout", self.held(), task="regression",
                                             config=self.config())
        self.assertEqual(first["test_prediction"], again["test_prediction"])
        moved = frozen_heads.fit_frozen_head("mean_readout", self.held(), task="regression",
                                             config=self.config(seed=1))
        self.assertNotEqual(moved["test_prediction"], first["test_prediction"])

    def test_every_declared_head_can_be_fitted_on_a_frozen_representation(self):
        from shared_code.fusion import prediction_heads

        for name in ("textcnn", *prediction_heads.H5_ABLATIONS, "attention_pooling"):
            record = frozen_heads.fit_frozen_head(name, self.held(), task="regression",
                                                  config=self.config(max_epochs=2))
            self.assertTrue(np.isfinite(record["test_score"]))
            self.assertEqual(record["head"], name)

    def test_a_run_writes_one_file_per_head_and_never_replaces_one(self):
        frozen = {"variant": "concat", "benchmark": "synthetic",
                  "checkpoint": "x.checkpoint", "checkpoint_sha256": "a" * 64}
        with tempfile.TemporaryDirectory() as directory:
            written = frozen_heads.run_stage_a(
                ("mean_readout", "textcnn"), self.held(), task="regression",
                frozen=frozen, config=self.config(max_epochs=2), results_dir=directory,
                tag="synthetic__concat", log=None)
            self.assertEqual(sorted(path.name for path in written.values()),
                             ["synthetic__concat__mean_readout.json",
                              "synthetic__concat__textcnn.json"])
            record = json.loads(written["textcnn"].read_text(encoding="utf-8"))
            self.assertEqual(record["frozen"], frozen)
            self.assertEqual(record["variant"], "concat@textcnn")
            self.assertEqual(record["stage"], "A")
            with self.assertRaisesRegex(FileExistsError, "never replaced"):
                frozen_heads.run_stage_a(
                    ("textcnn",), self.held(), task="regression", frozen=frozen,
                    config=self.config(max_epochs=2), results_dir=directory,
                    tag="synthetic__concat", log=None)

    def test_the_records_are_read_by_the_fusion_gain_report(self):
        from shared_code.fusion import prediction_head_report

        records = []
        for arm in ("concat", "unimodal:rna", "unimodal:prot"):
            for head in ("textcnn", "mean_readout"):
                for seed in (0, 1):
                    record = frozen_heads.fit_frozen_head(
                        head, self.held(), task="regression",
                        config=self.config(max_epochs=2, seed=seed))
                    record["frozen"] = {"variant": arm}
                    records.append(record)
        predictions, validation = frozen_heads.stage_predictions(records)
        made = prediction_head_report.fusion_gain(
            predictions, records[0]["test_truth"], task="regression", fused_arm="concat",
            heads=("textcnn", "mean_readout"), seeds=(0, 1), validation=validation, draws=50)
        self.assertEqual(set(made["heads_report"]), {"textcnn", "mean_readout"})
        self.assertEqual(made["heads_report"]["textcnn"]["I"], 0.0)


class CheckpointTests(unittest.TestCase):
    def test_the_checkpoint_is_identified_by_its_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.checkpoint"
            path.write_bytes(b"weights")
            identity = frozen_heads.checkpoint_identity(path)
            self.assertEqual(identity["checkpoint"], "fit.checkpoint")
            self.assertEqual(len(identity["checkpoint_sha256"]), 64)
            path.write_bytes(b"other")
            self.assertNotEqual(frozen_heads.checkpoint_identity(path)["checkpoint_sha256"],
                                identity["checkpoint_sha256"])

    def test_a_loaded_model_is_frozen_and_a_wrong_shape_is_refused(self):
        batch, widths = batch_of()
        builder = lambda: blf.BioLangFusion(widths, "concat", 1, channels=8, tconv="equation")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.checkpoint"
            torch.save(builder().state_dict(), path)
            model = frozen_heads.load_frozen(path, builder)
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            other = lambda: blf.BioLangFusion(widths, "mil", 1, channels=8, tconv="equation")
            with self.assertRaises(RuntimeError):
                frozen_heads.load_frozen(path, other)


if __name__ == "__main__":
    unittest.main()
