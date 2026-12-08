"""Grouped-stability reference reading for the gate study.

The first class reads the completed grouped fits saved in the repository, without
weights, caches or the dataset. The second uses the synthetic streams shared with
the controlled-experiment tests to check the comparison with currently open inputs.
Those twelve rows share one sequence and cannot form a grouped split, so the saved
split and panel checks are replaced there and covered by the first class.
"""

from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from test_controlled_experiment import fixture
from shared_code.fusion import grouped_references, grouped_stability, run_identity, train

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "Code/stage4/results/grouped_stability_v1"
BASE = train.TrainConfig(lr=3e-5, weight_decay=1e-5, batch_size=32, max_epochs=500,
                         early_stopping_patience=20, plateau_patience=5, channels=100,
                         tconv="equation", entropy_lambda=0.0, seed=0)


def config(model, seed=0):
    return replace(BASE, seed=seed, entropy_lambda=0.01 if model == "mil" else 0.0)


class SavedGroupedFitTests(unittest.TestCase):
    def test_panel_mapping_shares_dna_and_protein_singles(self):
        keys = {(bundle, model): grouped_references.fit_spec(bundle, model).key
                for bundle in ("original", "mrnafm")
                for model in ("concat", "mil", "unimodal:dna", "unimodal:rna", "unimodal:prot")}
        self.assertEqual(keys["original", "concat"], "original_concat")
        self.assertEqual(keys["mrnafm", "concat"], "mrnafm_concat")
        self.assertEqual(keys["mrnafm", "mil"], "mrnafm_mil")
        self.assertEqual(keys["original", "unimodal:rna"], "rnafm_native")
        self.assertEqual(keys["mrnafm", "unimodal:rna"], "mrnafm_native")
        for model, key in (("unimodal:dna", "ntv2_native"), ("unimodal:prot", "esm2_native")):
            self.assertEqual(keys["original", model], key)
            self.assertEqual(keys["mrnafm", model], key)
        self.assertEqual(grouped_references.fit_spec("original", "unimodal-grid:rna").key, "rnafm_grid")
        for bundle, model in (("mrnafm", "unimodal-grid:rna"), ("other", "concat"),
                              ("original", "unimodal-grid:dna")):
            with self.subTest(bundle=bundle, model=model), self.assertRaises(ValueError):
                grouped_references.fit_spec(bundle, model)

    def test_every_gate_study_reference_reads_from_the_saved_grouped_panel(self):
        before = {path: path.read_bytes() for path in (SAVED / "fits").rglob("seed0.json")}
        for bundle in ("original", "mrnafm"):
            models = ["concat", "mil", "unimodal:dna", "unimodal:rna", "unimodal:prot"]
            if bundle == "original":
                models.append("unimodal-grid:rna")
            for model in models:
                for seed in (0, 1, 2):
                    with self.subTest(bundle=bundle, model=model, seed=seed):
                        result = grouped_references.read_reference(
                            SAVED, bundle, model, seed, config(model, seed))
                        source = result.extra_fields["reference_source"]
                        spec = grouped_references.fit_spec(bundle, model)
                        self.assertEqual(Path(source["path"]),
                                         grouped_stability.fit_path(SAVED, spec, seed).resolve())
                        self.assertFalse(source["current_inputs_verified"])
                        self.assertEqual(result.variant, model)
                        self.assertEqual(len(result.test_truth), 3496)
                        self.assertTrue(np.isfinite(result.test_score))
                        self.assertEqual(
                            result.extra_fields["identity"]["inputs"]["grouped_stability"]["fit_key"],
                            spec.key)
        self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_wrong_recipe_or_seed_is_refused_and_missing_is_none(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            grouped_references.read_reference(SAVED, "original", "concat", 1, config("concat", 0))
        with self.assertRaisesRegex(ValueError, "entropy"):
            grouped_references.read_reference(SAVED, "original", "mil", 0, config("concat", 0))
        with self.assertRaisesRegex(ValueError, "configuration"):
            grouped_references.read_reference(SAVED, "original", "concat", 0,
                                              replace(config("concat"), lr=1e-3))
        with self.assertRaisesRegex(ValueError, "together"):
            grouped_references.read_reference(SAVED, "original", "concat", 0, config("concat"),
                                              streams=object())
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "split.json").write_bytes((SAVED / "split.json").read_bytes())
            self.assertIsNone(grouped_references.read_reference(
                folder, "original", "concat", 0, config("concat")))
            self.assertFalse((Path(folder) / "fits").exists())

    def test_a_fit_saved_under_another_key_is_incompatible_not_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "split.json").write_bytes((SAVED / "split.json").read_bytes())
            target = root / "fits/mrnafm_concat/seed0.json"
            target.parent.mkdir(parents=True)
            target.write_bytes((SAVED / "fits/original_concat/seed0.json").read_bytes())
            with self.assertRaises(ValueError):
                grouped_references.read_reference(root, "mrnafm", "concat", 0, config("concat"))


class CurrentInputTests(unittest.TestCase):
    """Synthetic cohort: the saved identity must match the inputs that are open now."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.streams, self.caches, base = fixture()
        self.config = replace(base, entropy_lambda=0.0, seed=0)
        self.streams.key = "mrna_stability"
        self.streams.rows[grouped_stability.SPLIT_COLUMN] = self.streams.rows["Split"]
        self.streams.split_column = grouped_stability.SPLIT_COLUMN
        for name in ("read_split", "validate_result"):
            patcher = patch.object(grouped_stability, name, return_value={"split": "verified"})
            patcher.start()
            self.addCleanup(patcher.stop)

    def identity(self, variant):
        return run_identity.blf_identity(
            rows=self.streams.rows, benchmark="mrna_stability", variant=variant, config=self.config,
            encoders=self.streams.encoders, caches=self.caches,
            split_column=grouped_stability.SPLIT_COLUMN)

    def save(self, spec, identity):
        truth = self.streams.rows.loc[self.streams.rows["Split"] == "test", "Value"]
        record = dict(benchmark="mrna_stability", variant=spec.variant, config=asdict(self.config),
                      identity=identity, epochs=1, best_epoch=0, val_score=.4, test_score=.3,
                      seconds=1., test_truth=truth.to_numpy(dtype=np.float32).tolist(),
                      test_prediction=[.1, .9])
        path = grouped_stability.fit_path(self.root, spec, 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record))
        return path

    def read(self, bundle, model):
        return grouped_references.read_reference(
            self.root, bundle, model, 0, self.config, streams=self.streams,
            cache_records=self.caches)

    def use_mrnafm(self):
        from shared_code.encoders import ENCODERS
        from shared_code.fusion import token_embeddings as tokens
        self.streams.encoders = dict(grouped_stability.BUNDLES["mrnafm"])
        self.caches["rna"] = {**self.caches["rna"], "encoder": "mrnafm",
                              "input_sha256": tokens.input_fingerprint(tokens.inputs_for_rows(
                                  ENCODERS["mrnafm"], self.streams.rows["sequence"].tolist()))}

    def test_same_bundle_fit_requires_the_exact_grouped_identity(self):
        self.assertEqual(dict(self.streams.encoders), grouped_stability.BUNDLES["original"])
        spec = grouped_references.fit_spec("original", "concat")
        saved = {**self.identity("concat"), "marker": "grouped"}
        path = self.save(spec, saved)
        with patch.object(grouped_stability, "make_identity", return_value=saved) as current:
            result = self.read("original", "concat")
        self.assertEqual(current.call_args.args[2], spec)
        self.assertEqual(set(current.call_args.args[4]), set(self.streams.encoders.values()))
        self.assertTrue(result.extra_fields["reference_source"]["current_inputs_verified"])
        self.assertEqual(Path(result.extra_fields["reference_source"]["path"]), path.resolve())
        with patch.object(grouped_stability, "make_identity", return_value={"another": "identity"}), \
                self.assertRaisesRegex(ValueError, "currently opened"):
            self.read("original", "concat")

    def test_shared_protein_single_serves_the_other_encoder_combination(self):
        spec = grouped_references.fit_spec("mrnafm", "unimodal:prot")
        self.assertEqual(spec.bundle, "original")
        self.save(spec, self.identity("unimodal:prot"))  # Fitted beside the RNA-FM caches.
        self.use_mrnafm()
        with patch.object(grouped_stability, "make_identity",
                          side_effect=AssertionError("The unused RNA cache is not open")):
            result = self.read("mrnafm", "unimodal:prot")
        self.assertTrue(result.extra_fields["reference_source"]["current_inputs_verified"])
        self.caches["prot"] = {**self.caches["prot"], "shards": [{"name": "synthetic.npz", "sha256": "2" * 64}]}
        with self.assertRaisesRegex(ValueError, "prot cache or encoder differs"):
            self.read("mrnafm", "unimodal:prot")

    def test_shared_single_refuses_other_rows_partitions_or_cohort(self):
        spec = grouped_references.fit_spec("mrnafm", "unimodal:dna")
        self.save(spec, self.identity("unimodal:dna"))
        self.use_mrnafm()
        self.assertIsNotNone(self.read("mrnafm", "unimodal:dna"))
        column = grouped_stability.SPLIT_COLUMN
        self.streams.rows.loc[self.streams.rows.index[0], column] = "val"
        with self.assertRaisesRegex(ValueError, "splits differ"):
            self.read("mrnafm", "unimodal:dna")
        self.streams.split_column = "Split"
        with self.assertRaisesRegex(ValueError, "grouped stability cohort"):
            self.read("mrnafm", "unimodal:dna")
        self.streams.split_column = column
        with self.assertRaisesRegex(ValueError, "each open stream"):
            grouped_references.read_reference(
                self.root, "mrnafm", "unimodal:dna", 0, self.config, streams=self.streams,
                cache_records={"dna": self.caches["dna"]})


if __name__ == "__main__":
    unittest.main()
