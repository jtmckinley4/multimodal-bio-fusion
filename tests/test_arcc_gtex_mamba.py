"""Synthetic preparation, schedule and gating checks for the GTEx Mamba Newton recipe."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "execution/arcc/gtex_mamba"


def load_module(path):
    spec = importlib.util.spec_from_file_location(f"gtex_test_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GTExMambaNewtonTests(unittest.TestCase):
    def test_schedule_declares_every_variant_and_seed_once(self):
        runtime = load_module(RECIPE / "run_gtex_mamba.py")
        with (RECIPE / "batches.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertCountEqual(
            [(row["variant"], int(row["seed"]), int(row["fits"])) for row in rows],
            [(variant, seed, 1) for variant in runtime.variants() for seed in runtime.SEEDS])
        self.assertEqual(sum(int(row["fits"]) for row in rows), 15)
        # The matched cross-attention reference carries no aggregation suffix.
        self.assertEqual(runtime.MATCHED_REFERENCES, ("rna+prot",))
        self.assertEqual(rows[-1]["variant"], "rna+prot")
        # The three-stream variant leads: it is the row the pilot's comparison turns on.
        self.assertEqual(rows[0]["variant"], "dna+rna+prot@interleaved_mamba")

    def test_launcher_and_package_declare_the_same_panel(self):
        runtime = load_module(RECIPE / "run_gtex_mamba.py")
        prepare = load_module(RECIPE / "package_spec.py")
        self.assertEqual(runtime.STREAM_SETS, prepare.STREAM_SETS)
        self.assertEqual(runtime.MATCHED_REFERENCES, prepare.MATCHED_REFERENCES)
        # A reference variant builds the pilot's aggregator, not this recipe's.
        self.assertEqual(set(runtime.variants()) - set(runtime.reference_free()),
                         set(runtime.MATCHED_REFERENCES))
        self.assertEqual(runtime.DESIGN, prepare.DESIGN)
        self.assertEqual(runtime.CROP, prepare.CROP)
        self.assertEqual(runtime.PILOT_CSV, prepare.PILOT)

    def test_every_declared_variant_is_one_the_aggregation_can_build(self):
        runtime = load_module(RECIPE / "run_gtex_mamba.py")
        sys.path.insert(0, str(ROOT / "Code"))
        self.addCleanup(sys.path.remove, str(ROOT / "Code"))
        from shared_code.fusion import isoformer, isoformer_cache, isoformer_mamba

        widths = {"dna": 8, "rna": 8, "prot": 8}
        for variant in runtime.reference_free():
            streams, design = isoformer.split_aggregation(variant)
            self.assertEqual(design, isoformer_mamba.DESIGN)
            self.assertLessEqual(set(streams.split("+")), set(isoformer.MODALITIES))
            model = isoformer_mamba.build(widths, 30, variant)
            self.assertGreater(sum(p.numel() for p in model.parameters()), 0)
        # The crops are the pilot's own, not a choice this recipe made.
        self.assertEqual(runtime.CROP, isoformer_cache.PILOT_CROP)

    def test_batch_index_names_one_schedule_row_and_nothing_outside_it(self):
        runtime = load_module(RECIPE / "run_gtex_mamba.py")
        self.assertEqual(runtime.batch_row(RECIPE, 0),
                         ("dna+rna+prot@interleaved_mamba", 0))
        self.assertEqual(runtime.batch_row(RECIPE, 11), ("rna+prot@interleaved_mamba", 2))
        self.assertEqual(runtime.batch_row(RECIPE, 14), ("rna+prot", 2))
        for index in (-1, 15):
            with self.assertRaisesRegex(ValueError, "rows 0 to 14"):
                runtime.batch_row(RECIPE, index)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            runtime.main(["--batch", "0", "--seed", "1"])

    def test_extraction_and_training_refuse_a_login_shell(self):
        runtime = load_module(RECIPE / "run_gtex_mamba.py")
        for arguments in (["--extract"],
                          ["--variant", "dna+rna@interleaved_mamba", "--seed", "0"]):
            with (
                patch.object(runtime, "verify_package", return_value="source"),
                patch.dict(os.environ, {}, clear=True),
                self.assertRaisesRegex(RuntimeError, "Slurm"),
            ):
                runtime.main(arguments)

    def prepared_fixture(self):
        prepare = load_module(RECIPE / "package_spec.py")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name).resolve() / "source"
        target = source.with_name("upload")
        git_state = {"source_commit": "a" * 40, "source_git_status": "", "source_dirty": False}
        git = patch.object(prepare, "git_state", return_value=git_state)
        git.start()
        self.addCleanup(git.stop)

        invented = [
            *prepare.SHARED, prepare.PILOT,
            *(prepare.RECIPE + item for item in prepare.RUNTIME),
            "execution/arcc/requirements.txt", "execution/arcc/newton_layout.py",
            "Code/stage3/embeddings/gtex_pilot/dna_ntv2_100m/shard_00000.npz",
        ]
        for relative in invented:
            file = source / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(f"Invented fixture for {relative}", encoding="utf-8")
        for relative in (prepare.RECIPE + "run_gtex_mamba.py", prepare.RECIPE + "batches.tsv"):
            (source / relative).write_bytes((ROOT / relative).read_bytes())
        return prepare, source, target

    def test_package_holds_the_allowlist_and_carries_no_caches(self):
        prepare, source, target = self.prepared_fixture()
        plan = prepare.inventory(source)
        prepare.write_package(plan, target)
        destinations = {item["destination"] for item in plan["files"]}
        self.assertEqual(destinations, {*prepare.SHARED, prepare.PILOT,
                                        *prepare.RUNTIME, "requirements.txt", "newton_layout.py"})
        for name in ("isoformer.py", "isoformer_mamba.py", "isoformer_cache.py"):
            self.assertIn(f"Code/shared_code/fusion/{name}", destinations)
        self.assertFalse(plan["copied_caches"])
        self.assertTrue(plan["extracts_caches"])
        # The pilot's embeddings are untracked and never travel with the upload.
        self.assertFalse((target / "Code/stage3/embeddings").exists())
        self.assertTrue((target / "inputs/gtex_caches").is_dir())

        with redirect_stdout(StringIO()):
            runtime = load_module(target / "run_gtex_mamba.py")
            runtime.main(["--verify-only"])
        (target / prepare.PILOT).write_bytes(b"changed rows")
        with self.assertRaisesRegex(ValueError, "Missing or changed prepared source"):
            runtime.main(["--verify-only"])

    def test_a_fit_reads_only_a_completed_matching_extraction(self):
        prepare, source, target = self.prepared_fixture()
        prepare.write_package(prepare.inventory(source), target)
        with redirect_stdout(StringIO()):
            runtime = load_module(target / "run_gtex_mamba.py")
        # The gating happens before any cache is opened, so the real shared code
        # serves here: the fixture's invented copies cannot be imported.
        sys.path.insert(0, str(ROOT / "Code"))
        self.addCleanup(sys.path.remove, str(ROOT / "Code"))
        record = target / "inputs/gtex_caches/extraction.json"
        pilot = runtime.sha256(target / prepare.PILOT)
        complete = {"schema": runtime.EXTRACTION_SCHEMA, "state": "complete",
                    "crop": runtime.CROP, "pilot_sha256": pilot, "streams": {}}

        def expect(stored, pattern):
            if stored is None:
                record.unlink(missing_ok=True)
            else:
                record.write_text(json.dumps(stored), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, pattern):
                runtime.open_streams(target, None)

        expect(None, "No complete extraction yet")
        expect({**complete, "state": "building"}, "No complete extraction yet")
        expect({**complete, "schema": "other"}, "does not match this recipe")
        expect({**complete, "crop": {"dna": None, "rna": 1, "prot": 1}},
               "does not match this recipe")
        expect({**complete, "pilot_sha256": "b" * 64}, "changed after extraction")

        # A complete record whose caches were never finished is refused too.
        record.write_text(json.dumps(complete), encoding="utf-8")
        summaries = {"dna": {"extracted": True}}
        with patch.object(runtime, "pilot_rows", return_value=None), patch(
                "shared_code.fusion.isoformer_cache.prepare_caches") as caches:
            caches.return_value = (MagicMock(), summaries)
            with self.assertRaisesRegex(ValueError, "dna cache was incomplete"):
                runtime.open_streams(target, None)


if __name__ == "__main__":
    unittest.main()
