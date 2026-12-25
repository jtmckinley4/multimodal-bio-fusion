"""Synthetic preparation, extraction and launch checks for the partner-table Newton recipe."""

from builtins import __import__ as real_import
from contextlib import redirect_stderr, redirect_stdout
import csv
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "execution/arcc/pair_tables"
# Loads the prepared launcher in a fresh interpreter, so it imports the packaged shared
# code. The encoder is replaced by one row of fixed-width states per input character.
CPU_DRIVER = """
import importlib.util, sys
from pathlib import Path
import numpy as np
import torch
launcher = Path(sys.argv[1])
sys.path.insert(0, str(launcher.parent))
sys.path.insert(0, str(launcher.parent / "Code"))
from shared_code.fusion import entity_embeddings
loads = {}
entity_embeddings.load_encoder = lambda encoder, device: (
    loads.update({encoder.key: encoder.revision}) or (None, torch.nn.Linear(1, 1)))
entity_embeddings._states = lambda text, tokenizer, model, limit, dtype: (
    np.full((min(len(text), limit), 8), len(text) / 100, dtype=dtype))
spec = importlib.util.spec_from_file_location("prepared_launcher", launcher)
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
runtime.DEVICE = "cpu"
runtime.check_gpu = lambda torch, expected: "Synthetic H100"
try:
    runtime.main(sys.argv[2:])
except (OSError, ValueError, RuntimeError, KeyError) as error:
    raise SystemExit(f"stopped: {error}")
print("encoders loaded:", sorted(loads))
print("revisions loaded:", sorted(set(loads.values())))
"""
# Stands in for the ESM-2 150M revision that the recorded identity pins for extraction.
PINNED = "f" * 40
SMALL_CONFIG = {"lr": 0.001, "weight_decay": 1e-05, "batch_size": 8, "max_epochs": 1,
                "early_stopping_patience": 1, "max_tokens": 1024, "positive_weight": "balanced",
                "selection_metric": None, "seed": 0, "microbatch": 4}


def load_module(path):
    spec = importlib.util.spec_from_file_location(f"pair_tables_test_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_only_import(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "shared_code", "nbformat", "nbclient", "nbconvert"}:
        raise AssertionError(f"Source-only execution imported {name}")
    return real_import(name, *args, **kwargs)


class PairTablesNewtonTests(unittest.TestCase):
    def test_schedule_declares_every_table_split_and_seed_once(self):
        runtime = load_module(RECIPE / "run_pair_tables.py")
        with (RECIPE / "batches.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))

        self.assertCountEqual(
            [(row["table"], row["held_out"], int(row["seed"]), int(row["fits"])) for row in rows],
            [(table, split, seed, 6) for table in runtime.TABLES
             for split in runtime.SPLITS for seed in runtime.SEEDS],
        )

    def test_recorded_identity_covers_each_table_under_the_rpi2241_recipe(self):
        runtime = load_module(RECIPE / "run_pair_tables.py")
        prepare = load_module(RECIPE / "package_spec.py")
        reference = json.loads((RECIPE / "input-identity.json").read_bytes())
        partner = json.loads((ROOT / "execution/arcc/partner_tasks/input-identity.json").read_bytes())

        self.assertEqual(runtime.TABLES, prepare.TABLES)
        self.assertEqual(set(reference["tables"]), set(runtime.TABLES))
        # One training recipe and one split seed across all six partner tables.
        self.assertEqual(reference["config"], partner["config"])
        self.assertEqual(reference["split_seed"], partner["split_seed"])
        sides = {table: {side: (entry["modality"], entry["encoder"])
                         for side, entry in record["entities"].items()}
                 for table, record in reference["tables"].items()}
        self.assertEqual(sides["dapseq"], {"left": ("dna", "hyenadna"),
                                           "right": ("protein", "esm2_150m")})
        self.assertEqual(sides["npinter-matched"], {"left": ("rna", "rinalmo"),
                                                    "right": ("protein", "esm2_150m")})
        # The ROBIN table is the recipe's only RNA with small molecule pair, and it reuses
        # the RNA and ligand encoders the other four tables already pinned.
        self.assertEqual(sides["robin-rna"], {"left": ("rna", "rinalmo"),
                                              "right": ("ligand", "chemberta")})
        self.assertEqual(reference["tables"]["robin-rna"]["table"]["kind"], "binding")
        # The continuous ROBIN table reads the same two encoders. Its label is a microarray
        # Z-score, carried as the continuous kind and scored the way the affinity tables are.
        self.assertEqual(sides["robin-rna-signal"], sides["robin-rna"])
        self.assertEqual(reference["tables"]["robin-rna-signal"]["table"]["kind"], "affinity")
        # Every side is embedded from an exact commit, and the RNA and protein encoders
        # from the commits the RPI2241 extraction pinned.
        revisions = {entry["encoder"]: entry["revision"]
                     for record in reference["tables"].values()
                     for entry in record["entities"].values()}
        self.assertEqual(set(revisions), {"hyenadna", "esm2_150m", "chemberta", "rinalmo"})
        for revision in revisions.values():
            self.assertRegex(revision, "^[0-9a-f]{40}$")
        self.assertEqual(revisions["rinalmo"], partner["extraction_revisions"]["left"])
        self.assertEqual(revisions["esm2_150m"], partner["extraction_revisions"]["right"])
        for table in ("davis", "kiba"):
            self.assertEqual(sides[table], {"left": ("protein", "esm2_150m"),
                                            "right": ("ligand", "chemberta")})
            self.assertEqual(reference["tables"][table]["table"]["kind"], "affinity")
        for record in reference["tables"].values():
            self.assertEqual(set(record["recorded_splits"]), set(runtime.SPLITS))

    def test_batch_index_names_one_schedule_row_and_nothing_outside_it(self):
        runtime = load_module(RECIPE / "run_pair_tables.py")
        self.assertEqual(runtime.batch_row(RECIPE, 0), ("dapseq", "left", 0))
        self.assertEqual(runtime.batch_row(RECIPE, 35), ("npinter-matched", "both", 2))
        self.assertEqual(runtime.batch_row(RECIPE, 44), ("robin-rna", "both", 2))
        self.assertEqual(runtime.batch_row(RECIPE, 45), ("robin-rna-signal", "left", 0))
        self.assertEqual(runtime.batch_row(RECIPE, 53), ("robin-rna-signal", "both", 2))
        for index in (-1, 54):
            with self.assertRaisesRegex(ValueError, "rows 0 to 53"):
                runtime.batch_row(RECIPE, index)
        for arguments in (["--batch", "0", "--seed", "1"], ["--batch", "0", "--table", "kiba"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                runtime.main(arguments)

    def test_gpu_work_refuses_login_shell_before_importing_models(self):
        runtime = load_module(RECIPE / "run_pair_tables.py")
        for arguments in (["--extract", "--table", "dapseq"], ["--batch", "0"],
                          ["--table", "dapseq", "--split", "both", "--seed", "0"]):
            with (
                patch.object(runtime, "verify_package", return_value="source"),
                patch.dict(os.environ, {}, clear=True),
                patch("builtins.__import__", side_effect=source_only_import),
                self.assertRaisesRegex(RuntimeError, "Slurm"),
            ):
                runtime.main(arguments)

    def prepared_fixture(self, real_sources=False, identity=None):
        prepare = load_module(RECIPE / "package_spec.py")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name).resolve() / "source"
        target = source.with_name("upload")
        git_state = {"source_commit": "a" * 40, "source_git_status": "", "source_dirty": False}
        git = patch.object(prepare.base, "git_state", return_value=git_state)
        git.start()
        self.addCleanup(git.stop)

        fixture_paths = [
            *prepare.SHARED, *(prepare.RECIPE + item for item in prepare.RUNTIME),
            "execution/arcc/requirements.txt", "execution/arcc/newton_layout.py",
            "Code/stage4/partner_tasks.ipynb",
            "Code/stage4/data/pairs/dapseq/pairs.csv",
            "Code/stage4/results/partner_tasks/dapseq/held_out_both/concat__seed0.json",
        ]
        for relative in fixture_paths:
            file = source / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(f"Invented fixture for {relative}", encoding="utf-8")
        copied = ["execution/arcc/newton_layout.py"] + [prepare.RECIPE + name
                  for name in ("run_pair_tables.py", "benchmark_kiba.py", "batches.tsv",
                               "input-identity.json")]
        if real_sources:
            copied += prepare.SHARED
        for relative in copied:
            (source / relative).write_bytes((ROOT / relative).read_bytes())
        if identity is not None:
            (source / prepare.RECIPE / "input-identity.json").write_text(
                json.dumps(identity), encoding="utf-8")
        prepare.write_package(prepare.inventory(source), target)
        return prepare, source, target

    def test_package_is_source_only_and_updates_preserve_staged_inputs(self):
        prepare, source, target = self.prepared_fixture()
        destinations = {path.relative_to(target).as_posix()
                        for path in target.rglob("*") if path.is_file()}
        self.assertEqual(destinations, {*prepare.SHARED, *prepare.RUNTIME, "requirements.txt", "newton_layout.py",
                                        "source-snapshot.json"})
        with (
            patch("builtins.__import__", side_effect=source_only_import),
            patch.object(sys, "dont_write_bytecode", True),
            redirect_stdout(StringIO()),
        ):
            runtime = load_module(target / "run_pair_tables.py")
            runtime.main(["--verify-only"])

        staged = target / "inputs/dapseq/pairs.csv"
        staged.parent.mkdir(parents=True)
        staged.write_bytes(b"existing payload")
        (source / prepare.RECIPE / "README.md").write_bytes(b"updated instructions")
        plan = prepare.inventory(source)
        roots = {"maintained_repository": source}
        update = prepare.support.update_package
        self.assertEqual(update("pair_tables", plan, target, roots)["changed"], ["README.md"])
        self.assertTrue(update("pair_tables", plan, target, roots, apply=True)["applied"])
        self.assertEqual(staged.read_bytes(), b"existing payload")

    # -------- Two invented tables through the prepared launcher on a CPU --------

    def staged_fixture(self, affinity_name="davis"):
        """A prepared package with a small binding table and a small affinity table staged."""
        import numpy as np
        import pandas as pd

        sys.path.insert(0, str(ROOT / "Code"))
        self.addCleanup(sys.path.remove, str(ROOT / "Code"))
        from shared_code.fusion import (entity_embeddings, pair_sources, pair_study,
                                        pair_tasks)

        rng = np.random.default_rng(0)

        def strings(prefix, count, alphabet, low, high):
            return {f"{prefix}{index:02d}": "".join(rng.choice(list(alphabet),
                                                               size=int(rng.integers(low, high))))
                    for index in range(count)}

        regions = strings("region", 24, "ACGT", 20, 30)
        factors = strings("factor", 12, "ACDEFGHIKLMNPQRSTVWY", 15, 25)
        kinases = strings("kinase", 24, "ACDEFGHIKLMNPQRSTVWY", 15, 25)
        ligands = strings("ligand", 12, "CNO", 6, 12)
        binding = pd.DataFrame([
            {"left": a, "right": b, "label": int((i + j) % 2),
             "provenance": "measured_positive" if (i + j) % 2 else "artificial_sampled"}
            # Half of the grid stays unrecorded, which the partner-reassignment control needs.
            for i, a in enumerate(regions) for j, b in enumerate(factors) if (i + 2 * j) % 4 < 2])
        affinity = pd.DataFrame([
            {"left": a, "right": b, "label": round(float(rng.normal(6, 1)), 3),
             "provenance": "measured_positive", "endpoint": "pKd"}
            for a in kinases for b in ligands])
        frames = {
            "dapseq": pair_tasks.PairFrame("dapseq", binding, regions, factors, {}, {},
                                           "binding", "dna", "protein"),
            affinity_name: pair_tasks.PairFrame(affinity_name, affinity, kinases, ligands, {}, {},
                                          "affinity", "protein", "ligand"),
        }
        # The identity describes the tables as the reader returns them from disk.
        built = tempfile.TemporaryDirectory()
        self.addCleanup(built.cleanup)
        identity = {"schema": "pair-tables.input-identity.v1", "split_seed": 42,
                    "config": SMALL_CONFIG, "tables": {}}
        for name, frame in frames.items():
            pair_sources.write_pair_dataset(frame, Path(built.name) / name)
            frame = pair_sources.read_pair_dataset(Path(built.name) / name)
            entities = {}
            for side in pair_tasks.SIDES:
                encoder = entity_embeddings.encoder_for(frame.modality(side))
                names, texts = entity_embeddings.inputs_for(encoder, frame.sequences(side))
                entities[side] = {
                    "modality": frame.modality(side), "encoder": encoder.key,
                    "checkpoint": encoder.checkpoint, "revision": encoder.revision or PINNED,
                    "entities": len(names),
                    "input_sha256": entity_embeddings.identity_fingerprint(names, texts)}
            identity["tables"][name] = {
                "table": pair_study.table_record(frame),
                "recorded_splits": {
                    held_out: pair_study.split_record(
                        pair_tasks.disjoint_split(frame, held_out=held_out, seed=42))
                    for held_out in pair_tasks.HELD_OUT},
                "entities": entities}

        _, _, target = self.prepared_fixture(real_sources=True, identity=identity)
        shutil.copytree(built.name, target / "inputs", dirs_exist_ok=True)
        return target

    def launch(self, target, *arguments, slurm_job="123"):
        environment = {key: value for key, value in os.environ.items() if key != "SLURM_JOB_ID"}
        if slurm_job:
            environment["SLURM_JOB_ID"] = slurm_job
        return subprocess.run(
            [sys.executable, "-B", "-c", CPU_DRIVER, str(target / "run_pair_tables.py"),
             *arguments],
            capture_output=True, text=True, env=environment, cwd=target.parent)

    def test_binding_table_is_checked_embedded_once_and_fitted(self):
        target = self.staged_fixture()
        job = ("--table", "dapseq", "--split", "left", "--seed", "1")
        output = target / "outputs/pair-tables-newton/dapseq"
        caches = target / "inputs/pair_entities/dapseq"

        checked = self.launch(target, "--verify-table", "--table", "dapseq", slurm_job=None)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn("144 pairs (binding)", checked.stdout)
        self.assertIn("No caches opened", checked.stdout)

        for early in (self.launch(target, *job),
                      self.launch(target, "--verify-inputs", "--table", "dapseq", slurm_job=None)):
            self.assertNotEqual(early.returncode, 0)
            self.assertIn("run --extract", early.stderr)
        self.assertFalse(output.exists())

        embedded = self.launch(target, "--extract", "--table", "dapseq")
        self.assertEqual(embedded.returncode, 0, embedded.stderr)
        self.assertIn("encoders loaded: ['esm2_150m', 'hyenadna']", embedded.stdout)
        # ESM-2 150M has no revision in the encoder registry; the recorded pin reaches it.
        self.assertIn(PINNED, embedded.stdout)
        self.assertEqual(sorted(path.name for path in caches.iterdir() if path.is_dir()),
                         ["left__dna__hyenadna", "right__protein__esm2_150m"])
        extraction = json.loads((caches / "extraction.json").read_bytes())
        self.assertEqual(extraction["state"], "complete")
        self.assertEqual(extraction["models"]["right"]["revision"], PINNED)
        self.assertEqual(extraction["initial_job"], "123")
        metadata = caches / "right__protein__esm2_150m/entities.json"
        self.assertEqual(json.loads(metadata.read_bytes())["revision"], PINNED)
        self.assertIn(metadata.relative_to(target).as_posix(), extraction["cache_sha256"])

        repeated = self.launch(target, "--extract", "--table", "dapseq")
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        self.assertIn("encoders loaded: []", repeated.stdout)
        ready = self.launch(target, "--verify-inputs", "--table", "dapseq", slurm_job=None)
        self.assertEqual(ready.returncode, 0, ready.stderr)
        self.assertIn("dapseq entity caches: extracted and matching", ready.stdout)

        # Row 1 of the schedule is dapseq with the left side held out at seed 1.
        fitted = self.launch(target, "--batch", "1")
        self.assertEqual(fitted.returncode, 0, fitted.stderr)
        self.assertIn("6/6 fit records complete (0 reused", fitted.stdout)
        fits = sorted((output / "held_out_left").glob("*__seed1.json"))
        self.assertEqual(len(fits), 6)
        pinned = json.loads((output / "run-inputs.json").read_bytes())
        self.assertEqual(pinned["caches"]["left"]["encoder"], "hyenadna")
        self.assertEqual(pinned["caches"]["right"]["revision"], PINNED)
        self.assertIn("inputs/pair_entities/dapseq/extraction.json", pinned["cache_sha256"])
        record = json.loads(fits[0].read_bytes())
        self.assertEqual(record["producer"]["partner_execution"]["slurm_job_id"], "123")

        again = self.launch(target, *job, slurm_job="456")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("(6 reused", again.stdout)

        # A new extraction cannot replace the caches a Newton run was fitted from.
        (caches / "extraction.json").write_text(
            json.dumps({**extraction, "state": "building"}), encoding="utf-8")
        replaced = self.launch(target, "--extract", "--table", "dapseq")
        self.assertNotEqual(replaced.returncode, 0)
        self.assertIn("cannot replace the inputs", replaced.stderr)
        (caches / "extraction.json").write_text(json.dumps(extraction, indent=2) + "\n",
                                                encoding="utf-8")

        # A cache file rewritten after extraction is refused, even if it still loads.
        original = metadata.read_bytes()
        metadata.write_bytes(original + b"\n")
        rewritten = self.launch(target, "--verify-inputs", "--table", "dapseq", slurm_job=None)
        self.assertNotEqual(rewritten.returncode, 0)
        self.assertIn("changed after extraction completed", rewritten.stderr)
        metadata.write_bytes(original)

        # A changed sequence no longer matches the recorded table or its cache.
        entities = target / "inputs/dapseq/dna.fasta"
        entities.write_text(entities.read_text(encoding="utf-8").replace("A", "C", 1),
                            encoding="utf-8")
        changed = self.launch(target, "--verify-table", "--table", "dapseq", slurm_job=None)
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("sequences differ", changed.stderr)

    def test_interrupted_extraction_resumes_only_under_the_same_plan(self):
        target = self.staged_fixture()
        record = target / "inputs/pair_entities/dapseq/extraction.json"
        self.assertEqual(self.launch(target, "--extract", "--table", "dapseq").returncode, 0)
        complete = json.loads(record.read_bytes())
        building = {key: value for key, value in complete.items()
                    if key not in ("completion_job", "cache_sha256")}

        record.write_text(json.dumps({**building, "state": "building"}), encoding="utf-8")
        resumed = self.launch(target, "--extract", "--table", "dapseq", slurm_job="456")
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn("encoders loaded: []", resumed.stdout)
        finished = json.loads(record.read_bytes())
        self.assertEqual((finished["state"], finished["initial_job"], finished["completion_job"]),
                         ("complete", "123", "456"))
        self.assertEqual(finished["cache_sha256"], complete["cache_sha256"])

        record.write_text(json.dumps({**building, "state": "building",
                                      "source_snapshot_sha256": "0" * 64}), encoding="utf-8")
        other = self.launch(target, "--extract", "--table", "dapseq")
        self.assertNotEqual(other.returncode, 0)
        self.assertIn("different sources, inputs, models or runtime", other.stderr)

        # Caches with no record of how they were made are not adopted.
        record.unlink()
        unknown = self.launch(target, "--extract", "--table", "dapseq")
        self.assertNotEqual(unknown.returncode, 0)
        self.assertIn("without an extraction record", unknown.stderr)

    def test_kiba_benchmark_does_not_publish_fits_or_mix_execution_modes(self):
        target = self.staged_fixture("kiba")
        embedded = self.launch(target, "--extract", "--table", "kiba")
        self.assertEqual(embedded.returncode, 0, embedded.stderr)
        output = target / "outputs/pair-tables-newton/kiba"
        check = self.launch(target, "--batch", "23", "--benchmark-kiba")
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn("Paired updates passed", check.stdout)
        self.assertFalse(output.exists())
        fitted = self.launch(target, "--batch", "23", "--fast-kiba")
        self.assertEqual(fitted.returncode, 0, fitted.stderr)
        self.assertEqual(len(list((output / "held_out_right").glob("*.json"))), 6)
        self.assertFalse(list(output.rglob("*.epoch.pt")))
        mixed = self.launch(target, "--batch", "23")
        self.assertNotEqual(mixed.returncode, 0)
        self.assertIn("different snapshot", mixed.stderr)

    def test_affinity_table_with_a_ligand_side_is_embedded_and_fitted(self):
        target = self.staged_fixture()
        embedded = self.launch(target, "--extract", "--table", "davis")
        self.assertEqual(embedded.returncode, 0, embedded.stderr)
        self.assertIn("encoders loaded: ['chemberta', 'esm2_150m']", embedded.stdout)

        fitted = self.launch(target, "--table", "davis", "--split", "both", "--seed", "0")
        self.assertEqual(fitted.returncode, 0, fitted.stderr)
        fits = sorted((target / "outputs/pair-tables-newton/davis/held_out_both").glob("*.json"))
        self.assertEqual(len(fits), 6)
        self.assertIn("spearman", json.dumps(json.loads(fits[0].read_bytes())))

        ready = self.launch(target, "--verify-inputs", "--table", "davis", slurm_job=None)
        self.assertEqual(ready.returncode, 0, ready.stderr)
        self.assertIn("davis entity caches: extracted and matching", ready.stdout)
        checked = self.launch(target, "--verify-table", slurm_job=None)
        self.assertNotEqual(checked.returncode, 0)   # kiba is declared but not staged here
        self.assertIn("Stage the built kiba table", checked.stderr)
        self.assertIn("Verified davis", checked.stdout)


if __name__ == "__main__":
    unittest.main()
