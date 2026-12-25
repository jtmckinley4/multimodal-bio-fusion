"""Synthetic preparation, input and launch checks for the logit-correction Newton recipe."""

from builtins import __import__ as real_import
from contextlib import redirect_stderr, redirect_stdout
import csv
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "execution/arcc/logit_correction"
# Loads the prepared launcher in a fresh interpreter, so it imports the packaged
# shared code and reads the packaged CSVs rather than this checkout's.
CPU_DRIVER = """
import importlib.util, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))
spec = importlib.util.spec_from_file_location("prepared_launcher", sys.argv[1])
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
runtime.SETTINGS = {"channels": 3, "tconv": "equation", "max_epochs": 2, "batch_size": 4}
runtime.DEVICE = "cpu"
runtime.check_gpu = lambda torch, expected: "Synthetic H100"
try:
    runtime.main(sys.argv[2:])
except (OSError, ValueError, RuntimeError, KeyError) as error:
    raise SystemExit(f"stopped: {error}")
"""


def load_module(path):
    spec = importlib.util.spec_from_file_location(f"logit_test_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_only_import(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "shared_code", "nbformat", "nbclient", "nbconvert"}:
        raise AssertionError(f"Source-only execution imported {name}")
    return real_import(name, *args, **kwargs)


class LogitCorrectionNewtonTests(unittest.TestCase):
    def test_schedule_declares_every_encoder_set_and_seed_once(self):
        runtime = load_module(RECIPE / "run_logit_correction.py")
        with (RECIPE / "batches.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))

        self.assertCountEqual(
            [(row["set"], int(row["seed"]), int(row["fits"])) for row in rows],
            [(name, seed, runtime.FITS) for name in runtime.SETS for seed in runtime.SEEDS],
        )

    def test_launcher_and_package_declare_the_same_panel(self):
        runtime = load_module(RECIPE / "run_logit_correction.py")
        prepare = load_module(RECIPE / "package_spec.py")
        self.assertEqual(runtime.BENCHMARKS, prepare.BENCHMARKS)
        self.assertEqual(tuple(runtime.SETS), prepare.SETS)
        self.assertEqual(runtime.FITS, prepare.FITS)
        self.assertEqual(set(runtime.ANCHORS), set(runtime.SETS))

    def test_batch_index_names_one_schedule_row_and_nothing_outside_it(self):
        runtime = load_module(RECIPE / "run_logit_correction.py")
        self.assertEqual(runtime.batch_row(RECIPE, 0), ("original", 0))
        self.assertEqual(runtime.batch_row(RECIPE, 5), ("mrnafm", 2))
        for index in (-1, 6):
            with self.assertRaisesRegex(ValueError, "rows 0 to 5"):
                runtime.batch_row(RECIPE, index)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            runtime.main(["--batch", "0", "--seed", "1", "--cache-root", "."])

    def test_gpu_check_refuses_cpu_or_another_gpu(self):
        runtime = load_module(RECIPE / "run_logit_correction.py")
        torch = Mock()
        with patch.dict(os.environ, {"SLURM_JOB_ID": "123"}):
            torch.cuda.is_available.return_value = False
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                runtime.check_gpu(torch, "NVIDIA H100 PCIe")
            torch.cuda.get_device_name.assert_not_called()

            torch.cuda.is_available.return_value = True
            torch.cuda.device_count.return_value = 1
            torch.cuda.get_device_name.return_value = "NVIDIA A100"
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                runtime.check_gpu(torch, "NVIDIA H100 PCIe")

            torch.cuda.get_device_name.return_value = "NVIDIA H100 PCIe"
            self.assertEqual(runtime.check_gpu(torch, "NVIDIA H100 PCIe"), "NVIDIA H100 PCIe")

    def test_training_refuses_login_shell_before_importing_models(self):
        runtime = load_module(RECIPE / "run_logit_correction.py")
        with (
            patch.object(runtime, "verify_package", return_value="source"),
            patch.dict(os.environ, {}, clear=True),
            patch("builtins.__import__", side_effect=source_only_import),
            self.assertRaisesRegex(RuntimeError, "Slurm"),
        ):
            runtime.main(["--set", "original", "--seed", "0", "--cache-root", "."])

    def prepared_fixture(self, real_sources=False):
        prepare = load_module(RECIPE / "package_spec.py")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        source = Path(temporary.name).resolve() / "source"
        target = source.with_name("upload")
        git_state = {"source_commit": "a" * 40, "source_git_status": "", "source_dirty": False}
        git = patch.object(prepare, "git_state", return_value=git_state)
        git.start()
        self.addCleanup(git.stop)

        fixture_paths = [
            *prepare.SHARED, *prepare.BENCHMARKS.values(),
            *(prepare.RECIPE + item for item in prepare.RUNTIME),
            "execution/arcc/requirements.txt", "execution/arcc/newton_layout.py",
            "Code/stage3/coupled_mamba_reference.ipynb",
            "Code/stage3/embeddings/ecoli_proteins/rnafm/shard_00000.npz",
            "Code/stage4/results/tier4_designs/ecoli_proteins/saved-fit.json",
        ]
        for relative in fixture_paths:
            file = source / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(f"Invented fixture for {relative}", encoding="utf-8")
        copied = ["execution/arcc/newton_layout.py"] + [prepare.RECIPE + name for name in ("run_logit_correction.py", "batches.tsv")]
        if real_sources:
            copied += prepare.SHARED
        for relative in copied:
            (source / relative).write_bytes((ROOT / relative).read_bytes())
        return prepare, source, target

    def test_package_inventory_and_source_only_verification_exclude_caches_and_fits(self):
        prepare, source, target = self.prepared_fixture()
        plan = prepare.inventory(source)
        prepare.write_package(plan, target)
        destinations = {item["destination"] for item in plan["files"]}
        self.assertEqual(destinations, {*prepare.SHARED, *prepare.BENCHMARKS.values(),
                                        *prepare.RUNTIME, "requirements.txt", "newton_layout.py"})
        self.assertTrue((target / "source-snapshot.json").is_file())
        self.assertFalse((target / "Code/stage3").exists())
        self.assertFalse((target / "Code/stage4").exists())

        before = sorted(target.rglob("*"))
        with (
            patch("builtins.__import__", side_effect=source_only_import),
            patch.object(sys, "dont_write_bytecode", True),
            redirect_stdout(StringIO()),
        ):
            runtime = load_module(target / "run_logit_correction.py")
            runtime.main(["--verify-only"])
        self.assertEqual(before, sorted(target.rglob("*")))
        (target / "datasets/E.Coli_proteins.csv").write_bytes(b"changed rows")
        with (
            patch("builtins.__import__", side_effect=source_only_import),
            self.assertRaisesRegex(ValueError, "Missing or changed prepared source"),
        ):
            runtime.main(["--verify-only"])

    def test_workspace_update_preserves_fit_outputs(self):
        prepare, source, target = self.prepared_fixture()
        prepare.write_package(prepare.inventory(source), target)
        fit = target / "outputs/logit-correction-newton/ecoli_proteins/saved-fit.json"
        fit.parent.mkdir(parents=True, exist_ok=True)
        fit.write_bytes(b"existing payload")
        revised = b"updated instructions"
        (source / prepare.RECIPE / "README.md").write_bytes(revised)
        plan = prepare.inventory(source)
        roots = {"maintained_repository": source}
        update = prepare.support.update_package
        self.assertEqual(update("logit_correction", plan, target, roots)["changed"], ["README.md"])
        self.assertTrue(update("logit_correction", plan, target, roots, apply=True)["applied"])
        self.assertEqual((target / "README.md").read_bytes(), revised)
        self.assertEqual(fit.read_bytes(), b"existing payload")

    # -------- One benchmark through the prepared launcher on a CPU --------

    def staged_fixture(self):
        """A prepared package with invented E. coli rows and matching token caches."""
        import numpy as np
        import pandas as pd

        sys.path.insert(0, str(ROOT / "Code"))
        self.addCleanup(sys.path.remove, str(ROOT / "Code"))
        from shared_code.encoders import ENCODERS
        from shared_code.fusion import token_embeddings as tokens

        prepare, source, target = self.prepared_fixture(real_sources=True)
        rng = np.random.default_rng(0)
        lengths = [30, 45, 60, 33, 48, 63, 36, 51, 66, 39, 54, 69, 42, 57, 72, 30, 45, 60]
        sequences = ["ATG" + "".join(rng.choice(list("ACGT"), size=n - 3)) for n in lengths]
        rows = pd.DataFrame({
            "Sequence": sequences, "Value": [index % 3 for index in range(len(lengths))],
            "Split": ["train"] * 9 + ["val"] * 3 + ["test"] * 6,
        })
        rows.to_csv(source / prepare.BENCHMARKS["ecoli_proteins"], index=False)
        prepare.write_package(prepare.inventory(source), target)

        cache_root = target.with_name("embeddings")
        token_counts = {"dna": [n // 6 + n % 6 for n in lengths], "rna": lengths,
                        "prot": [n // 3 for n in lengths]}
        for modality, key in prepare.ENCODERS.items():
            encoder = ENCODERS[key]
            directory = cache_root / "ecoli_proteins" / key
            directory.mkdir(parents=True)
            shard = directory / "shard_00000.npz"
            tokens._write_shard(shard, [rng.normal(size=(count, 8)).astype(np.float16)
                                        for count in token_counts[modality]])
            meta = {"shard_version": 1, "encoder": key, "checkpoint": encoder.checkpoint,
                    "revision": encoder.revision or "", "max_len": encoder.max_len,
                    "dtype": "float16", "n_sequences": len(lengths), "chunk_size": len(lengths),
                    "n_shards": 1,
                    "input_sha256": tokens.input_fingerprint(
                        tokens.inputs_for_rows(encoder, sequences)),
                    "shards": [{"name": shard.name, "sha256": tokens.file_fingerprint(shard)}]}
            (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return target, cache_root

    def launch(self, target, *arguments, slurm_job="123"):
        environment = {key: value for key, value in os.environ.items() if key != "SLURM_JOB_ID"}
        if slurm_job:
            environment["SLURM_JOB_ID"] = slurm_job
        return subprocess.run(
            [sys.executable, "-B", "-c", CPU_DRIVER, str(target / "run_logit_correction.py"),
             *arguments],
            capture_output=True, text=True, env=environment, cwd=target.parent)

    def test_inputs_verify_then_one_job_fits_the_anchor_folds_and_correctors_and_resumes(self):
        target, cache_root = self.staged_fixture()
        job = ("--set", "original", "--seed", "1", "--cache-root", str(cache_root))
        output = target / "outputs/logit-correction-newton/original"

        checked = self.launch(target, "--verify-inputs", "--set", "original",
                              "--cache-root", str(cache_root), slurm_job=None)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn("18 rows", checked.stdout)
        self.assertIn("No fits started", checked.stdout)
        self.assertFalse(output.exists())

        first = self.launch(target, *job)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("15/15 fit records complete", first.stdout)
        fits = sorted(output.glob("*__seed1.json"))
        names = {path.name for path in fits}
        self.assertEqual(len(fits), 15)
        self.assertEqual({name for name in names if name.startswith("anchor__")},
                         {"anchor__final__seed1.json",
                          *(f"anchor__fold{fold}__seed1.json" for fold in range(5))})
        self.assertEqual({name for name in names if name.startswith("correction__")},
                         {f"correction__{aux}__{control}__seed1.json"
                          for aux in ("dna", "rna", "dna+rna")
                          for control in ("real", "shuffle", "random")})
        pinned = json.loads((output / "run-inputs.json").read_bytes())
        self.assertEqual((pinned["set"], pinned["anchor"]), ("original", "prot"))

        # Every training row is predicted by an anchor that was not fitted on it or its copies.
        held = []
        for fold in range(5):
            record = json.loads((output / f"anchor__fold{fold}__seed1.json").read_bytes())
            held += record["predictions"]["held"]["positions"]
            self.assertEqual(record["identity"]["part"], f"fold{fold}")
        self.assertEqual(sorted(held), list(range(9)))
        final = json.loads((output / "anchor__final__seed1.json").read_bytes())
        self.assertEqual(final["predictions"]["test"]["positions"], list(range(12, 18)))

        real = json.loads((output / "correction__dna+rna__real__seed1.json").read_bytes())
        test = real["test"]
        self.assertEqual(test["positions"], list(range(12, 18)))
        self.assertEqual(test["anchor_logits"], final["predictions"]["test"]["logits"])
        self.assertEqual(len(test["logits"][0]), 3)
        self.assertEqual(real["producer"]["slurm_job_id"], "123")

        saved = {path: path.read_bytes() for path in fits}
        again = self.launch(target, *job, slurm_job="456")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(saved, {path: path.read_bytes() for path in fits})

        # A fit made under another identity is refused, not replaced.
        record = json.loads(fits[0].read_bytes())
        record["identity"]["anchor"] = "rna"
        fits[0].write_text(json.dumps(record), encoding="utf-8")
        foreign = self.launch(target, *job)
        self.assertNotEqual(foreign.returncode, 0)
        self.assertIn("different identity", foreign.stderr)

    def test_cache_without_extraction_fingerprint_or_with_changed_bytes_is_refused(self):
        target, cache_root = self.staged_fixture()
        arguments = ("--verify-inputs", "--set", "original", "--cache-root", str(cache_root))
        metadata = cache_root / "ecoli_proteins/rnafm/meta.json"
        original = metadata.read_bytes()

        meta = json.loads(original)
        del meta["input_sha256"]
        metadata.write_text(json.dumps(meta), encoding="utf-8")
        legacy = self.launch(target, *arguments, slurm_job=None)
        self.assertNotEqual(legacy.returncode, 0)
        self.assertIn("provenance", legacy.stderr)

        meta = json.loads(original)
        meta["shards"][0]["sha256"] = "0" * 64
        metadata.write_text(json.dumps(meta), encoding="utf-8")
        changed = self.launch(target, *arguments, slurm_job=None)
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("contents differ", changed.stderr)
        self.assertFalse((target / "outputs/logit-correction-newton/original").exists())


if __name__ == "__main__":
    unittest.main()
