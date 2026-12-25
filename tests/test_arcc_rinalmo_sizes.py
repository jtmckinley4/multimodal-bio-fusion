"""Synthetic preparation, input and launch checks for the RiNALMo-size Newton recipe."""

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
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "execution/arcc/rinalmo_sizes"
# Loads the prepared launcher in a fresh interpreter, so it imports the packaged
# shared code and reads the packaged CSV rather than this checkout's.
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
    spec = importlib.util.spec_from_file_location(f"sizes_test_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RinalmoSizeNewtonTests(unittest.TestCase):
    def test_schedule_declares_every_size_and_seed_once_with_its_fit_count(self):
        runtime = load_module(RECIPE / "run_rinalmo_sizes.py")
        with (RECIPE / "batches.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(
            [(row["size"], int(row["seed"]), int(row["fits"])) for row in rows],
            [(size, seed, len(runtime.ARMS)) for size in runtime.SIZES for seed in runtime.SEEDS])
        # Two sizes, each alone, MIL gated and concatenated, at three seeds.
        self.assertEqual(sum(int(row["fits"]) for row in rows), 18)
        self.assertEqual(runtime.batch_row(RECIPE, 0), ("rinalmo_micro", 0))
        self.assertEqual(runtime.batch_row(RECIPE, 5), ("rinalmo_giga", 2))
        for index in (-1, 6):
            with self.assertRaisesRegex(ValueError, "rows 0 to 5"):
                runtime.batch_row(RECIPE, index)

    def test_both_sizes_are_pinned_registry_encoders_with_megas_inputs(self):
        runtime = load_module(RECIPE / "run_rinalmo_sizes.py")
        prepare = load_module(RECIPE / "package_spec.py")
        sys.path.insert(0, str(ROOT / "Code"))
        self.addCleanup(sys.path.remove, str(ROOT / "Code"))
        from shared_code.encoders import ENCODERS
        from shared_code.fusion import heads, token_embeddings

        self.assertEqual(runtime.SIZES, prepare.SIZES)
        self.assertEqual(runtime.ARMS, prepare.ARMS)
        mega = ENCODERS["rinalmo"]
        for size in runtime.SIZES:
            encoder = ENCODERS[size]
            self.assertEqual(len(encoder.revision), 40)
            self.assertNotEqual(encoder.checkpoint, mega.checkpoint)
            # Same alphabet, token limit and one token per nucleotide as the Mega checkpoint.
            self.assertEqual((encoder.modality, encoder.alphabet, encoder.max_len),
                             (mega.modality, mega.alphabet, mega.max_len))
            self.assertEqual(token_embeddings.NUCLEOTIDES_PER_TOKEN[size],
                             token_embeddings.NUCLEOTIDES_PER_TOKEN["rinalmo"])
        for arm in runtime.ARMS:
            self.assertTrue(arm == "unimodal:rna" or arm in heads.FUSIONS)
            expected = runtime.MIL_ENTROPY if arm == "mil" else 0.0
            self.assertEqual(runtime.config_for(arm, 1).entropy_lambda, expected)
        with self.assertRaisesRegex(ValueError, "arm must be one of"):
            runtime.config_for("cross", 0)

    def test_extraction_plans_each_cache_once_and_refuses_a_login_shell(self):
        runtime = load_module(RECIPE / "run_rinalmo_sizes.py")
        sys.path.insert(0, str(ROOT / "Code"))
        self.addCleanup(sys.path.remove, str(ROOT / "Code"))
        self.assertEqual(runtime.cache_plan(runtime.SIZES),
                         [("ecoli_proteins", "ntv2_100m"), ("ecoli_proteins", "rinalmo_micro"),
                          ("ecoli_proteins", "rinalmo_giga"), ("ecoli_proteins", "esm2_8m")])
        self.assertEqual(len(runtime.cache_plan(("rinalmo_giga",))), 3)
        for arguments in (["--extract", "--cache-root", "."],
                          ["--size", "rinalmo_micro", "--seed", "0", "--cache-root", "."]):
            with (
                patch.object(runtime, "verify_package", return_value="source"),
                patch.dict(os.environ, {}, clear=True),
                self.assertRaisesRegex(RuntimeError, "Slurm"),
            ):
                runtime.main(arguments)
        for arguments in (["--extract", "--seed", "0", "--cache-root", "."],
                          ["--batch", "0", "--seed", "1", "--cache-root", "."]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                runtime.main(arguments)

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
            "datasets/Fungal_expression.csv",
        ]
        for relative in fixture_paths:
            file = source / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(f"Invented fixture for {relative}", encoding="utf-8")
        copied = ["execution/arcc/newton_layout.py"] + [prepare.RECIPE + name for name in ("run_rinalmo_sizes.py", "batches.tsv")]
        if real_sources:
            copied += prepare.SHARED
        for relative in copied:
            (source / relative).write_bytes((ROOT / relative).read_bytes())
        return prepare, source, target

    def test_package_holds_the_allowlist_and_verifies_without_caches(self):
        prepare, source, target = self.prepared_fixture()
        plan = prepare.inventory(source)
        prepare.write_package(plan, target)
        destinations = {item["destination"] for item in plan["files"]}
        self.assertEqual(destinations, {*prepare.SHARED, *prepare.BENCHMARKS.values(),
                                        *prepare.RUNTIME, "requirements.txt", "newton_layout.py"})
        # Only the E. coli table travels.
        self.assertFalse((target / "datasets/Fungal_expression.csv").exists())

        with redirect_stdout(StringIO()):
            runtime = load_module(target / "run_rinalmo_sizes.py")
            runtime.main(["--verify-only"])
        (target / "datasets/E.Coli_proteins.csv").write_bytes(b"changed rows")
        with self.assertRaisesRegex(ValueError, "Missing or changed prepared source"):
            runtime.main(["--verify-only"])

    # -------- One size through the prepared launcher on a CPU --------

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
        # Each size has its own width, as the real checkpoints do.
        staged = {"ntv2_100m": ([n // 6 + n % 6 for n in lengths], 8),
                  "rinalmo_micro": (lengths, 6), "rinalmo_giga": (lengths, 12),
                  "esm2_8m": ([n // 3 for n in lengths], 8)}
        for key, (counts, width) in staged.items():
            encoder = ENCODERS[key]
            directory = cache_root / "ecoli_proteins" / key
            directory.mkdir(parents=True)
            shard = directory / "shard_00000.npz"
            tokens._write_shard(shard, [rng.normal(size=(count, width)).astype(np.float16)
                                        for count in counts])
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
            [sys.executable, "-B", "-c", CPU_DRIVER, str(target / "run_rinalmo_sizes.py"),
             *arguments],
            capture_output=True, text=True, env=environment, cwd=target.parent)

    def test_inputs_verify_then_each_size_fits_its_three_arms_and_resumes(self):
        target, cache_root = self.staged_fixture()
        root = target / "outputs/rinalmo-sizes-newton"

        checked = self.launch(target, "--verify-inputs", "--cache-root", str(cache_root),
                              slurm_job=None)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertEqual(checked.stdout.count("18 rows"), 2)
        self.assertFalse(any(root.rglob("*.json")))

        # Row 1 of the schedule is Micro at seed 1; row 5 is Giga at seed 2.
        for batch, size, seed, width in (("1", "rinalmo_micro", 1, 6), ("5", "rinalmo_giga", 2, 12)):
            output = root / size
            first = self.launch(target, "--batch", batch, "--cache-root", str(cache_root))
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertIn("3/3 fit records complete", first.stdout)
            fits = sorted(output.glob(f"ecoli_proteins__*__seed{seed}.json"))
            self.assertEqual(
                [path.name for path in fits],
                [f"ecoli_proteins__concat__lambda0.0__ch3__equation__seed{seed}.json",
                 f"ecoli_proteins__mil__lambda0.01__ch3__equation__seed{seed}.json",
                 f"ecoli_proteins__unimodal-rna__lambda0.0__ch3__equation__seed{seed}.json"])
            pinned = json.loads((output / "run-inputs.json").read_bytes())
            self.assertEqual(pinned["encoders"],
                             {"dna": "ntv2_100m", "rna": size, "prot": "esm2_8m"})
            self.assertEqual(pinned["settings"]["mil"]["entropy_lambda"], 0.01)
            for path in fits:
                record = json.loads(path.read_bytes())
                self.assertEqual(record["config"]["seed"], seed)
                self.assertEqual(len(record["test_prediction"]), 6)
                self.assertEqual(record["producer"]["size_execution"]["slurm_job_id"], "123")
                self.assertEqual(record["identity"]["model"]["modalities"],
                                 ["rna"] if "unimodal" in path.name else ["dna", "rna", "prot"])

            saved = {path: path.read_bytes() for path in fits}
            again = self.launch(target, "--size", size, "--seed", str(seed),
                                "--cache-root", str(cache_root), slurm_job="456")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertEqual(again.stdout.count("already run"), 3)
            self.assertEqual(saved, {path: path.read_bytes() for path in fits})


if __name__ == "__main__":
    unittest.main()
