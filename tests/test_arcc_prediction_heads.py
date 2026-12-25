"""Synthetic preparation, input and launch checks for the prediction-head Newton recipe."""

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
RECIPE = ROOT / "execution/arcc/prediction_heads"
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
    spec = importlib.util.spec_from_file_location(f"heads_test_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PredictionHeadNewtonTests(unittest.TestCase):
    def test_schedule_declares_every_set_and_seed_once_with_its_fit_count(self):
        runtime = load_module(RECIPE / "run_prediction_heads.py")
        with (RECIPE / "batches.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertCountEqual(
            [(row["set"], int(row["seed"]), int(row["fits"])) for row in rows],
            [(name, seed, len(runtime.arms_of(name)) * len(runtime.heads_of(name)))
             for name in runtime.SETS for seed in runtime.SEEDS])
        # 216 fits of the plan's run order, and 48 more for the ablations on one set.
        self.assertEqual(sum(int(row["fits"]) for row in rows), 264)

    def test_the_plans_ablations_run_on_one_declared_set_and_come_last(self):
        runtime = load_module(RECIPE / "run_prediction_heads.py")
        prepare = load_module(RECIPE / "package_spec.py")
        self.assertEqual(runtime.ABLATIONS, prepare.ABLATIONS)
        self.assertEqual(runtime.ABLATION_SET, prepare.ABLATION_SET)
        self.assertIn(runtime.ABLATION_SET, runtime.SETS)
        for name in runtime.SETS:
            heads = runtime.heads_of(name)
            # Every set fits the plan's run order first, whatever else follows.
            self.assertEqual(heads[:len(runtime.HEADS)], runtime.HEADS)
            expected = runtime.ABLATIONS if name == runtime.ABLATION_SET else ()
            self.assertEqual(heads[len(runtime.HEADS):], expected)
        with self.assertRaisesRegex(ValueError, "set must be one of"):
            runtime.heads_of("not_a_set")

    def test_every_declared_head_and_ablation_is_a_head_the_code_can_build(self):
        runtime = load_module(RECIPE / "run_prediction_heads.py")
        sys.path.insert(0, str(ROOT / "Code"))
        self.addCleanup(sys.path.remove, str(ROOT / "Code"))
        from shared_code.fusion import prediction_heads

        for name in runtime.HEADS + runtime.ABLATIONS:
            self.assertIn(name, prediction_heads.HEADS)
        # The ablations are the plan's four, and each is an H5 variant.
        self.assertEqual(set(runtime.ABLATIONS), set(prediction_heads.H5_ABLATIONS))
        for name in runtime.ABLATIONS:
            self.assertEqual(prediction_heads.HEADS[name][0], "H5")

    def test_launcher_and_package_declare_the_same_panel(self):
        runtime = load_module(RECIPE / "run_prediction_heads.py")
        prepare = load_module(RECIPE / "package_spec.py")
        self.assertEqual(runtime.BENCHMARKS, prepare.BENCHMARKS)
        self.assertEqual(runtime.HEADS, prepare.HEADS)
        self.assertEqual({name: value[:3] for name, value in runtime.SETS.items()}, prepare.SETS)

    def test_every_listed_head_exists_and_every_fused_model_is_a_fusion_head(self):
        sys.path.insert(0, str(ROOT / "Code"))
        self.addCleanup(sys.path.remove, str(ROOT / "Code"))
        from shared_code.fusion import heads, prediction_heads

        runtime = load_module(RECIPE / "run_prediction_heads.py")
        self.assertLessEqual(set(runtime.HEADS), set(prediction_heads.HEADS))
        for _, _, fused, singles in runtime.SETS.values():
            self.assertIn(fused, heads.FUSIONS)
            self.assertLessEqual(set(singles), set(runtime.SINGLES))

    def test_batch_index_names_one_schedule_row_and_nothing_outside_it(self):
        runtime = load_module(RECIPE / "run_prediction_heads.py")
        self.assertEqual(runtime.batch_row(RECIPE, 0), ("ecoli_proteins", 0))
        self.assertEqual(runtime.batch_row(RECIPE, 14), ("mrna_stability", 2))
        for index in (-1, 15):
            with self.assertRaisesRegex(ValueError, "rows 0 to 14"):
                runtime.batch_row(RECIPE, index)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            runtime.main(["--batch", "0", "--seed", "1", "--cache-root", "."])

    def test_extraction_plans_each_cache_once_and_refuses_a_login_shell(self):
        runtime = load_module(RECIPE / "run_prediction_heads.py")
        sys.path.insert(0, str(ROOT / "Code"))
        self.addCleanup(sys.path.remove, str(ROOT / "Code"))
        plan = runtime.cache_plan(tuple(runtime.SETS))
        # Three encoders on four benchmarks, and mRNA-FM once more on E. coli.
        self.assertEqual(len(plan), 13)
        self.assertEqual(len(set(plan)), 13)
        self.assertIn(("ecoli_proteins", "mrnafm"), plan)
        self.assertEqual(runtime.cache_plan(("ecoli_proteins_mrnafm",)),
                         [("ecoli_proteins", "ntv2_100m"), ("ecoli_proteins", "mrnafm"),
                          ("ecoli_proteins", "esm2_8m")])
        with (
            patch.object(runtime, "verify_package", return_value="source"),
            patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(RuntimeError, "Slurm"),
        ):
            runtime.main(["--extract", "--cache-root", "."])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            runtime.main(["--extract", "--seed", "0", "--cache-root", "."])

    def test_training_refuses_a_login_shell(self):
        runtime = load_module(RECIPE / "run_prediction_heads.py")
        with (
            patch.object(runtime, "verify_package", return_value="source"),
            patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(RuntimeError, "Slurm"),
        ):
            runtime.main(["--set", "ecoli_proteins", "--seed", "0", "--cache-root", "."])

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
            "Code/stage3/embeddings/ecoli_proteins/rnafm/shard_00000.npz",
        ]
        for relative in fixture_paths:
            file = source / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(f"Invented fixture for {relative}", encoding="utf-8")
        copied = ["execution/arcc/newton_layout.py"] + [prepare.RECIPE + name for name in ("run_prediction_heads.py", "batches.tsv")]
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
        self.assertIn("Code/shared_code/fusion/prediction_heads.py", destinations)
        self.assertFalse((target / "Code/stage3").exists())

        with redirect_stdout(StringIO()):
            runtime = load_module(target / "run_prediction_heads.py")
            runtime.main(["--verify-only"])
        (target / "datasets/E.Coli_proteins.csv").write_bytes(b"changed rows")
        with self.assertRaisesRegex(ValueError, "Missing or changed prepared source"):
            runtime.main(["--verify-only"])

    # -------- One set through the prepared launcher on a CPU --------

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
            [sys.executable, "-B", "-c", CPU_DRIVER, str(target / "run_prediction_heads.py"),
             *arguments],
            capture_output=True, text=True, env=environment, cwd=target.parent)

    def test_inputs_verify_then_one_job_fits_every_head_on_every_arm_and_resumes(self):
        target, cache_root = self.staged_fixture()
        job = ("--set", "ecoli_proteins", "--seed", "1", "--cache-root", str(cache_root))
        output = target / "outputs/prediction-heads-newton/ecoli_proteins"

        checked = self.launch(target, "--verify-inputs", "--set", "ecoli_proteins",
                              "--cache-root", str(cache_root), slurm_job=None)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn("18 rows", checked.stdout)
        self.assertFalse(output.exists())

        pilot = self.launch(target, *job, "--head", "attention_pooling", "--arm", "concat")
        self.assertEqual(pilot.returncode, 0, pilot.stderr)
        self.assertIn("1/1 fit records complete", pilot.stdout)
        pilot_file, = output.glob("ecoli_proteins__*__seed1.json")
        self.assertEqual(pilot_file.name, "ecoli_proteins__concat__head-attention_pooling"
                                          "__lambda0.0__ch3__equation__seed1.json")
        pilot_bytes = pilot_file.read_bytes()

        # Row 1 of the schedule is the E. coli set at seed 1.
        first = self.launch(target, "--batch", "1", "--cache-root", str(cache_root))
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("16/16 fit records complete", first.stdout)
        fits = sorted(output.glob("ecoli_proteins__*__seed1.json"))
        self.assertEqual(len(fits), 16)
        self.assertEqual(pilot_file.read_bytes(), pilot_bytes)
        pinned = json.loads((output / "run-inputs.json").read_bytes())
        self.assertEqual(pinned["heads"], ["attention_pooling", "textcnn_mean",
                                           "textcnn_mean_max", "mean_readout"])
        for path in fits:
            record = json.loads(path.read_bytes())
            arm, head = record["variant"].split("@")
            self.assertIn(f"__{arm.replace(':', '-')}__head-{head}__", path.name)
            self.assertEqual(record["config"]["seed"], 1)
            self.assertEqual(len(record["test_prediction"]), 6)
            model = record["identity"]["model"]
            self.assertEqual(model["prediction_head"]["name"], head)
            self.assertNotIn("textcnn", model)
            self.assertEqual(model["modalities"],
                             [arm.split(":")[1]] if ":" in arm else ["dna", "rna", "prot"])
            self.assertEqual(record["producer"]["head_execution"]["slurm_job_id"], "123")

        saved = {path: path.read_bytes() for path in fits}
        again = self.launch(target, *job, slurm_job="456")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(again.stdout.count("already run"), 16)
        self.assertEqual(saved, {path: path.read_bytes() for path in fits})


if __name__ == "__main__":
    unittest.main()
