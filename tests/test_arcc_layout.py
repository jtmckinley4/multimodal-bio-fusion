"""Exercise both Newton layouts locally. No scheduler, models or training data."""

from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from execution.arcc import newton_layout as layout


class NewtonLayoutTests(unittest.TestCase):
    def test_width_submitters_resolve_results_before_slurm(self):
        folder = Path(layout.__file__).parent / "fusion_variants"
        for name in ("submit_projection_widths.sbatch", "submit_mamba_sweep.sbatch"):
            script = layout.batch_script((folder / name).read_bytes(), "stream-projection-widths").decode()
            self.assertLess(script.index("newton_layout.py --shell stream-projection-widths"),
                            script.index('record="${ARCC_RESULTS_ROOT:-outputs}/'))
            self.assertNotIn("SLURM_SUBMIT_DIR", script)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name).resolve() / "project with spaces"
        self.root = self.base / "execution" / "partner-tasks"
        self.root.mkdir(parents=True)
        shutil.copyfile(layout.__file__, self.root / "newton_layout.py")
        (self.root / "source-snapshot.json").write_text("{}")

    @contextmanager
    def central(self):
        env = {name: str(path) for name, path in layout.paths(self.root).items()}
        with patch.dict(os.environ, env), patch.dict(sys.modules, newton_layout=layout):
            yield

    def test_a_second_writer_cannot_take_an_active_result_lock(self):
        lock = self.base / "results/partner-tasks/.seed1.lock"
        with layout.output_lock(lock):
            with self.assertRaisesRegex(RuntimeError, "Another job"):
                with layout.output_lock(lock):
                    self.fail("Both writers entered the same result directory")
        with layout.output_lock(lock, wait=True):
            self.assertTrue(lock.is_file())

    def test_command_scope_and_read_only_preview(self):
        command = [sys.executable, "-B", "newton_layout.py"]
        preview = json.loads(subprocess.check_output(command, cwd=self.root))
        output = self.base / "results/partner-tasks"
        self.assertEqual(Path(preview["ARCC_RESULTS_ROOT"]), output)
        self.assertFalse(output.exists())
        with patch.dict(os.environ, ARCC_OUTPUT_ROOT="old"):
            result = subprocess.check_output(command + [
                "--", sys.executable, "-B", "-c",
                "import os,json; print(json.dumps({k:os.getenv(k) for k in "
                "['ARCC_OUTPUT_ROOT','SBATCH_OUTPUT','SBATCH_ERROR','HF_HOME']}))",
            ], cwd=self.root)
            self.assertEqual(os.environ["ARCC_OUTPUT_ROOT"], "old")
        child = json.loads(result)
        self.assertIsNone(child["ARCC_OUTPUT_ROOT"])
        self.assertTrue((output / "logs").is_dir())
        for key in ("SBATCH_OUTPUT", "SBATCH_ERROR"):
            self.assertEqual(Path(child[key]).parent, output / "logs")
        self.assertEqual(Path(child["HF_HOME"]), self.base / "models/pretrained/huggingface")

    def test_launchers_keep_sources_local_and_only_redirect_with_opt_in(self):
        for name in ("pair_tables", "partner_tasks", "pair_variants", "coupled_mamba",
                     "gtex_mamba", "fusion_variants", "logit_correction",
                     "prediction_heads", "rinalmo_sizes"):
            with self.subTest(name=name):
                run = importlib.import_module(f"execution.arcc.{name}.run_{name}")
                self.assertEqual(run.workspace_path(self.root, run.OUTPUTS), self.root / run.OUTPUTS)
                with self.central():
                    self.assertEqual(run.workspace_path(self.root, "source-snapshot.json"),
                                     self.root / "source-snapshot.json")
                    self.assertEqual(run.workspace_path(self.root, run.OUTPUTS),
                                     self.base / "results/partner-tasks" / Path(run.OUTPUTS).name)
                    with self.assertRaises(ValueError):
                        run.workspace_path(self.root, "outputs/../inputs")

    def test_relocated_partner_files_keep_the_same_extraction_keys(self):
        from execution.arcc.partner_tasks import run_partner_tasks as run
        names = ["inputs/rpi2241/dataset.json", "inputs/pair_entities/rpi2241/extraction.json"]

        def record():
            files = [run.workspace_path(self.root, name) for name in names]
            for path in files:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"test")
            return files, run.file_hashes(self.root, files)

        _, old = record()
        with self.central():
            files, new = record()
        self.assertEqual(files, [self.base / "datasets/molecular-pairs/rpi2241/dataset.json",
                                 self.base / "embeddings/molecular-pairs/rpi2241/extraction.json"])
        self.assertEqual(set(new), set(names))
        self.assertEqual(new, old)

    def test_source_checks_still_need_no_cache(self):
        with self.central():
            for name in ("coupled_mamba", "fusion_variants", "prediction_heads",
                         "logit_correction", "rinalmo_sizes"):
                run = importlib.import_module(f"execution.arcc.{name}.run_{name}")
                with self.subTest(name=name), patch.object(run, "verify_package") as verify:
                    run.main(["--verify-only"])
                    verify.assert_called_once()
        self.assertFalse((self.base / "embeddings").exists())

    def test_selective_and_regbn_keep_separate_results(self):
        from types import SimpleNamespace
        from execution.arcc.selective_correction import run

        args = SimpleNamespace(case="ecoli-rna", policy="P1", action="check", out=None)
        for name, arm, study in (("selective-correction", "T0", "stage0"),
                                 ("selective-correction", "A1", "selective-attention"),
                                 ("regbn", "R0", "regbn")):
            folder = self.root.with_name(name)
            folder.mkdir(exist_ok=True)
            (folder / "workspace.txt").write_text(name)
            with patch.object(run, "ROOT", folder), patch.object(self, "root", folder):
                self.assertEqual(run.output_root(args, [arm]), Path("outputs") / study)
                with self.central():
                    self.assertEqual(run.output_root(args, [arm]), self.base / "results" / name / study)

    def test_preserve_reference_paths_and_separate_incompatible_extractions(self):
        with self.central():
            self.assertEqual(layout.workspace_path(self.root, "inputs/gtex_caches"),
                             self.base / "embeddings/full-transcripts/gtex")
            (self.root / "run_pair_variants.py").touch()
            self.assertEqual(layout.workspace_path(self.root, "inputs/pair_entities"),
                             self.base / "embeddings/molecular-pairs/variants")
            swaps = self.root.with_name("encoder-swaps")
            swaps.mkdir()
            (swaps / "run_encoder_swaps.py").touch()
            self.assertEqual(layout.workspace_path(swaps, "outputs/phaseB"),
                             self.base / "results/encoder-swaps/outputs/phaseB")

    def test_wrong_workspace_and_cross_experiment_writes_are_refused(self):
        from execution.arcc.encoder_swaps import run_encoder_swaps as swaps
        with self.assertRaises(ValueError):
            layout.paths(self.base)
        with self.central():
            cache = self.base / "embeddings/coding-sequences"
            output = self.base / "results/partner-tasks"
            swaps.validate_destinations(self.root, output, cache, {}, "newton")
            for destination in (cache, output.parent / "another", self.root / "outputs"):
                with self.assertRaises(ValueError):
                    swaps.validate_destinations(self.root, destination, cache, {}, "newton")
            with patch.dict(os.environ, ARCC_LAYOUT_ROOT=str(self.base.parent)):
                with self.assertRaises(ValueError):
                    layout.workspace_path(self.root, "outputs")
        (self.root / "workspace.txt").write_text("regbn")
        with self.assertRaises(ValueError):
            layout.paths(self.root)

    def test_pair_tables_keep_inputs_and_separate_run_records(self):
        root = self.root.with_name("pair-tables")
        root.mkdir()
        (root / "source-snapshot.json").write_text('{"newton_workspace":"pair-tables"}')
        legacy = self.base / "pair-tables-newton"
        (self.base / "embeddings/molecular-pairs/rpi2241").mkdir(parents=True)
        with patch.dict(os.environ):
            for path in ("inputs/kiba", "inputs/pair_entities/kiba"):
                (legacy / path).mkdir(parents=True)
            layout.activate(root)
            for path in ("inputs/kiba", "inputs/pair_entities/kiba"):
                self.assertEqual(layout.workspace_path(root, path), legacy / path)
            for path in ("optimized/kiba", "pair-tables-newton/kiba"):
                self.assertEqual(layout.workspace_path(root, "outputs/" + path),
                                 self.base / "results/pair-tables" / path)
            (self.base / "embeddings/molecular-pairs/kiba").mkdir()
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                layout.paths(root)

    def test_transcript_launchers_share_central_inputs_after_migration(self):
        tables = self.base / "datasets/full-transcripts"
        caches = self.base / "embeddings/full-transcripts"
        for path in (tables, caches):
            path.mkdir(parents=True)
        for name in ("fusion-mechanisms", "selective-correction"):
            root = self.root.with_name(name)
            root.mkdir()
            paths = layout.paths(root)
            self.assertEqual(paths["ARCC_REGION_DATA_ROOT"], tables)
            self.assertEqual(paths["ARCC_REGION_CACHE_ROOT"], caches)
            self.assertEqual(paths["ARCC_RESULTS_ROOT"], self.base / "results" / name)
        for legacy in ("inputs/mrnabench", "token_caches"):
            duplicate = self.base / "fusion-mechanisms" / legacy
            duplicate.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                layout.paths(root)
            duplicate.rmdir()

    def test_migrated_paths_and_batch_logs(self):
        coding = self.base / "encoder-swaps/Code/stage3/embeddings"
        pairs = self.base / "partner-tasks-rpi2241-newton/inputs"
        extension = self.base / "ecoli-rna-extension/nucleicbert/extension_embeddings"
        regions = self.base / "fusion-mechanisms/token_caches"
        for path in (coding, pairs / "rpi2241", pairs / "pair_entities/rpi2241", extension, regions):
            path.mkdir(parents=True)
        script = (Path(layout.__file__).parent / "partner_tasks/newton_partner_tasks.sbatch").read_bytes()
        for name in layout.MIGRATED:
            with self.subTest(name=name), patch.dict(os.environ, ARCC_OUTPUT_ROOT="stale"):
                root = self.root.with_name(name)
                root.mkdir()
                (root / "source-snapshot.json").write_text(json.dumps({"newton_workspace": name}))
                layout.activate(root)
                self.assertNotIn("ARCC_OUTPUT_ROOT", os.environ)
                result = self.base / "results" / name
                if name in ("encoder-swaps", "rna-encoder-swaps", "ecoli-nucleicbert", "ecoli-rna-extension"):
                    result /= "outputs"
                self.assertEqual(layout.workspace_path(root, "outputs"), result)
                rendered = layout.batch_script(script, name).decode()
                for option in ("output", "error"):
                    prefix = "#SBATCH --" + option + "="
                    value, = [line[len(prefix):] for line in rendered.splitlines() if line.startswith(prefix)]
                    self.assertEqual((root / value).resolve().parent, result / "logs")
                if name != "partner-tasks-rpi2241":
                    self.assertEqual(Path(os.environ["ARCC_CACHE_ROOT"]), coding)
                if name in ("partner-tasks-rpi2241", "selective-correction", "regbn"):
                    for suffix in ("rpi2241", "pair_entities/rpi2241"):
                        self.assertEqual(layout.workspace_path(root, "inputs/" + suffix), pairs / suffix)
                if name == "ecoli-nucleicbert":
                    self.assertEqual(Path(os.environ["ARCC_NEW_CACHE_ROOT"]), extension)
                if name in ("selective-correction", "fusion-mechanisms"):
                    self.assertEqual(Path(os.environ["ARCC_REGION_CACHE_ROOT"]), regions)
        self.assertFalse((self.base / "results").exists())
        (self.base / "embeddings/coding-sequences").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            layout.paths(self.root.with_name("encoder-swaps"))
        with self.assertRaisesRegex(ValueError, "Expected execution"):
            (self.root / "source-snapshot.json").write_text('{"newton_workspace":"fungal-gates"}')
            layout.activate(self.root)
