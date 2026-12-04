"""Focused execution guards with invented files and mocked notebook kernels."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import nbformat

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "execution/arcc/encoder_swaps"
if not RECIPE.is_dir():
    RECIPE = ROOT


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


runtime = module("ernie_runtime_test", RECIPE / "run_encoder_swaps.py")
prepare = module("ernie_prepare_test", RECIPE / "package_spec.py")


class ErnieExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name).resolve()
        self.root = self.parent / "extension"
        self.root.mkdir()
        self.reference = self.parent / "completed"
        (self.reference / "outputs/phaseB/ecoli_proteins/rinalmo").mkdir(parents=True)
        self.cache = self.reference / "Code/stage3/embeddings"
        self.output = self.root / "outputs/ecoli_ernie"
        self.new_cache = self.root / "extension_embeddings"
        self.notebook = nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_code_cell("READ_SAVED_RESULTS = True", id="swaps-run-mode"),
            nbformat.v4.new_code_cell("EXPERIMENT = 'encoder_swaps'", id="swaps-settings",
                                      execution_count=4, outputs=[nbformat.v4.new_output(
                                          "stream", name="stdout", text="historical fixture")]),
            nbformat.v4.new_code_cell("RESULTS_ROOT = 'fixture'", id="swaps-locations"),
        ])
        self.put(runtime.NOTEBOOK, nbformat.writes(self.notebook))
        for name in ("run_encoder_swaps.py", "Code/shared_code/fusion/swap_plan.py",
                     "Code/shared_code/fusion/result_sets.py"):
            self.put(name, "# fixture only\n")
        self.put("datasets/E.Coli_proteins.csv", "Sequence,Value\nAAA,1\n")
        self.put("historical_results/Code/stage4/results/phaseA/ecoli_proteins/mil.json", "{}")
        self.manifest = {
            "schema_version": 2, "experiment": "ecoli_ernie", "source_commit": "fixture",
            "files": [{"destination": path.relative_to(self.root).as_posix(),
                       "initial_copy_sha256": runtime.sha256(path)}
                      for path in self.root.rglob("*") if path.is_file()],
        }
        self.put("source-snapshot.json", json.dumps(self.manifest))
        self.config = {
            "workspace": str(self.root), "output_root": str(self.output),
            "cache_root": str(self.cache), "new_cache_root": str(self.new_cache),
            "reference_root": str(self.reference), "experiment": "ecoli_ernie",
            "mode": "extract", "purpose": "newton", "device": "cuda",
            "benchmarks": ["ecoli_proteins"], "seed": 0, "expected_gpu": "H100",
        }

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_extension_paths_cannot_write_into_completed_cache_or_result_tree(self):
        _, files = runtime.verify_preserved_inputs(self.root)
        runtime.validate_extension(self.root, self.output, self.cache, self.new_cache, files)
        for new_cache in (self.cache, self.cache / "new", self.output, self.root,
                          self.root / "Code/new", self.parent / "external"):
            with self.subTest(path=new_cache), self.assertRaises(ValueError):
                runtime.validate_extension(self.root, self.output, self.cache, new_cache, files)
        for output in (self.root / "outputs", self.root / "pilot_outputs"):
            with self.assertRaisesRegex(ValueError, "own output"):
                runtime.validate_extension(self.root, output, self.cache, self.new_cache, files)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.new_cache.exists())

    def test_profile_mismatch_is_refused_before_any_kernel_or_writes(self):
        with self.assertRaisesRegex(ValueError, "experiment differs"):
            runtime.NotebookExecution({**self.config, "experiment": "full"})
        with self.assertRaisesRegex(ValueError, "another benchmark"):
            runtime.NotebookExecution({**self.config, "benchmarks": ["fungal_expression"]})
        self.assertFalse(self.output.exists())

    def test_extraction_requires_a_gpu_allocation_before_opening_inputs(self):
        execution = runtime.NotebookExecution(self.config)
        fake_torch = Mock()
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "Slurm"):
            execution.observe_kernel(fake_torch)
        fake_torch.cuda.is_available.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_extraction_and_training_inject_distinct_guards_without_mutating_notebook(self):
        original = deepcopy(self.notebook)
        for mode in ("extract", "train"):
            with self.subTest(mode=mode):
                fake = ModuleType("run_encoder_swaps")
                execution = Mock(device="cuda", output=self.output)
                execution.result_paths.return_value = type("Routes", (), {
                    "swaps": self.output / "phaseB", "originals": {},
                    "analysis_dir": self.output / "analyses"})()
                fake.NotebookExecution = Mock(return_value=execution)
                prepared = runtime.prepare_notebook(self.notebook, {**self.config, "mode": mode})
                self.assertEqual([cell.id for cell in prepared.cells],
                                 ["swaps-run-mode", "swaps-settings", "swaps-locations", "execution-settings"])
                injected = prepared.cells[-1].source
                namespace = {"torch": object()}
                with patch.dict(sys.modules, {"run_encoder_swaps": fake}), \
                        patch.object(sys, "path", list(sys.path)), redirect_stdout(StringIO()):
                    exec(compile(injected, "fixture-settings", "exec"), namespace)
                self.assertFalse(namespace["READ_SAVED_RESULTS"])
                self.assertEqual(namespace["RUN_TRAINING"], mode == "train")
                self.assertEqual(namespace["CACHE_REUSE_ONLY"], mode == "train")
                self.assertFalse(namespace["RUN_SAVED_COMPARISONS"])
                self.assertEqual(namespace["EXPERIMENT"], "ecoli_ernie")
                self.assertEqual(namespace["BENCHMARKS"], ("ecoli_proteins",))
                self.assertEqual(namespace["SWAPS"], [("rna", "rnaernie"), ("rna", "ernierna")])
                self.assertEqual(namespace["NEW_CACHE_ROOT"], self.new_cache)
                self.assertEqual(namespace["REFERENCE_SWAP_ROOT"], self.reference / "outputs/phaseB")
        self.assertEqual(self.notebook, original)

    def test_extract_cli_is_offline_and_does_not_schedule_training_seed(self):
        with patch.object(runtime, "WORKSPACE", self.root), \
                patch.object(runtime, "LiveOutputPreprocessor") as processor, \
                patch.object(runtime, "acquire_locks") as locks, \
                patch.dict(os.environ, {"SLURM_JOB_ID": "fixture"}), redirect_stdout(StringIO()):
            def inspect(notebook, resources):
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
                self.assertEqual(resources["metadata"]["path"], str(self.root))
            processor.return_value.preprocess.side_effect = inspect
            runtime.main(["--mode", "extract", "--kernel", "fixture", "--expected-gpu", "H100",
                          "--reference-root", str(self.reference), "--cache-root", str(self.cache)])
        processor.assert_called_once()
        self.assertEqual(locks.call_args_list[0].args[-1], (0, 1, 2))
        self.assertEqual(locks.call_args_list[1].args[1], self.new_cache / ".locks")
        records = list((self.output / "logs").glob("*.json"))
        self.assertEqual(len(records), 1)
        saved = json.loads(records[0].read_text())
        self.assertEqual(saved["configuration"]["mode"], "extract")
        self.assertEqual(saved["configuration"]["experiment"], "ecoli_ernie")
        self.assertFalse((self.output / "phaseB").exists())

    def test_extension_defaults_to_only_seed_zero_and_keeps_output_separate(self):
        with patch.object(runtime, "WORKSPACE", self.root), \
                patch.object(runtime, "LiveOutputPreprocessor"), \
                patch.dict(os.environ, {"SLURM_JOB_ID": "fixture"}), redirect_stdout(StringIO()):
            runtime.main(["--mode", "train", "--kernel", "fixture", "--expected-gpu", "H100",
                          "--reference-root", str(self.reference), "--cache-root", str(self.cache)])
        saved = json.loads(next((self.output / "logs").glob("*.json")).read_text())
        self.assertEqual(saved["configuration"]["seed"], 0)
        self.assertEqual(saved["configuration"]["benchmarks"], ["ecoli_proteins"])
        self.assertEqual(saved["configuration"]["output_root"], str(self.output))

    def test_unsupported_report_other_benchmark_and_extraction_seed_fail_early(self):
        options = [
            ["--mode", "report"],
            ["--mode", "train", "--benchmark", "fungal_expression"],
            ["--mode", "extract", "--seed", "2"],
            ["--mode", "train", "--experiment", "full"],
        ]
        for arguments in options:
            with self.subTest(arguments=arguments), patch.object(runtime, "WORKSPACE", self.root), \
                    patch.object(runtime, "LiveOutputPreprocessor") as processor, \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                runtime.main(arguments)
            processor.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_rna_singles_require_an_explicit_seed_and_a_distinct_output(self):
        original = self.output / "phaseB/existing.json"
        self.put(original.relative_to(self.root), "retained fusion fit")
        common = ["--mode", "train", "--rna-singles", "--kernel", "fixture", "--expected-gpu", "H100",
                  "--reference-root", str(self.reference), "--cache-root", str(self.cache)]
        with patch.object(runtime, "WORKSPACE", self.root), \
                patch.object(runtime, "LiveOutputPreprocessor") as processor, \
                patch.dict(os.environ, {"SLURM_JOB_ID": "fixture"}), \
                redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            with self.assertRaises(SystemExit):
                runtime.main(common)
            with self.assertRaisesRegex(ValueError, "separate from existing fusion"):
                runtime.main([*common, "--seed", "1", "--output-root", str(self.output)])
            processor.assert_not_called()
            for seed in range(3):
                runtime.main([*common, "--seed", str(seed)])
        singles = self.root / "outputs/ecoli_ernie_singles"
        records = [json.loads(path.read_text()) for path in (singles / "logs").glob("*.json")]
        self.assertEqual({record["configuration"]["seed"] for record in records}, {0, 1, 2})
        self.assertTrue(all(record["configuration"]["rna_singles"] for record in records))
        self.assertEqual(original.read_text(), "retained fusion fit")

    def test_nucleicbert_stages_plan_nine_fits_in_their_own_cohort(self):
        self.notebook.cells.append(nbformat.v4.new_code_cell("WIDTHS = {}", id="swaps-storage-estimate"))
        self.put(runtime.NOTEBOOK, nbformat.writes(self.notebook))
        notebook_entry = next(item for item in self.manifest["files"] if item["destination"] == runtime.NOTEBOOK)
        notebook_entry["initial_copy_sha256"] = runtime.sha256(self.root / runtime.NOTEBOOK)
        self.manifest["experiment"] = "ecoli_nucleicbert"
        self.put("source-snapshot.json", json.dumps(self.manifest))
        output = self.root / "outputs/ecoli_nucleicbert"
        common = ["--kernel", "fixture", "--expected-gpu", "H100", "--reference-root",
                  str(self.reference), "--cache-root", str(self.cache)]
        with patch.object(runtime, "WORKSPACE", self.root), \
                patch.object(runtime, "LiveOutputPreprocessor") as processor, \
                patch.dict(os.environ, {"SLURM_JOB_ID": "fixture"}), \
                redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            for options in (["--mode", "train", "--seed", "0"],
                            ["--mode", "extract", "--nucleicbert-stage", "gated"],
                            ["--mode", "train", "--rna-singles", "--seed", "0"]):
                with self.assertRaises(SystemExit):
                    runtime.main([*common, *options])
            processor.assert_not_called()
            self.assertFalse(output.exists())
            runtime.main([*common, "--mode", "extract"])
            for stage in ("gated", "remaining"):
                for seed in range(3):
                    runtime.main([*common, "--mode", "train", "--nucleicbert-stage", stage,
                                  "--seed", str(seed)])
        calls = processor.return_value.preprocess.call_args_list
        self.assertEqual(len(calls), 7)
        expected = [("mil",)] * 4 + [("concat", "unimodal:rna")] * 3
        for call, variants in zip(calls, expected):
            injected = next(cell.source for cell in call.args[0].cells if cell.id == "execution-settings")
            compile(injected, "fixture-settings", "exec")
            self.assertIn("SWAPS = [('rna', 'nucleicbert')]", injected)
            self.assertIn(f"FOCUSED_FIT_VARIANTS = {variants!r}", injected)
        launches = [json.loads(path.read_text())["configuration"]
                    for path in (output / "logs").glob("*.json")]
        expected_launches = {(stage, seed) for stage in ("gated", "remaining") for seed in range(3)}
        expected_launches.add((None, 0))
        self.assertEqual({(launch["nucleicbert_stage"], launch["seed"]) for launch in launches},
                         expected_launches)
        self.assertTrue(all(launch["output_root"] == str(output) and not launch["rna_singles"]
                            for launch in launches))
        self.assertFalse(self.output.exists())
        self.assertFalse((output / "phaseB").exists())

    def test_nucleicbert_extract_calculates_storage_for_pending_cache(self):
        import numpy as np
        import pandas as pd

        notebook = nbformat.read(ROOT / runtime.NOTEBOOK, as_version=4)
        original = deepcopy(notebook)
        prepared = runtime.prepare_notebook(notebook, {**self.config, "experiment": "ecoli_nucleicbert"})
        cells = {cell.id: cell.source for cell in prepared.cells}
        benchmark = "ecoli_proteins"
        with patch.object(sys, "path", [str(ROOT / "Code"), *sys.path]):
            from shared_code.encoders import ENCODERS
            from shared_code.fusion import token_embeddings

            namespace = {
                "pd": pd, "np": np, "ENCODERS": ENCODERS, "tokens": token_embeddings,
                "datasets": SimpleNamespace(blf_benchmark_rows=lambda _: pd.DataFrame({"length": [999] * 1000})),
                "SWAPS": [("rna", "nucleicbert")], "BENCHMARKS": (benchmark,),
                "READ_SAVED_RESULTS": False, "PENDING_RUNS": (object(),), "DTYPE": np.float16,
                "PENDING_CACHE_KEYS": [(benchmark, key) for key in ("ntv2_100m", "nucleicbert", "esm2_8m")],
                "display": Mock(),
            }
            with redirect_stdout(StringIO()) as output:
                for cell_id in ("swaps-storage-estimate", "diskproj"):
                    exec(compile(cells[cell_id], cell_id, "exec"), namespace)
        self.assertEqual(namespace["WIDTHS"]["nucleicbert"], 1024)
        estimate = namespace["cache_size_estimate"]
        self.assertEqual(estimate.iloc[0][["encoder", "rows", "GB"]].tolist(), ["NucleicBERT", 1000, 2.0])
        self.assertIn("~2 GB", output.getvalue())
        self.assertEqual(notebook, original)

    def test_rna_encoder_swaps_keeps_each_benchmark_encoder_job_separate(self):
        self.manifest["experiment"] = "rna_encoder_swaps"
        self.put("source-snapshot.json", json.dumps(self.manifest))
        benchmark = "fungal_expression"
        (self.reference / "outputs/phaseB" / benchmark / "rinalmo").mkdir(parents=True)
        common = ["--kernel", "fixture", "--expected-gpu", "H100", "--reference-root",
                  str(self.reference), "--cache-root", str(self.cache)]
        with patch.object(runtime, "WORKSPACE", self.root), \
                patch.object(runtime, "LiveOutputPreprocessor") as processor, \
                patch.dict(os.environ, {"SLURM_JOB_ID": "fixture"}), \
                redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            for invalid in (
                ["--benchmark", "ecoli_proteins", "--rna-encoder", "rnaernie"],
                ["--benchmark", benchmark],
            ):
                with self.assertRaises(SystemExit):
                    runtime.main([*common, "--mode", "extract", *invalid])
            processor.assert_not_called()
            runtime.main([*common, "--mode", "extract", "--benchmark", benchmark,
                          "--rna-encoder", "rnaernie"])
            runtime.main([*common, "--mode", "train", "--benchmark", benchmark,
                          "--rna-encoder", "ernierna", "--seed", "2"])
        calls = processor.return_value.preprocess.call_args_list
        for call, encoder in zip(calls, ("rnaernie", "ernierna"), strict=True):
            source = next(c.source for c in call.args[0].cells if c.id == "execution-settings")
            compile(source, "rna-encoder-swaps-settings", "exec")
            self.assertIn(f"SWAPS = [('rna', '{encoder}')]", source)
            self.assertIn("FOCUSED_FIT_VARIANTS = ('mil', 'concat', 'unimodal:rna')", source)
        logs = self.root / "outputs/rna_encoder_swaps/logs"
        self.assertEqual(len(list(logs.glob("*.json"))), 2)
        self.assertFalse(self.output.exists())


class ErniePackageTests(unittest.TestCase):
    def test_focused_inventory_copies_only_ecoli_data_and_original_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            source, selection = root / "repo", root / "old"
            source.mkdir()
            selection.mkdir()
            for path in prepare.REQUIRED_SHARED:
                target = source / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("# synthetic\n")
            def entry(owner, name, destination, origin, role):
                return {"source": name, "destination": destination, "source_origin": origin,
                        "role": role, "source_sha256": "a" * 64,
                        "initial_copy_sha256": "a" * 64, "bytes": 1}
            selected = [entry(selection, name, name, "historical_selection_workspace", role)
                        for name, role in (
                            ("datasets/E.Coli_proteins.csv", "dataset"),
                            ("datasets/Fungal_expression.csv", "dataset"),
                            ("historical_results/Code/stage4/results/phaseA/ecoli_proteins/mil.json", "historical_selection"),
                            ("historical_results/Code/stage4/results/phaseB/ecoli_proteins/rinalmo/mil.json", "historical_selection"),
                            (prepare.SELECTION_EVIDENCE, "selection_manifest"))]
            with patch.object(prepare, "git_state", return_value={"source_commit": "fixture"}), \
                    patch.object(prepare, "_entry", side_effect=entry), \
                    patch.object(prepare, "_selection_entries", return_value=(selected, {})):
                plan = prepare.build_plan(source, selection, experiment="ecoli_ernie")
                nucleicbert = prepare.build_plan(source, selection, experiment="ecoli_nucleicbert")
            names = {item["destination"] for item in plan["files"]}
            self.assertIn("datasets/E.Coli_proteins.csv", names)
            self.assertNotIn("datasets/Fungal_expression.csv", names)
            self.assertNotIn(selected[3]["destination"], names)
            self.assertIn(prepare.SELECTION_EVIDENCE, names)
            self.assertEqual(plan["declared_workload"]["fits_per_seed"], 4)
            self.assertEqual(plan["declared_workload"]["default_training_seed"], 0)
            self.assertEqual(plan["declared_workload"]["rna_only_followup"]["total_fits"], 6)
            self.assertFalse(plan["research_executed"])
            self.assertFalse(plan["cache_reference"]["copied"])
            nucleicbert_names = {item["destination"] for item in nucleicbert["files"]}
            self.assertEqual(nucleicbert_names, names | {"newton_nucleicbert.sbatch.example"})
            self.assertEqual(nucleicbert["declared_workload"]["total_fits"], 9)
            self.assertEqual(nucleicbert["declared_workload"]["new_rna_extractions"], 1)
            self.assertEqual(nucleicbert["declared_workload"]["output"], "outputs/ecoli_nucleicbert")


if __name__ == "__main__":
    unittest.main()
