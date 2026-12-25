"""Synthetic preparation and launch checks for the RPI2241 Newton recipe."""

from builtins import __import__ as real_import
from contextlib import ExitStack, nullcontext, redirect_stdout
import csv
import importlib.util
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "execution/arcc/partner_tasks"


def load_module(path):
    spec = importlib.util.spec_from_file_location(f"partner_test_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_only_import(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "shared_code", "nbformat", "nbclient", "nbconvert"}:
        raise AssertionError(f"Source-only execution imported {name}")
    return real_import(name, *args, **kwargs)


class PartnerNewtonTests(unittest.TestCase):
    def test_schedule_declares_every_split_and_seed_once(self):
        with (RECIPE / "batches.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))

        self.assertCountEqual(
            [(row["held_out"], int(row["seed"]), int(row["fits"])) for row in rows],
            [(split, seed, 6) for split in ("left", "right", "both") for seed in (0, 1, 2)],
        )

    def test_gpu_check_refuses_cpu_or_another_gpu(self):
        runtime = load_module(RECIPE / "run_partner_tasks.py")
        torch = Mock()
        with patch.dict(os.environ, {"SLURM_JOB_ID": "123"}):
            torch.cuda.is_available.return_value = False
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                runtime.check_gpu(torch, "NVIDIA H100 PCIe")
            torch.cuda.get_device_name.assert_not_called()

            torch.cuda.is_available.return_value = True
            torch.cuda.device_count.return_value = 2
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                runtime.check_gpu(torch, "NVIDIA H100 PCIe")

            torch.cuda.device_count.return_value = 1
            torch.cuda.get_device_name.return_value = "NVIDIA A100"
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                runtime.check_gpu(torch, "NVIDIA H100 PCIe")

            torch.cuda.get_device_name.return_value = "NVIDIA H100 PCIe"
            self.assertEqual(runtime.check_gpu(torch, "NVIDIA H100 PCIe"), "NVIDIA H100 PCIe")

    def test_training_refuses_login_shell_before_importing_models(self):
        runtime = load_module(RECIPE / "run_partner_tasks.py")
        with (
            patch.object(runtime, "verify_package", return_value="source"),
            patch.dict(os.environ, {}, clear=True),
            patch("builtins.__import__", side_effect=source_only_import),
            self.assertRaisesRegex(RuntimeError, "Slurm"),
        ):
            runtime.main(["--split", "both", "--seed", "0"])

    def test_extraction_refuses_unallocated_login_shell_before_importing_models(self):
        runtime = load_module(RECIPE / "run_partner_tasks.py")
        with (
            patch.object(runtime, "verify_package", return_value="source"),
            patch.dict(os.environ, {}, clear=True),
            patch("builtins.__import__", side_effect=source_only_import),
            self.assertRaisesRegex(RuntimeError, "Slurm"),
        ):
            runtime.main(["--extract"])

    def test_array_dispatch_uses_the_prepared_batch_table(self):
        _, _, target, _ = self.prepared_fixture()
        runtime = load_module(target / "run_partner_tasks.py")
        with (
            patch.dict(sys.modules, {"torch": Mock()}),
            patch.dict(os.environ, {"SLURM_JOB_ID": "100"}),
            patch.object(sys, "path", list(sys.path)),
            patch.object(runtime, "check_gpu", return_value="H100"),
            patch.object(runtime, "read_inputs", return_value="inputs"),
            patch.object(runtime, "train_job") as train,
            redirect_stdout(StringIO()),
        ):
            runtime.main(["--batch", "0"])
        args = train.call_args.args[1]
        self.assertEqual((args.split, args.seed), ("both", 0))

    def test_extract_retries_matching_plan_then_verifies_completed_cache(self):
        runtime = load_module(RECIPE / "run_partner_tasks.py")
        reference = {
            "caches": {
                "left": {"encoder": "rinalmo", "modality": "rna"},
                "right": {"encoder": "esm2_150m", "modality": "protein"},
            },
            "config": {"max_tokens": 1024},
        }
        models = {
            "left": {"checkpoint": "example/RNA", "revision": "rna-revision"},
            "right": {"checkpoint": "example/protein", "revision": "protein-revision"},
        }
        frame = Mock()
        frame.sequences.side_effect = lambda side: {side: "example"}
        extract = Mock(side_effect=[RuntimeError("interrupted"), None, None])
        fusion = SimpleNamespace(entity_embeddings=SimpleNamespace(extract=extract),
                                 run_identity=SimpleNamespace(producer_record=Mock(
                                     return_value={"python": "3.11", "packages": {"torch": "version"}}
                                 )))
        torch = SimpleNamespace(version=SimpleNamespace(cuda="version"))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            record_path = root / runtime.EXTRACTION_RECORD
            with (
                patch.dict(sys.modules, {"shared_code.fusion": fusion}),
                patch.dict(os.environ, {"SLURM_JOB_ID": "123"}),
                patch.object(runtime, "output_lock", return_value=nullcontext()),
                patch.object(runtime, "read_table", return_value=(frame, {}, {}, {"table": "hash"})),
                patch.object(runtime, "cache_directory", side_effect=lambda _, __, side, ___: root / side),
                patch.object(runtime, "extraction_models", return_value=models),
                patch.object(runtime, "read_caches", return_value=({}, {}, {"cache": "hash"})) as verify,
                patch.object(runtime, "read_inputs") as reuse,
                redirect_stdout(StringIO()),
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    runtime.extract_job(root, reference, "snapshot", "H100", torch)
                self.assertIn(b'"state": "building"', record_path.read_bytes())
                verify.assert_not_called()
                with self.assertRaisesRegex(ValueError, "different sources"):
                    runtime.extract_job(root, reference, "changed snapshot", "H100", torch)
                self.assertEqual(extract.call_count, 1)
                runtime.extract_job(root, reference, "snapshot", "H100", torch)
                self.assertIn(b'"state": "complete"', record_path.read_bytes())
                self.assertEqual(
                    [c.kwargs["revision"] for c in extract.call_args_list[1:]],
                    ["rna-revision", "protein-revision"],
                )
                expected = verify.call_args.args[2]
                self.assertEqual(expected["right"]["revision"], "protein-revision")
                runtime.extract_job(root, reference, "snapshot", "H100", torch)
                reuse.assert_called_once()
                self.assertEqual(extract.call_count, 3)

    def test_verify_distinguishes_prebuilt_inputs_from_an_unfinished_extraction(self):
        runtime = load_module(RECIPE / "run_partner_tasks.py")
        reference = {"caches": {"right": {"revision": ""}}}
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory).resolve()
            frame = Mock()
            with (
                patch.object(runtime, "read_table", return_value=(frame, {}, {}, {"table": "hash"})),
                patch.object(runtime, "read_caches", return_value=({}, {}, {"cache": "hash"})) as read,
                patch.object(runtime, "extraction_models", return_value={}),
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(runtime.read_inputs(root, reference, stack)[-1],
                                 {"table": "hash", "cache": "hash"})
                read.assert_called_once_with(root, frame, reference["caches"], stack)
                path = root / runtime.EXTRACTION_RECORD
                path.parent.mkdir(parents=True)
                path.write_text('{"schema": "rpi2241-newton.extraction.v1", "state": "building"}',
                                encoding="utf-8")
                read.reset_mock()
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    runtime.read_inputs(root, reference, stack)
                read.assert_not_called()

    def test_output_root_cannot_resolve_into_historical_results(self):
        runtime = load_module(RECIPE / "run_partner_tasks.py")
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory).resolve()
            workspace = parent / "newton"
            historical = parent / "historical"
            historical.mkdir()
            saved = historical / "saved-fit.json"
            saved.write_bytes(b"historical fixture")
            self.assertEqual(runtime.workspace_path(workspace, runtime.OUTPUTS),
                             workspace / "outputs/rpi2241-newton")
            # Simulate an output-directory link on hosts that cannot create symlinks.
            with (
                patch.object(Path, "resolve", return_value=historical),
                self.assertRaisesRegex(ValueError, "Linked workspace path"),
            ):
                runtime.workspace_path(workspace, runtime.OUTPUTS)
            self.assertEqual(saved.read_bytes(), b"historical fixture")
            self.assertFalse(workspace.exists())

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

        fixture_paths = [
            *prepare.SHARED, *(prepare.RECIPE + item for item in prepare.RUNTIME),
            "execution/arcc/requirements.txt", "execution/arcc/newton_layout.py",
            "Code/stage4/partner_tasks.ipynb",
            "Code/stage4/data/pairs/rpi2241/pairs.csv",
            "Code/stage4/cache/pair_entities/rpi2241/left__rna__rinalmo/shard-00000.npz",
            "Code/stage4/results/partner_tasks/rpi2241/held_out_both/concat__seed0.json",
        ]
        for relative in fixture_paths:
            file = source / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(f"Invented fixture for {relative}", encoding="utf-8")
        for name in ("run_partner_tasks.py", "batches.tsv", "input-identity.json"):
            (source / prepare.RECIPE / name).write_bytes((RECIPE / name).read_bytes())

        plan = prepare.inventory(source)
        self.assertFalse(target.exists())
        prepare.write_package(plan, target)
        return prepare, source, target, plan

    def test_package_inventory_and_source_only_verification_exclude_research_payload(self):
        prepare, source, target, plan = self.prepared_fixture()
        destinations = {item["destination"] for item in plan["files"]}
        self.assertEqual(destinations, {*prepare.SHARED, *prepare.RUNTIME, "requirements.txt", "newton_layout.py"})
        self.assertIn("Code/shared_code/fusion/run_identity.py", destinations)
        self.assertEqual((target / "batches.tsv").read_bytes(),
                         (source / prepare.RECIPE / "batches.tsv").read_bytes())
        self.assertTrue((target / "source-snapshot.json").is_file())
        self.assertFalse((target / "Code/stage4").exists())

        before = sorted(target.rglob("*"))
        with (
            patch("builtins.__import__", side_effect=source_only_import),
            patch.object(sys, "dont_write_bytecode", True),
            redirect_stdout(StringIO()),
        ):
            runtime = load_module(target / "run_partner_tasks.py")
            runtime.main(["--verify-only"])
        self.assertEqual(before, sorted(target.rglob("*")))
        (target / "batches.tsv").write_bytes(b"changed declaration")
        with (
            patch("builtins.__import__", side_effect=source_only_import),
            self.assertRaisesRegex(ValueError, "Missing or changed prepared source"),
        ):
            runtime.main(["--verify-only"])

    def test_workspace_update_preserves_staged_inputs_and_fit_outputs(self):
        prepare, source, target, _ = self.prepared_fixture()
        table = target / "inputs/rpi2241/pairs.csv"
        fit = target / "outputs/rpi2241-newton/rpi2241/held_out_both/concat__seed0.json"
        for file in (table, fit):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"existing payload")
        revised = b"updated instructions"
        (source / prepare.RECIPE / "README.md").write_bytes(revised)
        plan = prepare.inventory(source)
        roots = {"maintained_repository": source}
        update = prepare.support.update_package
        preview = update("partner_tasks", plan, target, roots)
        self.assertEqual(preview["changed"], ["README.md"])
        self.assertNotEqual((target / "README.md").read_bytes(), revised)
        self.assertTrue(update("partner_tasks", plan, target, roots, apply=True)["applied"])
        self.assertEqual((target / "README.md").read_bytes(), revised)
        self.assertEqual(table.read_bytes(), b"existing payload")
        self.assertEqual(fit.read_bytes(), b"existing payload")


if __name__ == "__main__":
    unittest.main()
