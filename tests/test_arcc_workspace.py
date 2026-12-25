"""Newton inventory fixtures. No Slurm, project data, or launcher execution."""
import contextlib
import getpass
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from execution.arcc import newton_workspace as nw
from execution.arcc import newton_layout


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "multi-modal-fusion"
        self.root.mkdir()

    def put(self, name, data="content"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8")
        return path

    def state(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in self.root.rglob("*")}

    def check(self, mode="plan", rows=(), deep=False, error=None):
        before = self.state()
        buf = io.StringIO()
        with patch.object(nw, "queue", return_value=list(rows), side_effect=error), contextlib.redirect_stdout(buf):
            rc = nw.report(self.root, mode, "igaribay", deep)
        self.assertEqual(self.state(), before)
        return rc, buf.getvalue()

    def package(self, key):
        self.put(key + "/run.py")
        self.put(key + "/source-snapshot.json", json.dumps({"files": [
            {"destination": "run.py", "sha256": hashlib.sha256(b"content").hexdigest()}]}))
        self.put(key + "/outputs/gates/fit.json")

    def migrated(self):
        self.package(nw.FUNGAL)
        for path in (self.root / nw.FUNGAL).rglob("*"):
            if path.is_file():
                self.put(nw.destination(nw.FUNGAL, path.relative_to(self.root / nw.FUNGAL).as_posix()),
                         path.read_text(encoding="utf-8"))

    def job(self, name, job="1", state="PENDING"):
        return [job, getpass.getuser(), name, state, "JobHeldUser", "/other", "/other/job"]

    def test_known_jobs_protect_indirect_inputs_and_held_work(self):
        for key in (nw.SWAPS, nw.RPI, nw.PAIRS, nw.PROJECTION, "regbn", "selective-correction"):
            self.package(key)
        rows = [self.job(name, str(i)) for i, name in enumerate(
            ("t49-widths", "regbn-check", "selective-check", "kiba-recovery"))]
        code, output = self.check(rows=rows)
        self.assertEqual(code, 0)
        for key in (nw.SWAPS, nw.RPI, nw.PAIRS, nw.PROJECTION, "regbn", "selective-correction"):
            self.assertIn("DEFER  " + key, output)

    def test_slurm_failure_and_unknown_jobs_defer(self):
        self.package("coupled-mamba-newton")
        for opts in ({"error": FileNotFoundError("squeue")}, {"rows": [self.job("unknown")]}):
            rc, output = self.check(**opts)
            self.assertEqual(rc, 2)
            self.assertIn("DEFER ALL", output)

    def test_read_only_slurm_queries_deduplicate_and_reject_incomplete_rows(self):
        line = "1|user|kiba-recovery|PENDING|JobHeldUser|/some/path|run\n"
        with patch.object(subprocess, "check_output", return_value=line) as run:
            self.assertEqual(len(nw.queue("igaribay")), 1)
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                self.assertEqual(call.args[0][0], "squeue")
        with patch.object(subprocess, "check_output", return_value="incomplete"):
            with self.assertRaises(ValueError):
                nw.queue("igaribay")

    def test_copy_and_same_size_change(self):
        self.migrated()
        rc, output = self.check("verify")
        self.assertEqual(rc, 0)
        self.assertIn("COPY VERIFIED", output)
        self.put("results/fungal-gates/gates/fit.json", "changed")
        rc, output = self.check("verify")
        self.assertEqual(rc, 2)
        self.assertIn("collisions", output)

    def test_missing_and_invalid_snapshot(self):
        self.package("grouped-stability")
        self.assertIn("PROPOSED", self.check()[1])
        self.put("grouped-stability/source-snapshot.json", "{}")
        self.assertIn("REVIEW", self.check()[1])

    def test_sources_changed_in_both_copies(self):
        self.migrated()
        for prefix in (nw.FUNGAL, "execution/fungal-gates"):
            self.put(prefix + "/run.py", "modified")
        self.assertIn("source checksum mismatch", self.check()[1])

    def test_routes_match_helper(self):
        for key in (nw.SWAPS, nw.PAIRS, nw.RPI, nw.FUNGAL):
            workspace = self.root / "execution" / nw.NAMES[key]
            workspace.mkdir(parents=True)
            if key == nw.SWAPS:
                (workspace / "run_encoder_swaps.py").touch()
            layout = newton_layout.paths(workspace)
            self.assertEqual(self.root / nw.destination(key, "outputs/file"),
                             layout["ARCC_RESULTS_ROOT"] / "file")
            if key in (nw.PAIRS, nw.RPI):
                self.assertEqual(self.root / nw.destination(key, "inputs/pair_entities/file"),
                                 layout["ARCC_PAIR_CACHE_ROOT"] / "file")

    def test_nested_workspace_and_duplicates(self):
        self.package(nw.NESTED)
        self.put(nw.NESTED + "/extension_embeddings/test/shard.npz")
        self.put("ecoli-rna-extension/extension_embeddings/test/shard.npz")
        _, output = self.check(deep=True)
        self.assertIn("nested NucleicBERT", output)
        self.assertIn("matches first directory", output)
        self.put(nw.NESTED + "/extension_embeddings/test/shard.npz", "changed")
        self.assertIn("different content", self.check(deep=True)[1])

    def test_other_users_job_and_script_references(self):
        self.package("coupled-mamba-newton")
        self.package("grouped-stability")
        self.put("grouped-stability/start.sh", "input=$root/coupled-mamba-newton/data")
        row = self.job("experiment", state="RUNNING")
        row[1] = "other"
        row[5] = str(self.root) + "/grouped-stability"
        self.assertIn("DEFER  coupled-mamba-newton", self.check(rows=[row])[1])

    def test_partial_copy(self):
        self.package(nw.FUNGAL)
        self.put("execution/fungal-gates/run.py")
        self.assertIn("partial destination", self.check()[1])

    def ready(self):
        self.migrated()
        self.package("coupled-mamba-newton")
        self.put("selective-correction/workspace.txt", "selective-correction")
        self.put("selective-correction/SHA256SUMS",
                 hashlib.sha256(b"selective-correction").hexdigest() + "  workspace.txt\n")
        self.put("selective-correction/outputs/logs/check.out")
        (self.root / "selective-correction/outputs/stage0").mkdir()
        self.put("encoder-swaps/Code/stage3/embeddings/a", "keep")
        self.put("selective-correction/run.py", 'ROOT / "third_party/regbn"')

    def run_pass(self, action, rows=()):
        with patch.object(nw, "queue", return_value=rows), contextlib.redirect_stdout(io.StringIO()):
            if action in ("check", "verify-pass"):
                nw.first_pass(self.root, action, "igaribay")
            else:
                with nw.migration_lock(self.root):
                    nw.first_pass(self.root, action, "igaribay")

    def test_fixed_pass_and_cleanup_are_idempotent(self):
        self.ready()
        before = self.state()
        self.run_pass("check")
        self.assertEqual(before, self.state())
        self.run_pass("apply", [self.job("regbn-check"), self.job("kiba-recovery")])
        self.run_pass("verify-pass")
        self.assertTrue((self.root / nw.FUNGAL).exists())
        self.assertTrue((self.root / "results/selective-correction/stage0").is_dir())
        self.run_pass("apply")
        self.run_pass("cleanup")
        self.run_pass("cleanup")
        self.run_pass("verify-pass")
        self.assertFalse((self.root / nw.FUNGAL).exists())
        self.assertTrue((self.root / "results/fungal-gates/gates/fit.json").is_file())
        self.assertEqual((self.root / "encoder-swaps/Code/stage3/embeddings/a").read_text(), "keep")

    def test_interrupt_then_resume(self):
        self.ready()
        move = nw.move_dir
        def interrupted(*args):
            move(*args)
            raise InterruptedError
        with patch.object(nw, "move_dir", interrupted), self.assertRaises(InterruptedError):
            self.run_pass("apply")
        self.assertTrue((self.root / "results/coupled-mamba").is_dir())
        with self.assertRaises(ValueError):
            self.run_pass("cleanup")
        self.run_pass("resume")
        self.run_pass("verify-pass")
        (self.root / nw.FUNGAL / "run.py").unlink()
        self.run_pass("cleanup")
        self.assertFalse((self.root / nw.FUNGAL).exists())

    def test_preflight_catches_collisions_and_jobs(self):
        self.ready()
        for job in ("selective-check", "fungal-gates-check", "unknown"):
            with self.assertRaises(ValueError):
                self.run_pass("apply", [self.job(job)])
        self.put("results/selective-correction/conflict")
        with self.assertRaises(ValueError):
            self.run_pass("apply")
        self.assertTrue((self.root / "coupled-mamba-newton/outputs").is_dir())

    def test_late_job_stops_next_move(self):
        self.ready()
        with patch.object(nw, "queue", side_effect=[[], [], [], [self.job("selective-check")]]), \
                nw.migration_lock(self.root), self.assertRaises(ValueError):
            nw.first_pass(self.root, "apply", "igaribay")
        self.assertTrue((self.root / "coupled-mamba-newton/run.py").is_file())
        self.assertTrue((self.root / "selective-correction/outputs").is_dir())

    def test_cleanup_never_deletes_changed_files(self):
        self.ready()
        self.run_pass("apply")
        for path in (nw.VERIFIER, "results/fungal-gates/gates/fit.json", nw.FUNGAL + "/new"):
            changed = self.put(path, "changed")
            with self.assertRaises(ValueError):
                self.run_pass("cleanup")
            self.assertTrue((self.root / nw.FUNGAL / "run.py").exists())
            self.assertTrue(changed.exists())
            if path == "results/fungal-gates/gates/fit.json":
                self.put(path)
            else:
                changed.unlink()
