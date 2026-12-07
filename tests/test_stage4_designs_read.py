"""Mamba notebook guards with invented records and blocked research entry points."""

from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from IPython.display import Markdown

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))
from shared_code.fusion import (
    correction_experiment, run_identity, swap_plan, swap_reporting, swap_results,
)
from test_swap_results import ENCODERS, RECIPE


ORIGINAL_ENCODERS = {"dna": "ntv2_100m", "rna": "rnafm", "prot": "esm2_8m"}


def invented_result(variant, *, val_score=0.5, test_score=0.4, tconv="equation"):
    config = {**RECIPE, "tconv": tconv}
    labels = np.array([0, 1, 1, 0, 1, 1], dtype=np.float32)
    indices = {"train": [0, 1], "val": [2, 3], "test": [4, 5]}
    inputs = {
        "encoders": ENCODERS,
        "rows": {"columns": ["sequence", "length"], "count": 6, "sha256": "a" * 64},
        "targets": {**run_identity.array_record(labels), "columns": ["Value"],
                    "task": "regression", "transform": "as_supplied"},
        "splits": {key: run_identity.array_record(value, np.int64)
                   for key, value in indices.items()},
        "split_targets": {key: run_identity.array_record(labels[value])
                          for key, value in indices.items()},
    }
    identity = run_identity.make_identity(
        benchmark="fixture", variant=variant, config=config, inputs=inputs,
        model={"contract": "synthetic"},
        loader=run_identity.blf_loader_spec(config, ("dna", "rna", "prot")),
    )
    return {
        "benchmark": "fixture", "variant": variant, "config": config,
        "epochs": 4, "best_epoch": 3, "seconds": 1.5,
        "val_score": val_score, "test_score": test_score,
        "test_truth": labels[indices["test"]].tolist(),
        "test_prediction": [0.8, 1.2], "identity": identity,
    }


class DesignReadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.references = self.folder / "references"
        self.designs = self.folder / "designs" / "fixture"
        self.references.mkdir()
        self.designs.mkdir(parents=True)
        notebook = json.loads((ROOT / "Code/stage3/coupled_mamba_reference.ipynb").read_text(
            encoding="utf-8"))
        self.cells = {cell["id"]: "".join(cell["source"])
                      for cell in notebook["cells"] if cell["cell_type"] == "code"}
        forbidden = Mock(side_effect=AssertionError("Research entry point reached"))
        self.bootstrap = Mock(return_value={"difference": 0.1, "ci_low": 0.01, "ci_high": 0.2})
        self.env = {
            "Path": Path, "SimpleNamespace": SimpleNamespace, "np": np, "pd": pd,
            "CODE_DIR": self.folder / "Code", "Markdown": Markdown, "display": Mock(),
            "hashlib": hashlib, "run_identity": run_identity, "swap_plan": swap_plan,
            "swap_results": swap_results,
            "train": SimpleNamespace(
                TrainConfig=lambda **settings: SimpleNamespace(**{**RECIPE, **settings}),
                run=forbidden, fit=forbidden, paired_bootstrap=self.bootstrap,
            ),
            "blf": SimpleNamespace(
                ENCODER_OF_MODALITY=ENCODERS,
                BenchmarkStreams=SimpleNamespace(open=forbidden),
            ),
            "time": SimpleNamespace(time=lambda: 0),
        }
        self.execute("mamba-execution-paths")
        self.execute("36da38f2")
        # These focused contrast fixtures explicitly exercise the analysis branch.
        self.env["RUN_BOOTSTRAP"] = True
        self.env.update(READ_NEWTON=False, BENCHMARKS=("fixture",),
                        HISTORICAL_REFERENCE_DIRS={"fixture": (self.references,)},
                        LOCAL_RESULTS_ROOT=self.designs.parent)
        self.env["BENCHMARK_LABELS"]["fixture"] = "Fixture"
        for cell_id in ("design-reference-evidence", "9cf640cc", "design-single-selection",
                        "design-pairing-check", "8a27ac49"):
            self.execute(cell_id)

    def execute(self, cell_id):
        with redirect_stdout(StringIO()):
            exec(compile(self.cells[cell_id], f"synthetic:{cell_id}", "exec"), self.env)

    def test_settings_require_saved_reading_or_local_fitting(self):
        source = self.cells["mamba-execution-paths"].replace(
            "READ_SAVED_RESULTS = True", "READ_SAVED_RESULTS = False", 1,
        )
        with self.assertRaisesRegex(ValueError, "Choose saved-results mode or local fitting"):
            exec(compile(source, "synthetic:mamba-execution-paths", "exec"), self.env.copy())

    def save(self, name, record, *, design=False):
        path = (self.designs if design else self.references) / name
        path.write_text(json.dumps(record), encoding="utf-8")
        return path

    def save_singles(self):
        return {
            variant: self.save(f"single-{index}.json", invented_result(variant))
            for index, variant in enumerate(self.env["SINGLE_VARIANTS"])
        }

    def original_encoder_result(self, variant, *, legacy=False, **settings):
        """Use the declared original mapping while keeping every value invented."""
        self.env["blf"].ENCODER_OF_MODALITY = ORIGINAL_ENCODERS
        record = invented_result(variant, **settings)
        record["identity"]["inputs"]["encoders"] = dict(ORIGINAL_ENCODERS)
        if legacy:
            record.pop("identity")
        return record

    def approve_legacy(self, paths):
        """Bind temporary reference files to an invented later-audit context."""
        exemplar = self.original_encoder_result("concat")
        context = deepcopy(exemplar["identity"]["inputs"])
        context.pop("encoders")
        references, sources = [], {}
        for path in paths:
            data = json.loads(path.read_bytes())
            relative = path.relative_to(self.folder).as_posix()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            references.append({"path": relative, "sha256": digest,
                               "benchmark": data["benchmark"], "variant": data["variant"]})
            sources["D:\\historical\\repository\\" + relative.replace("/", "\\")] = digest
        audit = self.folder / "audit.json"
        audit.write_text(json.dumps({"identity": {
            "schema": "swap.paired-report.v1", "benchmark": "fixture",
            "config": RECIPE, "context": context, "sources": sources,
        }}), encoding="utf-8")
        manifest = self.env["LEGACY_REFERENCE_RECORD"]
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({
            "schema": "blf.reference-reuse.v1", "scope": "tier4_designs.references",
            "encoders": ORIGINAL_ENCODERS, "references": references,
            "audits": {"fixture": {"path": audit.relative_to(self.folder).as_posix(),
                                    "sha256": hashlib.sha256(audit.read_bytes()).hexdigest()}},
            "qualification": "Synthetic accepted comparison evidence; producer unknown.",
        }), encoding="utf-8")

    def save_legacy_singles(self, *, missing_predictions=False):
        paths = []
        for index, variant in enumerate(self.env["SINGLE_VARIANTS"]):
            native_fallback = variant in ("unimodal:rna", "unimodal:prot")
            record = self.original_encoder_result(
                variant, legacy=True, tconv="appendix" if native_fallback else "equation",
            )
            if missing_predictions and native_fallback:
                record.pop("test_truth")
                record.pop("test_prediction")
            paths.append(self.save(f"legacy-{index}.json", record))
        self.approve_legacy(paths)
        return paths

    def inventory(self):
        before = {path: path.read_bytes() for path in self.folder.rglob("*.json")}
        self.execute("design-result-inventory")
        self.execute("design-score-display")
        self.assertEqual(before, {path: path.read_bytes() for path in self.folder.rglob("*.json")})
        return self.env["runs"]["fixture"]

    def test_selection_uses_validation_and_declared_tie_order(self):
        self.save_singles()
        found = self.inventory()
        self.assertEqual(found["best single name"], "unimodal:dna")
        self.assertEqual(self.env["coverage_rows"][0]["Input provenance"], "recorded inputs")
        record = invented_result("unimodal:rna", val_score=0.8, test_score=-0.9)
        self.save("single-1.json", record)
        found = self.inventory()
        self.assertEqual(found["best single name"], "unimodal:rna")

    def test_newton_matches_seed_and_cache_and_requires_three_scores_for_mean(self):
        self.env.update(READ_NEWTON=True, RUN_BOOTSTRAP=False,
                        SCORE_BENCHMARK="fixture",
                        NEWTON_RESULTS_ROOT=self.designs.parent, NEWTON_PHASE_A=self.references)
        references = self.references / "fixture"
        references.mkdir()
        manifest = self.designs / "run-inputs.json"
        manifest.write_text("{}", encoding="utf-8")
        binding = hashlib.sha256(manifest.read_bytes()).hexdigest()
        singles = self.env["SINGLE_VARIANTS"]
        designs = self.env["DESIGNS"]
        for seed in (0, 1, 2):
            for variant in ("concat", "mil", "cross", *singles, *designs):
                best = "unimodal:rna" if seed == 0 else "unimodal:dna"
                record = invented_result(variant, val_score=0.8 if variant == best else 0.5,
                                         test_score=(seed + 1) / 10)
                record["seconds"] = (60.0, 360.0, 180.0)[seed]
                record["epochs"] = (4, 9, 6)[seed]
                record["config"]["seed"] = seed
                record["identity"]["config"]["seed"] = seed
                if variant == "mil":
                    record["config"]["entropy_lambda"] = 0.01
                    record["identity"]["config"]["entropy_lambda"] = 0.01
                record["identity"]["inputs"]["caches"] = dict(ENCODERS)
                folder = references
                if variant in designs:
                    record["producer"] = {"mamba_execution": {"run_inputs_sha256": binding}}
                    folder = self.designs
                path = swap_plan.result_path(folder, "fixture", variant, record["config"])
                path.write_text(json.dumps(record), encoding="utf-8")

        found = self.inventory()
        self.execute("mamba-mean-scores")
        self.assertEqual(found["best single name"], "unimodal:rna")
        self.assertEqual(self.env["coverage_rows"][0]["Design fits"], "9/9")
        self.assertEqual(self.env["coverage_rows"][0]["Reference fits"], "21/21")
        self.assertEqual(self.env["coverage_rows"][0]["Validation-selected single"], "RNA-FM native single")
        self.assertEqual(self.env["table"].loc["MIL gated"].tolist(), [0.1, 0.2, 0.3])
        self.assertAlmostEqual(self.env["mean_rows"][0]["Shared recurrence"], 0.2)
        self.assertEqual(self.env["mean_rows"][0]["Validation-selected single"], "RNA-FM native single")
        self.execute("mamba-runtime-table")
        runtime = self.env["display"].call_args.args[0]
        self.assertEqual(runtime.loc["Fixture", "Shared recurrence"], "3.00 min · 6 epochs")

        config = {**vars(self.env["CONFIG"]), "seed": 1, "entropy_lambda": 0.01}
        mil_path = swap_plan.result_path(references, "fixture", "mil", config)
        mil_data = json.loads(mil_path.read_bytes())
        wrong_penalty = deepcopy(mil_data)
        wrong_penalty["config"]["entropy_lambda"] = 0.02
        wrong_penalty["identity"]["config"]["entropy_lambda"] = 0.02
        mil_path.write_text(json.dumps(wrong_penalty), encoding="utf-8")
        self.inventory()
        self.execute("mamba-mean-scores")
        self.assertEqual(self.env["coverage_rows"][0]["Reference fits"], "20/21")
        self.assertTrue(np.isnan(self.env["table"].loc["MIL gated", "Seed 1"]))
        self.assertTrue(np.isnan(self.env["mean_rows"][0]["MIL gated"]))
        self.assertAlmostEqual(self.env["mean_rows"][0]["Shared recurrence"], 0.2)
        mil_path.write_text(json.dumps(mil_data), encoding="utf-8")

        config = {**vars(self.env["CONFIG"]), "seed": 2}
        path = swap_plan.result_path(self.designs, "fixture", "coupled_mamba", config)
        altered = json.loads(path.read_bytes())
        altered["identity"]["inputs"]["caches"]["rna"] = "different"
        path.write_text(json.dumps(altered), encoding="utf-8")
        self.inventory()
        self.execute("mamba-mean-scores")
        self.assertEqual(self.env["coverage_rows"][0]["Design fits"], "8/9")
        self.assertTrue(np.isnan(self.env["table"].loc["Shared recurrence", "Seed 2"]))
        self.assertTrue(np.isnan(self.env["mean_rows"][0]["Shared recurrence"]))
        self.execute("mamba-runtime-table")
        runtime = self.env["display"].call_args.args[0]
        self.assertEqual(runtime.loc["Fixture", "Shared recurrence"], "2/3 fits")
        self.assertEqual(runtime.loc["Fixture", "Separate recurrence"], "3.00 min · 6 epochs")
        self.assertTrue(any("caches differ" in issue["reason"] for issue in self.env["reader_issues"]))
        self.bootstrap.assert_not_called()

    def test_empty_results_report_missing_without_bootstrapping(self):
        found = self.inventory()
        self.assertIsNone(found["best single"])
        self.execute("design-bootstrap-display")
        self.assertEqual(len(self.env["rows"]), len(self.env["CONTRASTS"]))
        self.assertTrue(all(row["Issue"] == "Fit unavailable" for row in self.env["rows"]))
        self.bootstrap.assert_not_called()

    def test_missing_invalid_or_duplicate_single_never_selects_partial_set(self):
        paths = self.save_singles()
        target = paths["unimodal:rna"]
        original = target.read_bytes()
        for mode in ("missing", "invalid", "duplicate"):
            with self.subTest(mode=mode):
                target.write_bytes(original)
                duplicate = self.references / "duplicate.json"
                duplicate.unlink(missing_ok=True)
                if mode == "missing":
                    target.unlink()
                elif mode == "invalid":
                    data = json.loads(original)
                    data["val_score"] = None
                    target.write_text(json.dumps(data), encoding="utf-8")
                else:
                    duplicate.write_bytes(original)
                found = self.inventory()
                self.assertIsNone(found["best single"])
                self.assertIn("unimodal:dna", found)
                self.assertIn("coverage incomplete", self.env["coverage_rows"][0]["Selection issue"])

    def test_legacy_scores_remain_visible_but_selection_is_unverified(self):
        for variant, path in self.save_singles().items():
            record = invented_result(variant)
            record.pop("identity")
            path.write_text(json.dumps(record), encoding="utf-8")
        found = self.inventory()
        self.assertIsNone(found["best single"])
        self.assertEqual(len([v for v in self.env["SINGLE_VARIANTS"] if v in found]), 4)
        self.assertTrue(self.env["coverage_rows"][0]["Selection issue"])

    def test_selection_refuses_different_recorded_cohorts(self):
        self.save_singles()
        changed = invented_result("unimodal:rna", val_score=0.99)
        changed["identity"]["inputs"]["rows"]["sha256"] = "b" * 64
        self.save("single-1.json", changed)
        self.assertIsNone(self.inventory()["best single"])
        self.assertIn("different recorded", self.env["coverage_rows"][0]["Selection issue"])

    def test_approved_legacy_selection_needs_scores_not_missing_prediction_arrays(self):
        paths = self.save_legacy_singles(missing_predictions=True)
        found = self.inventory()
        self.assertEqual(found["best single name"], "unimodal:dna")
        self.assertEqual(self.env["coverage_rows"][0]["Input provenance"],
                         "qualified legacy reference reuse")
        self.assertEqual(found["unimodal:rna"]["config"]["tconv"], "appendix")
        for path in paths:
            self.assertNotIn("identity", json.loads(path.read_bytes()))
        design = self.original_encoder_result("coupled_mamba")
        with self.assertRaisesRegex(ValueError, "targets or predictions absent"):
            self.env["paired_design_comparison"](
                design, found["unimodal:rna"], "regression",
                self.env["reference_sources"]["fixture"],
            )
        self.bootstrap.assert_not_called()

    def test_disabling_legacy_reuse_keeps_approved_scores_but_blocks_selection(self):
        self.save_legacy_singles()
        self.env["ALLOW_LEGACY_REFERENCE_REUSE"] = False
        found = self.inventory()
        self.assertIsNone(found["best single"])
        self.assertTrue(all(name in found for name in self.env["SINGLE_VARIANTS"]))
        self.assertTrue(self.env["coverage_rows"][0]["Selection issue"])
        self.bootstrap.assert_not_called()

    def test_approved_file_with_invalid_modern_identity_cannot_use_legacy_fallback(self):
        paths = self.save_legacy_singles()
        target = paths[0]
        original = json.loads(target.read_bytes())
        for identity in (None, {}, {"schema": "broken"}):
            with self.subTest(identity=identity):
                target.write_text(json.dumps({**original, "identity": identity}), encoding="utf-8")
                self.approve_legacy(paths)
                self.assertIsNone(self.inventory()["best single"])
        self.bootstrap.assert_not_called()

    def test_qualified_reference_pair_retains_label_arrays_and_bootstrap_settings(self):
        legacy = self.original_encoder_result("concat", legacy=True)
        path = self.save("legacy-concat.json", legacy)
        self.approve_legacy([path])
        modern = self.original_encoder_result("coupled_mamba")
        self.save("coupled.json", modern, design=True)
        before = deepcopy((legacy, modern))
        files_before = {p: p.read_bytes() for p in self.folder.rglob("*.json")}
        self.inventory()
        self.execute("design-bootstrap-display")
        self.bootstrap.assert_called_once()
        args, kwargs = self.bootstrap.call_args
        self.assertEqual(args[0].test_prediction, modern["test_prediction"])
        self.assertEqual(args[1].test_truth, legacy["test_truth"])
        self.assertEqual(kwargs, {"draws": 2000, "seed": 0})
        row = next(r for r in self.env["rows"] if r["Comparison"] == "Shared recurrence minus Concatenation")
        self.assertEqual(row["Input provenance"], "qualified legacy reference reuse")
        self.assertEqual(row["Issue"], "")
        self.assertEqual((legacy, modern), before)
        self.assertEqual(files_before, {p: p.read_bytes() for p in self.folder.rglob("*.json")})

    def test_qualified_pair_still_rejects_changed_modern_rows_splits_targets_or_encoders(self):
        legacy = self.original_encoder_result("concat", legacy=True)
        path = self.save("legacy-concat.json", legacy)
        self.approve_legacy([path])
        sources = {"concat": path}
        for field in ("rows", "splits", "targets", "encoders"):
            with self.subTest(field=field):
                modern = self.original_encoder_result("coupled_mamba")
                inputs = modern["identity"]["inputs"]
                if field == "splits":
                    inputs[field]["test"]["sha256"] = "b" * 64
                elif field == "encoders":
                    inputs[field]["rna"] = "different_encoder"
                else:
                    inputs[field]["sha256"] = "b" * 64
                with self.assertRaisesRegex(ValueError, "ordered inputs"):
                    self.env["paired_design_comparison"](modern, legacy, "regression", sources)
        self.bootstrap.assert_not_called()

    def test_changed_approved_file_blocks_selection_without_changing_saved_scores(self):
        paths = self.save_legacy_singles()
        paths[0].write_bytes(paths[0].read_bytes() + b"\n")
        found = self.inventory()
        self.assertIsNone(found["best single"])
        self.assertIn("unimodal:dna", found)
        self.assertTrue(self.env["coverage_rows"][0]["Selection issue"])
        self.bootstrap.assert_not_called()

    def test_approved_source_is_rechecked_after_inventory_before_bootstrap(self):
        reference = self.original_encoder_result("concat", legacy=True)
        path = self.save("legacy-concat.json", reference)
        self.approve_legacy([path])
        self.save("coupled.json", self.original_encoder_result("coupled_mamba"), design=True)
        self.inventory()
        path.write_bytes(path.read_bytes() + b"\n")
        self.execute("design-bootstrap-display")
        row = next(r for r in self.env["rows"] if r["Comparison"] == "Shared recurrence minus Concatenation")
        self.assertTrue(row["Issue"])
        self.bootstrap.assert_not_called()

    def test_legacy_design_is_never_given_a_reference_source(self):
        reference = self.original_encoder_result("concat", legacy=True)
        reference_path = self.save("legacy-concat.json", reference)
        design = self.original_encoder_result("coupled_mamba", legacy=True)
        design_path = self.save("legacy-design.json", design, design=True)
        self.approve_legacy([reference_path, design_path])
        self.inventory()
        self.assertNotIn("coupled_mamba", self.env["reference_sources"]["fixture"])
        self.execute("design-bootstrap-display")
        row = next(r for r in self.env["rows"] if r["Comparison"] == "Shared recurrence minus Concatenation")
        self.assertTrue(row["Issue"])
        self.bootstrap.assert_not_called()

    def test_reader_checks_content_not_filename_and_preserves_native_fallback(self):
        self.save_singles()
        self.save("coupled_mamba__seed0.json", invented_result("coupled_mamba", tconv="appendix"),
                  design=True)
        fallback = invented_result("unimodal:rna", tconv="appendix")
        self.save("single-1.json", fallback)
        found = self.inventory()
        self.assertEqual(found["unimodal:rna"]["config"]["tconv"], "appendix")
        self.assertNotIn("coupled_mamba", found)
        self.assertIsNotNone(found["best single"])
        self.save("preferred.json", invented_result("unimodal:rna"))
        self.assertEqual(self.inventory()["unimodal:rna"]["config"]["tconv"], "equation")

    def test_pairing_rejects_reordered_rows_even_when_all_test_labels_equal(self):
        first, second = invented_result("coupled_mamba"), invented_result("concat")
        self.assertEqual(first["test_truth"], second["test_truth"])
        second["identity"]["inputs"]["rows"]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "ordered inputs"):
            self.env["paired_design_comparison"](first, second, "regression")
        self.bootstrap.assert_not_called()

    def test_pairing_rejects_different_splits_and_unknown_provenance(self):
        first = invented_result("coupled_mamba")
        for mode in ("split", "legacy", "partial"):
            with self.subTest(mode=mode):
                second = invented_result("concat")
                if mode == "split":
                    second["identity"]["inputs"]["splits"]["test"]["sha256"] = "b" * 64
                elif mode == "legacy":
                    second.pop("identity")
                else:
                    second["identity"]["inputs"].pop("rows")
                with self.assertRaises(ValueError):
                    self.env["paired_design_comparison"](first, second, "regression")
        self.bootstrap.assert_not_called()

    def test_pairing_checks_saved_target_fingerprint_and_prediction_arrays(self):
        for mode in ("wrong_targets", "missing_predictions", "nonfinite", "wrong_length"):
            with self.subTest(mode=mode):
                first, second = invented_result("coupled_mamba"), invented_result("concat")
                if mode == "wrong_targets":
                    first["test_truth"] = second["test_truth"] = [2.0, 2.0]
                elif mode == "missing_predictions":
                    second.pop("test_prediction")
                elif mode == "nonfinite":
                    second["test_prediction"] = [float("nan"), 1.0]
                else:
                    second["test_prediction"] = [1.0]
                with self.assertRaises(ValueError):
                    self.env["paired_design_comparison"](first, second, "regression")
        self.bootstrap.assert_not_called()

    def test_valid_pair_preserves_original_arrays_bootstrap_draws_and_seed(self):
        first, second = invented_result("coupled_mamba"), invented_result("concat")
        before = deepcopy((first, second))
        value = self.env["paired_design_comparison"](first, second, "regression")
        self.assertEqual(value, self.bootstrap.return_value)
        args, kwargs = self.bootstrap.call_args
        self.assertEqual(args[0].test_truth, first["test_truth"])
        self.assertEqual(args[1].test_prediction, second["test_prediction"])
        self.assertEqual(args[2], "regression")
        self.assertEqual(kwargs, {"draws": 2000, "seed": 0})
        self.assertEqual((first, second), before)

    def test_classification_requires_valid_class_ids_and_matching_task(self):
        first, second = invented_result("coupled_mamba"), invented_result("concat")
        for record in (first, second):
            inputs = record["identity"]["inputs"]
            labels = np.array([0, 1, 1, 0, 1, 1], dtype=np.int64)
            inputs["targets"].update(run_identity.array_record(labels), task="classification")
            inputs["split_targets"] = {
                key: run_identity.array_record(labels[indices])
                for key, indices in {"train": [0, 1], "val": [2, 3], "test": [4, 5]}.items()
            }
            record["test_truth"] = [1, 1]
            record["test_prediction"] = [0, 2]
        self.env["paired_design_comparison"](first, second, "classification")
        self.bootstrap.assert_called_once()
        self.bootstrap.reset_mock()
        for predictions in ([0.5, 1], [0, 3], [-1, 1]):
            second["test_prediction"] = predictions
            with self.assertRaises(ValueError):
                self.env["paired_design_comparison"](first, second, "classification")
        with self.assertRaisesRegex(ValueError, "task differs"):
            self.env["paired_design_comparison"](first, first, "regression")
        self.bootstrap.assert_not_called()

    def test_missing_best_does_not_block_independent_verified_contrast(self):
        self.save("concat.json", invented_result("concat"))
        self.save("coupled.json", invented_result("coupled_mamba"), design=True)
        self.inventory()
        self.execute("design-bootstrap-display")
        self.bootstrap.assert_called_once()
        rows = self.env["rows"]
        self.assertEqual(next(r for r in rows if r["Comparison"] == "Shared recurrence minus Concatenation")["Issue"], "")
        self.assertEqual(next(r for r in rows if r["Comparison"] == "Shared recurrence minus Validation-selected single")["Issue"], "Fit unavailable")

    def three_seed_fixture(self):
        """Invented Newton fits whose recorded rows match an invented benchmark file."""
        frame = pd.DataFrame({
            "sequence": ["AAA", "CCC", "GGG", "TTT", "ACG", "ACG"], "length": [3] * 6,
            "Value": [0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            "Split": ["train", "train", "val", "val", "test", "test"],
        })
        data_root = self.folder / "datasets"
        data_root.mkdir()
        (data_root / "fixture.csv").write_text("invented\n", encoding="utf-8")
        context = swap_reporting.benchmark_context(
            frame, task="regression", label_column="Value", split_column="Split")
        references = self.references / "fixture"
        references.mkdir()
        manifest = self.designs / "run-inputs.json"
        manifest.write_text("{}", encoding="utf-8")
        binding = hashlib.sha256(manifest.read_bytes()).hexdigest()
        for seed in (0, 1, 2):
            for variant in ("concat", "mil", "cross", *self.env["SINGLE_VARIANTS"],
                            *self.env["DESIGNS"]):
                score = (seed + 1) / 10
                record = invented_result(
                    variant, val_score=0.8 if variant == "unimodal:rna" else 0.5, test_score=score)
                # The stub scorer below reads the score back from the first prediction.
                record["test_prediction"] = [score, score]
                record["config"]["seed"] = record["identity"]["config"]["seed"] = seed
                if variant == "mil":
                    record["config"]["entropy_lambda"] = 0.01
                    record["identity"]["config"]["entropy_lambda"] = 0.01
                record["identity"]["inputs"].update(context, caches=dict(ENCODERS))
                folder = references
                if variant in self.env["DESIGNS"]:
                    record["producer"] = {"mamba_execution": {"run_inputs_sha256": binding}}
                    folder = self.designs
                swap_plan.result_path(folder, "fixture", variant, record["config"]).write_text(
                    json.dumps(record), encoding="utf-8")

        intervals = Mock(side_effect=lambda task, truth, predictions, comparisons, **settings: [
            {"comparison": label, "difference": 0.1, "ci_low": 0.01, "ci_high": 0.2,
             "first_wins": 0.9, "rows": 2, "groups": 1}
            for label, _, _ in comparisons
        ])
        # The report records a checksum of each analysis module, so the stubs need a source file.
        stub_source = self.folder / "stub.py"
        stub_source.write_text("", encoding="utf-8")
        self.env["train"].seed_averaged_bootstrap = intervals
        self.env["train"].score_rows = lambda task, truth, prediction: float(prediction[0])
        self.env["train"].__file__ = str(stub_source)
        self.env.update(
            json=json, swap_reporting=swap_reporting, correction_experiment=correction_experiment,
            datasets=SimpleNamespace(
                __file__=str(stub_source),
                DATASETS={"fixture": SimpleNamespace(
                    task="regression", label_column="Value", split_column="Split",
                    path="fixture.csv")},
                blf_benchmark_rows=Mock(side_effect=lambda key, data_dir: frame),
            ),
            READ_NEWTON=True, RUN_BOOTSTRAP=False, RUN_ANALYSIS=False, SCORE_BENCHMARK="fixture",
            NEWTON_RESULTS_ROOT=self.designs.parent, NEWTON_PHASE_A=self.references,
            DATA_ROOT=data_root, REPORT_PATH=self.folder / "reports" / "three-seed.json",
        )
        self.inventory()
        for cell_id in ("design-three-seed-contrasts", "design-three-seed-helpers"):
            self.execute(cell_id)
        return frame, intervals

    def test_three_seed_report_needs_the_newton_view(self):
        source = self.cells["mamba-execution-paths"].replace(
            "RUN_ANALYSIS = False", "RUN_ANALYSIS = True", 1,
        ).replace('RESULT_SET = "newton"', 'RESULT_SET = "historical"', 1)
        with self.assertRaisesRegex(ValueError, "three-seed paired report needs"):
            exec(compile(source, "synthetic:mamba-execution-paths", "exec"), self.env.copy())

    def test_three_seed_report_pairs_every_seed_and_never_replaces_a_saved_report(self):
        _, intervals = self.three_seed_fixture()
        report_path = self.env["REPORT_PATH"]

        # Default reading neither resamples nor reads benchmark rows.
        self.execute("design-three-seed-report")
        self.execute("design-three-seed-display")
        self.assertIsNone(self.env["paired_report"])
        self.assertEqual(self.env["interval_rows"], [])
        intervals.assert_not_called()
        self.env["datasets"].blf_benchmark_rows.assert_not_called()

        self.env["RUN_ANALYSIS"] = True
        self.execute("design-three-seed-report")
        intervals.assert_called_once()
        task, truth, predictions, comparisons = intervals.call_args.args
        settings = intervals.call_args.kwargs
        self.assertEqual((task, truth.tolist()), ("regression", [1.0, 1.0]))
        self.assertEqual(set(predictions), {"mamba_bottleneck", "uncoupled_mamba", "coupled_mamba",
                                            "concat", "cross", "unimodal:rna"})
        self.assertEqual([run.tolist() for run in predictions["coupled_mamba"]],
                         [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]])
        self.assertEqual(len(comparisons), len(self.env["THREE_SEED_CONTRASTS"]))
        self.assertIn(("mamba_bottleneck minus unimodal:rna", "mamba_bottleneck", "unimodal:rna"),
                      comparisons)
        self.assertEqual(settings["groups"].tolist(), ["ACG", "ACG"])
        self.assertEqual((settings["draws"], settings["seed"]),
                         (self.env["BOOTSTRAP_DRAWS"], self.env["BOOTSTRAP_SEED"]))
        published = report_path.read_bytes()
        saved = json.loads(published)
        self.assertEqual(saved, self.env["paired_report"])
        self.assertEqual(saved["selected_single"], {"fixture": "unimodal:rna"})
        self.assertEqual(len(saved["paired_intervals"]), len(comparisons))
        # One benchmark file, and six predictors at three seeds.
        self.assertEqual(len(saved["sources"]), 1 + 6 * 3)

        # Reading the saved report shows it without resampling again.
        self.env["RUN_ANALYSIS"] = False
        self.execute("design-three-seed-report")
        self.execute("design-three-seed-display")
        self.execute("design-three-seed-findings")
        intervals.assert_called_once()
        rows = self.env["interval_rows"]
        self.assertEqual(len(rows), len(comparisons))
        self.assertEqual(rows[6]["Comparison"],
                         "No recurrence minus RNA-FM native single (validation-selected)")
        self.assertTrue(rows[0]["Interval excludes zero"])

        # An agreeing recalculation keeps the file; a different one is refused.
        self.env["RUN_ANALYSIS"] = True
        self.execute("design-three-seed-report")
        self.assertEqual(report_path.read_bytes(), published)
        intervals.side_effect = lambda task, truth, predictions, comparisons, **settings: [
            {"comparison": label, "difference": 0.3, "ci_low": 0.2, "ci_high": 0.4,
             "first_wins": 1.0, "rows": 2, "groups": 1}
            for label, _, _ in comparisons
        ]
        with self.assertRaisesRegex(ValueError, "different completed report"):
            self.execute("design-three-seed-report")
        self.assertEqual(report_path.read_bytes(), published)

        # A consumed fit that changes after publication stops the saved report from being read.
        self.env["RUN_ANALYSIS"] = False
        config = {**vars(self.env["CONFIG"]), "seed": 1}
        consumed = swap_plan.result_path(self.designs, "fixture", "coupled_mamba", config)
        consumed.write_bytes(consumed.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "missing, changed"):
            self.execute("design-three-seed-report")

    def test_three_seed_report_refuses_partial_seeds_changed_rows_and_rescored_fits(self):
        frame, intervals = self.three_seed_fixture()
        self.env["RUN_ANALYSIS"] = True
        config = {**vars(self.env["CONFIG"]), "seed": 2}
        path = swap_plan.result_path(self.designs, "fixture", "uncoupled_mamba", config)
        original = path.read_bytes()

        path.unlink()
        self.inventory()
        with self.assertRaisesRegex(ValueError, "No partial-seed averaging"):
            self.execute("design-three-seed-report")
        path.write_bytes(original)
        self.inventory()

        frame.loc[0, "sequence"] = "AAT"
        with self.assertRaisesRegex(ValueError, "rows, targets or splits differ"):
            self.execute("design-three-seed-report")
        frame.loc[0, "sequence"] = "AAA"

        altered = json.loads(original)
        altered["test_score"] = 0.9
        path.write_text(json.dumps(altered), encoding="utf-8")
        self.inventory()
        with self.assertRaisesRegex(ValueError, "saved test score differs"):
            self.execute("design-three-seed-report")

        intervals.assert_not_called()
        self.assertFalse(self.env["REPORT_PATH"].exists())

    def test_saved_mode_never_opens_streams_or_requests_producer_identity(self):
        forbidden = Mock(side_effect=AssertionError("Producer called in saved mode"))
        self.env["blf_cache_recovery"] = SimpleNamespace(
            write_recovery_record=forbidden, execution_records=forbidden)
        for read_saved_results in (True, False):
            with self.subTest(read_saved_results=read_saved_results):
                self.env["READ_SAVED_RESULTS"] = read_saved_results
                self.execute("e1ca48b5")
                self.execute("12088db5")
        self.env["blf"].BenchmarkStreams.open.assert_not_called()
        self.env["train"].run.assert_not_called()
        forbidden.assert_not_called()

    def test_training_wires_existing_identity_adapter_without_changing_fit_requests(self):
        streams = SimpleNamespace(close=Mock())
        opened = Mock(return_value=streams)
        records = {"run_identity": {"fixture": True}, "producer": {"fixture": True}}
        producer = Mock(return_value=records)
        fit = Mock()
        self.env.update(READ_SAVED_RESULTS=False, RUN_TRAINING=True,
                        blf_cache_recovery=SimpleNamespace(execution_records=producer),
                        RECOVERY_RECORDS={"fixture": self.folder / "cache-recovery.json"},
                        blf=SimpleNamespace(BenchmarkStreams=SimpleNamespace(open=opened)),
                        train=SimpleNamespace(run=fit), DEVICE="cpu")
        self.execute("12088db5")
        self.assertEqual([call.args[1] for call in fit.call_args_list], list(self.env["DESIGNS"]))
        for call in fit.call_args_list:
            self.assertEqual(call.args[0], streams)
            self.assertEqual(call.args[2:], (self.env["CONFIG"], "cpu", self.designs))
            self.assertEqual(call.kwargs, records)
        self.assertEqual(producer.call_count, len(self.env["DESIGNS"]))
        streams.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
