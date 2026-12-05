"""Saved-swap analysis on tiny synthetic JSONs; no research files or models used."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))
from shared_code.fusion import swap_reporting


RECIPE = dict(lr=3e-5, weight_decay=1e-5, batch_size=32, max_epochs=500,
              early_stopping_patience=20, plateau_patience=5,
              entropy_lambda=0.0, channels=100, tconv="equation", seed=0)
ORIGINAL = dict(dna="dna_fixture", rna="rna_fixture", prot="protein_fixture")
TRUTH = [0, 1, 0, 1, 0, 1]


class SwapReportingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original = self.root / "original"
        self.swaps = self.root / "swaps"
        self.frame = pd.DataFrame(dict(sequence=[f"sequence-{i}" for i in range(8)],
                                       length=[10] * 8, Value=[0, 1, *TRUTH],
                                       Split=["train", "val", *(["test"] * 6)]))
        self.context = swap_reporting.benchmark_context(
            self.frame, task="classification", label_column="Value", split_column="Split")
        self.groups = self.frame.sequence.to_numpy()[2:]
        for seed in (0, 1, 2):
            for name in ("unimodal:dna", "unimodal:rna", "unimodal:prot",
                         "unimodal-grid:rna", "concat", "cross"):
                self.write(self.original, name, seed, 0.0)
            for penalty in (0.01, 0.5, 1.0):
                self.write(self.original, "mil", seed, penalty,
                           val_score=0.8 if penalty == 0.01 else 0.4)
            for name in ("unimodal:rna", "concat", "mil", "cross"):
                prediction = TRUTH if name == "unimodal:rna" else [0, 1, 0, 1, 0, 0]
                self.write(self.swaps / "replacement", name, seed,
                           0.01 if name == "mil" else 0.0,
                           test_prediction=prediction, val_score=0.8 if seed == 0 else 0.1)

    def write(self, folder, variant, seed, penalty, **fields):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{variant.replace(':', '-')}__{penalty}__{seed}.json"
        result = dict(benchmark="fixture", variant=variant,
                      config={**RECIPE, "seed": seed, "entropy_lambda": penalty},
                      epochs=3, best_epoch=2, seconds=1.0,
                      val_score=0.6, test_score=0.5,
                      test_truth=TRUTH, test_prediction=[0] * 6)
        result.update(fields)
        path.write_text(json.dumps(result), encoding="utf-8")
        return path

    def collect(self, **changes):
        return swap_reporting.collect(**{
            "benchmark": "fixture", "config": RECIPE,
            "original_folders": [self.original], "original_encoders": ORIGINAL,
            "swaps": [("rna", "replacement", False)], "swap_root": self.swaps,
            **changes})

    def calculate(self, bundle=None, **changes):
        return swap_reporting.calculate(self.collect() if bundle is None else bundle, **{
            "truth": TRUTH, "groups": self.groups, "task": "classification",
            "context": self.context, "draws": 30, "n_classes": 2, **changes})

    def test_fixed_selection_does_not_follow_test_scores_or_repeat_validation(self):
        self.write(self.original, "unimodal:dna", 0, 0.0, test_score=1.0)
        self.write(self.original, "unimodal:dna", 1, 0.0, val_score=0.99)
        bundle = self.collect()
        self.assertEqual(bundle["best_singles"]["replacement"], "unimodal:rna")
        self.assertEqual(bundle["mil_lambda"], 0.01)
        contrasts = bundle["comparisons"]
        self.assertEqual(len(contrasts), 9)
        self.assertEqual({c["kind"] for c in contrasts},
                         {"representation", "replacement", "complementarity", "method"})

    def test_known_difference_and_all_three_seed_mean(self):
        result = self.calculate()
        rows = [r for r in result["seed_summary"] if r["kind"] == "representation"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["available_seeds"], [0, 1, 2])
        self.assertEqual(rows[0]["difference"], 50.0)
        self.assertEqual(rows[0]["seed_sd"], 0.0)
        self.assertEqual(rows[0]["requested_draws"], 30)
        method = [r for r in result["seed_summary"] if r["kind"] == "method"]
        self.assertTrue(all(r["difference"] == r["ci_low"] == r["ci_high"] == 0 for r in method))

    def test_scores_are_averaged_not_prediction_ensemble(self):
        # Across seeds, opposite class predictions can average into a different ensemble.
        for seed, prediction in [(0, TRUTH), (1, [1-x for x in TRUTH]), (2, TRUTH)]:
            self.write(self.swaps / "replacement", "unimodal:rna", seed, 0.0,
                       test_prediction=prediction, val_score=0.8)
        result = self.calculate()
        row = next(r for r in result["seed_summary"] if r["kind"] == "representation")
        self.assertAlmostEqual(row["first_score"], 200 / 3)
        self.assertAlmostEqual(row["difference"], 100 / 6)
        self.assertAlmostEqual(row["seed_sd"], np.std([50, -50, 50], ddof=1))

    def test_missing_seed_never_reports_subset_mean(self):
        for path in (self.swaps / "replacement").glob('*__2.json'):
            path.unlink()
        result = self.calculate()
        self.assertEqual({r["seed"] for r in result["per_seed"]}, {0, 1})
        for row in result["seed_summary"]:
            self.assertEqual(row["status"], "incomplete")
            self.assertIsNone(row["difference"])
            self.assertIsNone(row["ci_low"])
            self.assertEqual(row["missing_seeds"], [2])

    def test_missing_native_arrays_do_not_block_unrelated_comparisons(self):
        self.write(self.original, "unimodal:rna", 0, 0.0,
                   test_truth=None, test_prediction=None)
        result = self.calculate()
        self.assertEqual(next(r for r in result["seed_summary"]
                              if r["kind"] == "representation")["status"], "incomplete")
        self.assertTrue(all(r["status"] == "complete" for r in result["seed_summary"]
                            if r["kind"] in {"complementarity", "method"}))

    def test_duplicate_identity_is_not_silently_selected(self):
        path = next(self.original.glob('concat*__0.json'))
        (self.original / "duplicate.json").write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.collect()

    def test_missing_penalty_grid_stops_selection(self):
        (self.original / "mil__0.5__0.json").unlink()
        with self.assertRaisesRegex(ValueError, "Complete original"):
            self.collect()

    def test_reordered_targets_are_reported_not_scored(self):
        self.write(self.swaps / "replacement", "cross", 0, 0.0,
                   test_truth=list(reversed(TRUTH)))
        result = self.calculate()
        self.assertTrue(any("targets differ" in r["reason"] for r in result["issues"]))
        self.assertTrue(all(r["seed"] != 0 for r in result["per_seed"]
                            if r["first"] == "replacement/cross"))

    def test_recorded_row_mismatch_blocks_even_with_identical_targets(self):
        bundle = self.collect()
        entry = bundle["models"]["replacement/cross"][0]
        entry["data"]["identity"] = {"inputs": {"rows": {"sha256": "different"}}}
        result = self.calculate(bundle)
        self.assertTrue(any("recorded rows differ" in x["reason"] for x in result["issues"]))

    def test_repeated_groups_are_resampled_together(self):
        result = self.calculate(groups=["a", "a", "b", "b", "c", "c"])
        self.assertEqual(result["groups"], 3)
        self.assertEqual(result["rows"], 6)

    def test_one_group_cannot_claim_a_resampling_interval(self):
        result = self.calculate(groups=["same"] * 6)
        row = result["seed_summary"][0]
        self.assertIsNotNone(row["difference"])
        self.assertIsNone(row["ci_low"])
        self.assertIn("fewer than two", row["interval_issue"])

    def test_regression_known_rank_difference_and_undefined_draws(self):
        bundle = self.collect(seeds=(0,))
        for name, entries in bundle["models"].items():
            for entry in entries.values():
                entry["data"]["test_truth"] = list(range(6))
                entry["data"]["test_prediction"] = list(range(6)) if name.startswith("replacement/") else list(reversed(range(6)))
        result = self.calculate(bundle, truth=list(range(6)), task="regression", n_classes=None)
        row = next(r for r in result["seed_summary"] if r["kind"] == "representation")
        self.assertAlmostEqual(row["difference"], 2.0)
        self.assertEqual(row["seed_sd"], None)

    def test_invalid_bootstrap_seed_is_rejected(self):
        for seed in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "bootstrap_seed"):
                self.calculate(bootstrap_seed=seed)

    def test_regression_scores_use_loader_precision_when_csv_values_round_to_ties(self):
        bundle = self.collect(seeds=(0,))
        raw_truth = np.array([1.0, 1.0 + 1e-8, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        cast_truth = raw_truth.astype(np.float32)
        first, second = list(range(6)), list(reversed(range(6)))
        for name, entries in bundle["models"].items():
            for entry in entries.values():
                entry["data"]["test_truth"] = cast_truth.tolist()
                entry["data"]["test_prediction"] = first if name.startswith("replacement/") else second
        result = self.calculate(bundle, truth=raw_truth, task="regression", n_classes=None)
        row = next(r for r in result["seed_summary"] if r["kind"] == "representation")
        expected = spearmanr(cast_truth, first).statistic - spearmanr(cast_truth, second).statistic
        wrong = spearmanr(raw_truth, first).statistic - spearmanr(raw_truth, second).statistic
        self.assertAlmostEqual(row["difference"], expected)
        self.assertNotAlmostEqual(row["difference"], wrong)

    def test_fractional_class_labels_are_rejected_before_casting(self):
        with self.assertRaisesRegex(ValueError, "integer class IDs"):
            self.calculate(truth=[0, 0.5, 0, 1, 0, 1])

    def test_immutable_analysis_reuse_skips_calculation(self):
        bundle = self.collect()
        args = dict(truth=TRUTH, groups=self.groups, task="classification",
                    context=self.context, output_dir=self.root / "analyses", draws=20,
                    n_classes=2)
        saved, path, computed = swap_reporting.report(bundle, **args)
        before = path.read_bytes()
        self.assertTrue(computed)
        with patch.object(swap_reporting, "calculate", side_effect=AssertionError("recalculated")):
            reused, same, computed = swap_reporting.report(bundle, **args)
        self.assertFalse(computed)
        self.assertEqual(path, same)
        self.assertEqual(saved, reused)
        self.assertEqual(before, path.read_bytes())

    def test_modified_saved_report_is_preserved_and_rejected(self):
        bundle = self.collect()
        args = dict(truth=TRUTH, groups=self.groups, task="classification",
                    context=self.context, output_dir=self.root / "analyses", draws=20)
        saved, path, _ = swap_reporting.report(bundle, **args)
        saved["analysis"]["rows"] = 10
        path.write_text(json.dumps(saved), encoding="utf8")
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "preserved"):
            swap_reporting.report(bundle, **args)
        self.assertEqual(before, path.read_bytes())

    def test_changed_input_after_collection_is_rejected_before_calculation(self):
        bundle = self.collect()
        path = Path(next(iter(bundle["sources"])))
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "changed during reporting"):
            swap_reporting.report(bundle, truth=TRUTH, groups=self.groups, task="classification",
                                  context=self.context, output_dir=self.root / "analyses")
        self.assertFalse((self.root / "analyses").exists())

    def test_notebook_switch_defaults_off_and_stops_training_combination_in_setup(self):
        notebook = json.loads((ROOT / "Code/stage4/encoder_swaps.ipynb").read_text(encoding="utf8"))
        cells = {c.get("id"): "".join(c["source"]) for c in notebook["cells"]}
        modes = cells["swaps-run-mode"]
        state = {"RESULTS_ROOT": self.root, "SAVED_REPORT_FILES": {},
                 "blf": SimpleNamespace(ENCODER_OF_MODALITY=ORIGINAL),
                 "training_settings_for_seed": lambda seed: {**RECIPE, "seed": seed},
                 "RESULT_PATHS": SimpleNamespace(fixed_historical_selection=False,
                                                 selection_snapshot=None,
                                                 saved_report_dirs=(self.root / "reports",))}
        exec(modes, state)
        exec(cells["swaps-settings"], state)
        state["BENCHMARKS"] = ["fixture"]
        self.assertTrue(state["READ_SAVED_RESULTS"])
        self.assertFalse(state["RUN_SAVED_COMPARISONS"])
        self.assertFalse(state["RUN_TRAINING"])
        # Defining the helper must not require datasets or start report production.
        exec(cells["swaps-paired-report-def"], state)
        state["build_or_reuse_report"] = Mock(
            side_effect=AssertionError("Disabled reporting invoked its producer"))
        with redirect_stdout(io.StringIO()), patch.object(
                swap_reporting, "read_existing_report", return_value=(None, None)) as read_saved:
            exec(cells["swaps-paired-report-run"], state)
        read_saved.assert_called_once()
        self.assertEqual(state["SAVED_COMPARISON_REPORTS"], {})
        state["build_or_reuse_report"].assert_not_called()
        invalid = modes.replace("READ_SAVED_RESULTS = True", "READ_SAVED_RESULTS = False")
        invalid = invalid.replace("RUN_SAVED_COMPARISONS = False", "RUN_SAVED_COMPARISONS = True")
        with self.assertRaisesRegex(ValueError, "training and extraction"):
            exec(invalid, {})
        # The caller also guards against a mode changed after Setup was run.
        state.update(RUN_SAVED_COMPARISONS=True, READ_SAVED_RESULTS=False)
        with self.assertRaisesRegex(ValueError, "requires READ_SAVED_RESULTS"):
            exec(cells["swaps-paired-report-run"], state)
        state["build_or_reuse_report"].assert_not_called()

    def test_enabled_notebook_report_uses_synthetic_saved_results_only(self):
        notebook = json.loads((ROOT / "Code/stage4/encoder_swaps.ipynb").read_text(encoding="utf8"))
        cells = {c.get("id"): "".join(c["source"]) for c in notebook["cells"]}
        def forbidden(*args, **kwargs):
            raise AssertionError("Reporting attempted training or extraction")
        state = dict(
            EXPERIMENT="encoder_swaps", RUN_SAVED_COMPARISONS=True, READ_SAVED_RESULTS=True, BENCHMARKS=["fixture"],
            datasets=SimpleNamespace(blf_benchmark_rows=lambda key: self.frame,
                                     DATASETS={"fixture": SimpleNamespace(
                                         task="classification", label_column="Value", split_column="Split")}),
            np=np, pd=pd, display=lambda obj: None,
            training_settings_for_seed=lambda seed: {**RECIPE, "seed": seed},
            ORIGINAL_RESULTS={"fixture": [self.original]}, ORIGINAL=ORIGINAL,
            SWAPS=[("rna", "replacement")],
            tokens=SimpleNamespace(grid_resolution=lambda e: "codon", extract=forbidden),
            train=SimpleNamespace(run=forbidden, fit=forbidden),
            RESULTS_ROOT=self.root, COMPARISON_SEEDS=(0, 1, 2),
            RESULT_PATHS=SimpleNamespace(fixed_historical_selection=False, selection_snapshot=None),
            COMPARISON_DIR=self.root / "reports", COMPARISON_DRAWS=10,
            COMPARISON_BOOTSTRAP_SEED=0, CODE_DIR=self.root,
        )
        # The notebook derives its benchmark directory; use a fixture mapping only.
        original_collect = swap_reporting.collect
        def collect_fixture(**kwargs):
            kwargs["swap_root"] = self.swaps
            return original_collect(**kwargs)
        with redirect_stdout(io.StringIO()), patch.object(swap_reporting, "collect", collect_fixture):
            exec(cells["swaps-paired-report-def"], state)
            exec(cells["swaps-paired-report-run"], state)
        self.assertEqual(len(list((self.root / "reports").glob("*.json"))), 1)
        self.assertIn("fixture", state["SAVED_COMPARISON_REPORTS"])

    def test_paired_lookup_shows_summary_seed_and_missing_pairs_from_saved_report(self):
        notebook = json.loads((ROOT / "Code/stage4/encoder_swaps.ipynb").read_text(encoding="utf8"))
        lookup = next("".join(cell["source"]) for cell in notebook["cells"]
                      if cell["id"] == "swaps-paired-lookup")
        benchmark = "fungal_expression"
        concat = dict(encoder="mrnafm", comparison="concat vs validation-selected single",
                      first="mrnafm/concat", second="mrnafm/unimodal:rna",
                      first_score=0.65, second_score=0.60,
                      difference=0.05, ci_low=0.01, ci_high=0.09, seed_sd=0.02,
                      missing_seeds=[])
        cross = dict(concat, comparison="cross vs concat", first="mrnafm/cross",
                     second="mrnafm/concat", first_score=None, second_score=None,
                     difference=None, ci_low=None, ci_high=None, seed_sd=None, missing_seeds=[1])
        reference_concat = dict(concat, comparison="concat vs original concat", second="original/concat")
        reference_native = dict(concat, comparison="replacement single vs original single",
                                first="mrnafm/unimodal:rna", second="original/unimodal:rna")
        retained_single = dict(concat, comparison="mil vs validation-selected single", first="mrnafm/mil",
                               second="mrnafm/unimodal:prot")
        report = {
            "identity": {"seeds": [0, 1, 2]},
            "analysis": {
                "units": "Spearman",
                "seed_summary": [concat, cross, reference_concat, reference_native, retained_single,
                                 dict(concat, encoder="rinalmo", first="rinalmo/concat",
                                      second="rinalmo/unimodal:rna")],
                "per_seed": [dict(concat, seed=1, first_score=0.68, difference=0.08,
                                  ci_low=0.02, ci_high=0.14)],
            },
        }
        before = deepcopy(report)
        names = {"mrnafm": "mRNA-FM", "rnafm": "RNA-FM", "esm2_8m": "ESM-2 8M"}
        rendered_lookup = []
        state = dict(READ_SAVED_RESULTS=True, EXPERIMENT="encoder_swaps", pd=pd,
                     display=Mock(side_effect=lambda table: rendered_lookup.append(table._repr_html_())),
                     SAVED_COMPARISON_REPORTS={benchmark: report},
                     SWAPS=[("rna", "mrnafm")],
                     ORIGINAL={"dna": "ntv2_100m", "rna": "rnafm", "prot": "esm2_8m"},
                     encoder_display_name=names.__getitem__,
                     biolangfusion_encoder_names=lambda: "NT v2 100M multi-species, RNA-FM, and ESM-2 8M")
        with pd.option_context("display.max_colwidth", 50), redirect_stdout(io.StringIO()):
            exec(lookup, state)
            self.assertEqual(pd.get_option("display.max_colwidth"), 50)
        state["display"].assert_called_once()
        shown = state["display"].call_args.args[0]
        concat_key = ("mRNA-FM", "Concatenation vs validation-selected single")
        cross_key = ("mRNA-FM", "Cross-attention vs same-input concatenation")
        reference_concat_key = ("mRNA-FM", "Concatenation vs BioLangFusion reference")
        reference_native_key = ("mRNA-FM", "Native single vs encoder being replaced")
        retained_single_key = ("mRNA-FM", "MIL gated vs validation-selected single")
        self.assertEqual(shown.index.tolist(), [
            concat_key, cross_key, reference_concat_key, reference_native_key, retained_single_key,
        ])
        self.assertEqual(shown.loc[concat_key, "Test score difference"], 0.05)
        self.assertEqual(shown.loc[concat_key, "SD of differences across training seeds"], 0.02)
        self.assertEqual(shown.loc[concat_key, "Reference"], "mRNA-FM native single")
        self.assertEqual(shown.loc[reference_concat_key, "Reference"],
                         "Concatenation with NT v2 100M multi-species, RNA-FM, and ESM-2 8M")
        self.assertIn("Concatenation with NT v2 100M multi-species, RNA-FM, and ESM-2 8M",
                      rendered_lookup[0])
        self.assertEqual(shown.loc[reference_native_key, "Reference"], "RNA-FM native single")
        self.assertEqual(shown.loc[retained_single_key, "Reference"], "ESM-2 8M native single")
        self.assertIsNone(state["lookup_comparison"])

        for option, expected_key in (
            ("Concatenation vs BioLangFusion reference", reference_concat_key),
            ("concat vs original concat", reference_concat_key),
            ("replacement vs original (native singles)", reference_native_key),
            ("Cross-attention vs concatenation with the same encoders", cross_key),
            ("Cross-attention vs same-input concatenation", cross_key),
            ("cross vs concat", cross_key),
        ):
            with self.subTest(option=option):
                state["display"].reset_mock()
                with redirect_stdout(io.StringIO()):
                    exec(lookup.replace("lookup_comparison = None", f"lookup_comparison = {option!r}", 1), state)
                state["display"].assert_called_once()
                filtered = state["display"].call_args.args[0]
                self.assertEqual(filtered.index.tolist(), [expected_key])

        state["display"].reset_mock()
        message = io.StringIO()
        with redirect_stdout(message):
            exec(lookup.replace("lookup_seed = None", "lookup_seed = 1", 1), state)
        state["display"].assert_called_once()
        shown = state["display"].call_args.args[0]
        self.assertIn("Training seed 1", message.getvalue())
        self.assertEqual(shown.loc[concat_key, "Test score difference"], 0.08)
        self.assertEqual(shown.loc[concat_key, "95% paired lower"], 0.02)
        self.assertTrue(pd.isna(shown.loc[cross_key, "Test score difference"]))
        self.assertEqual(shown.loc[cross_key, "missing seeds"], [1])
        self.assertNotIn("SD of differences across training seeds", shown)

        state["display"].reset_mock()
        message = io.StringIO()
        with redirect_stdout(message):
            exec(lookup.replace("lookup_seed = None", "lookup_seed = 99", 1), state)
        state["display"].assert_not_called()
        self.assertIn("Choose a training seed from", message.getvalue())
        self.assertEqual(report, before)

    def test_notebook_report_helper_preserves_inputs_and_analysis_settings(self):
        notebook = json.loads((ROOT / "Code/stage4/encoder_swaps.ipynb").read_text(encoding="utf8"))
        source = next("".join(cell["source"]) for cell in notebook["cells"]
                      if cell.get("id") == "swaps-paired-report-def")
        # Interleaved partitions and non-default indices expose row-order mistakes.
        # A class present only in training still contributes to the output width.
        frame = pd.DataFrame({
            "sequence": ["train-row", "test-second", "val-row", "test-first"],
            "Value": [2, 1, 0, 0],
            "Split": ["train", "test", "val", "test"],
        }, index=[7, 3, 11, 2])

        for task, expected_classes in (("classification", 3), ("regression", None)):
            with self.subTest(task=task):
                context, inventory = {"context": "fixture"}, {"inventory": "fixture"}
                report_result = ({"analysis": "fixture"}, self.root / "report.json", False)
                reporting = SimpleNamespace(
                    benchmark_context=Mock(return_value=context),
                    collect=Mock(return_value=inventory),
                    report=Mock(return_value=report_result),
                )
                load_rows = Mock(return_value=frame)
                recipe = {**RECIPE, "seed": 0}
                state = dict(
                    np=np,
                    datasets=SimpleNamespace(
                        blf_benchmark_rows=load_rows,
                        DATASETS={"fixture": SimpleNamespace(
                            task=task, label_column="Value", split_column="Split")},
                    ),
                    SEED=2, training_settings_for_seed=Mock(return_value=recipe),
                    ORIGINAL_RESULTS={"fixture": [self.original]}, ORIGINAL=ORIGINAL,
                    SWAPS=[("rna", "codon-fixture"), ("dna", "base-fixture")],
                    tokens=SimpleNamespace(grid_resolution=lambda encoder: (
                        "codon" if encoder == "codon-fixture" else "nucleotide")),
                    RESULTS_ROOT=self.root / "fits", COMPARISON_SEEDS=(2, 1),
                    RESULT_PATHS=SimpleNamespace(fixed_historical_selection=False, selection_snapshot=None),
                    COMPARISON_DIR=self.root / "reports", COMPARISON_DRAWS=17,
                    COMPARISON_BOOTSTRAP_SEED=11, CODE_DIR=self.root / "Code",
                )
                exec(source, state)
                load_rows.assert_not_called()
                reporting.report.assert_not_called()

                result = state["build_or_reuse_report"]("fixture", reporting)

                self.assertEqual(result, report_result)
                load_rows.assert_called_once_with("fixture")
                state["training_settings_for_seed"].assert_called_once_with(0)
                reporting.benchmark_context.assert_called_once_with(
                    frame, task=task, label_column="Value", split_column="Split")
                reporting.collect.assert_called_once_with(
                    benchmark="fixture", config=recipe,
                    original_folders=[self.original], original_encoders=ORIGINAL,
                    swaps=[("rna", "codon-fixture", False), ("dna", "base-fixture", True)],
                    swap_root=self.root / "fits" / "fixture", seeds=(2, 1),
                    selection_original_folders=None, selection_swap_root=None, selection_snapshot=None,
                )
                reporting.report.assert_called_once()
                args, kwargs = reporting.report.call_args
                self.assertEqual(args, (inventory,))
                np.testing.assert_array_equal(kwargs["truth"], [1, 0])
                np.testing.assert_array_equal(kwargs["groups"], ["test-second", "test-first"])
                self.assertEqual(
                    {key: value for key, value in kwargs.items() if key not in {"truth", "groups"}},
                    dict(task=task, context=context, output_dir=self.root / "reports",
                         draws=17, bootstrap_seed=11, n_classes=expected_classes,
                         repository=self.root),
                )


if __name__ == "__main__":
    unittest.main()
