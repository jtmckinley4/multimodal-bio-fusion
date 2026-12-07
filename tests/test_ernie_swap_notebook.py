"""Isolated notebook branches with invented paths/records; no research execution."""

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))
from shared_code.fusion.result_sets import resolve_ernie_extension
from shared_code.fusion import ecoli_mrnafm_report, run_identity, swap_results, train

ORIGINAL = dict(dna="ntv2_100m", rna="rnafm", prot="esm2_8m")
SWAPS = [("rna", "rnaernie"), ("rna", "ernierna")]
BENCHMARK = "ecoli_proteins"
TEST_HEADS = ("mil", "concat")


def forbidden(*args, **kwargs):
    raise AssertionError("Synthetic branch reached a forbidden producer")


class FocusedNotebookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        notebook = json.loads((ROOT / "Code/stage4/encoder_swaps.ipynb").read_text(encoding="utf-8"))
        self.cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        self.env = dict(
            EXPERIMENT="ecoli_ernie", READ_SAVED_RESULTS=False, RUN_TRAINING=False,
            FOCUSED_RNA_EXPERIMENTS=("ecoli_ernie", "ecoli_nucleicbert", "rna_encoder_swaps"),
            RUN_ERNIE_RNA_SINGLES=False,
            ERNIE_ENCODERS=("rnaernie", "ernierna"),
            CACHE_REUSE_ONLY=False, CACHE_ROOT=self.root / "old", NEW_CACHE_ROOT=self.root / "new",
            REFERENCE_SWAP_ROOT=self.root / "old_results", RESULTS_ROOT=self.root / "extension",
            NUCLEICBERT_FIT_ROOT=self.root / "nucleicbert",
            ORIGINAL=ORIGINAL, SWAPS=SWAPS, BENCHMARKS=(BENCHMARK,),
            SEED=0, CHUNK_SIZE=256, DTYPE=np.float16, DEVICE="cpu", pd=pd, np=np,
            json=json, time=time, display=lambda value: None,
            tokens=SimpleNamespace(DEFAULT_CHUNK=256, extract=forbidden, inspect_cache=forbidden,
                                   CacheVerification=lambda: object(), CacheRecoveryRequired=RuntimeError,
                                   inputs_for_rows=lambda encoder, rows: rows),
            ENCODERS={key: SimpleNamespace(label=key) for key in (*ORIGINAL.values(), "rinalmo", "rnaernie", "ernierna")},
            datasets=SimpleNamespace(blf_benchmark_rows=lambda key: pd.DataFrame({"sequence": ["ATG"]})),
        )
        self.execute("swaps-selection")

    def execute(self, cell_id, **overrides):
        source = self.cells[cell_id]
        if overrides:
            source = ast.parse(source)
            assignments = {
                target.id: node for node in source.body if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Name)
            }
            for name, value in overrides.items():
                assignment = assignments[name]
                assignment.value = ast.copy_location(ast.Constant(value), assignment.value)
        output = io.StringIO()
        with redirect_stdout(output):
            exec(compile(source, cell_id, "exec"), self.env)
        return output.getvalue()

    @staticmethod
    def training_settings(seed):
        return vars(train.TrainConfig(tconv="equation", seed=seed))

    def write_ecoli_fit(self, root, key, seed, variant, *, rna_inputs="matched",
                        dna="matched", row_hash="a" * 64, score=None):
        native = variant == "unimodal:rna"
        rna_only_identity = native and key != "rinalmo"
        config = {**self.training_settings(seed), "entropy_lambda": 0.01 if variant == "mil" else 0.0}
        labels = np.array([1, 0, 1, 0], dtype=np.int64)
        partitions = {"train": [0], "val": [1], "test": [2, 3]}
        encoder = self.env["ENCODERS"][key]
        rna = {"checkpoint": getattr(encoder, "checkpoint", key),
               "revision": getattr(encoder, "revision", "fixture"),
               "encoder": key, "input_sha256": rna_inputs}
        inputs = {
            "encoders": {"rna": key} if rna_only_identity else {**ORIGINAL, "rna": key},
            "rows": {"columns": ["sequence", "length"], "count": 4, "sha256": row_hash},
            "targets": {**run_identity.array_record(labels), "columns": ["Value"],
                        "transform": "as_supplied", "task": "classification"},
            "splits": {name: run_identity.array_record(rows, np.int64)
                       for name, rows in partitions.items()},
            "split_targets": {name: run_identity.array_record(labels[rows])
                              for name, rows in partitions.items()},
            "caches": {"rna": rna} if rna_only_identity else {
                "rna": rna, "dna": {"input_sha256": dna}, "prot": {"input_sha256": "matched"},
            },
        }
        identity = run_identity.make_identity(
            benchmark=BENCHMARK, variant=variant, config=config, inputs=inputs,
            model={"contract": "fixture", "n_outputs": 2},
            loader=run_identity.blf_loader_spec(config, tuple(inputs["encoders"])),
        )
        record = dict(
            identity=identity, benchmark=BENCHMARK, variant=variant, config=config,
            epochs=1, best_epoch=0, seconds=1.0, val_score=0.5, test_truth=[1, 0],
            test_prediction=[0, 0] if native else [1, 0],
            test_score=score if score is not None else (0.5 if native else 1.0),
        )
        result = root / BENCHMARK / key / f"{variant.replace(':', '-')}-{seed}.json"
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(json.dumps(record), encoding="utf-8")

    def setup_ecoli_readout(self):
        followup = self.root / "ernie/outputs/ecoli_ernie/phaseB"
        singles = followup.parent.parent / "ecoli_ernie_singles" / "phaseB"
        self.env.update(READ_SAVED_RESULTS=True, RESULTS_ROOT=followup,
                        swap_results=swap_results, run_identity=run_identity,
                        selected_mil_penalty=lambda benchmark: 0.01,
                        training_settings_for_seed=self.training_settings)
        self.execute("swaps-ecoli-followup-defs")
        return followup, singles

    def show_ecoli_readout(self):
        from matplotlib import pyplot as plt
        from shared_code.fusion import swap_figures

        displayed = []
        self.env.update(display=displayed.append, plt=plt, swap_figures=swap_figures)
        with (patch.object(swap_figures, "plot_ecoli_paired_accuracy") as plot,
              patch.object(plt, "show"), patch.object(plt, "close")):
            status = self.execute("swaps-ernie-table")
        raw, = displayed
        plotted = plot.call_args.args[0] if plot.called else None
        return status, raw, plotted

    def test_extension_settings_keep_budget_and_request_only_two_encoders(self):
        self.env.update(blf=SimpleNamespace(ENCODER_OF_MODALITY=ORIGINAL), CODE_DIR=self.root / "Code")
        main = self.root / "four-benchmark return"
        followup = self.root / "E. coli follow-up return"
        self.execute("swaps-run-mode")
        self.execute("swaps-settings", EXPERIMENT="ecoli_ernie")
        self.execute("swaps-locations", FOUR_BENCHMARK_WORKSPACE=str(main), ECOLI_FOLLOWUP_WORKSPACE=str(followup))
        self.assertEqual(self.env["SWAPS"], SWAPS)
        self.assertEqual(self.env["BENCHMARKS"], (BENCHMARK,))
        self.assertEqual(self.env["RESULT_PATHS"].name, "newton_ecoli_ernie")
        self.assertEqual(self.env["RESULTS_ROOT"], followup / "outputs/ecoli_ernie/phaseB")
        self.assertEqual(self.env["REFERENCE_SWAP_ROOT"], main / "outputs/phaseB")
        self.assertEqual((self.env["MAX_EPOCHS"], self.env["BATCH_SIZE"], self.env["CHANNELS"]), (500, 32, 100))
        self.assertTrue(self.env["CACHE_REUSE_ONLY"])
        self.assertFalse(self.env["RUN_SAVED_COMPARISONS"])

    def test_legacy_full_scope_keeps_the_regular_swap_panel(self):
        self.env.update(blf=SimpleNamespace(ENCODER_OF_MODALITY=ORIGINAL), CODE_DIR=self.root / "Code")
        self.execute("swaps-run-mode")
        self.execute("swaps-settings", EXPERIMENT="full")
        self.execute("swaps-locations")
        self.assertEqual(self.env["RESULT_PATHS"].name, "newton_h100_seeds012")
        self.assertEqual(len(self.env["BENCHMARKS"]), 4)
        self.assertEqual(len(self.env["SWAPS"]), 8)
        self.assertFalse(self.env["CACHE_REUSE_ONLY"])

    def test_cache_routing_does_not_request_original_rna(self):
        self.assertEqual(list(self.env["INVENTORY_ENCODERS"]),
                         ["ntv2_100m", "esm2_8m", "rnaernie", "ernierna"])
        for key in ("ntv2_100m", "esm2_8m"):
            self.assertEqual(self.env["cache_directory"](BENCHMARK, key), self.root / "old" / BENCHMARK / key)
            self.assertTrue(self.env["cache_is_read_only"](key))
        for key in ("rnaernie", "ernierna"):
            self.assertEqual(self.env["cache_directory"](BENCHMARK, key), self.root / "new" / BENCHMARK / key)
            self.assertFalse(self.env["cache_is_read_only"](key))

    def test_missing_original_cache_blocks_even_in_extraction_mode(self):
        self.env["PENDING_CACHE_KEYS"] = [(BENCHMARK, "ntv2_100m")]
        self.env["tokens"].inspect_cache = lambda *a, **kw: SimpleNamespace(
            ready=True, missing_shards=[0], restore_metadata=False, reusable_shards=[],
            status="missing", provenance="missing", issues=[], summary="missing original",
        )
        with self.assertRaisesRegex(RuntimeError, "missing original"):
            self.execute("swaps-cache-preflight")

    def test_extraction_visits_only_new_caches(self):
        encoder_order = ("ernierna", "ntv2_100m", "rnaernie", "esm2_8m")
        self.env.update(PENDING_CACHE_KEYS=[(BENCHMARK, key) for key in encoder_order],
                        BENCHMARK_ROWS={BENCHMARK: pd.DataFrame({"sequence": ["ATG"]})},
                        RECOVERY_RECORDS={}, CACHE_VERIFICATION=object())
        calls, closed = [], []

        class Cache:
            width = 768
            meta = dict(total_tokens=3, bytes=4608)

            def __len__(self):
                return 1

            def close(self):
                closed.append(self)

        def extract(encoder, texts, directory, device, **kwargs):
            calls.append((encoder.label, directory))
            return Cache(), True

        self.env["tokens"].extract = extract
        self.execute("c397d229")
        self.assertEqual([key for key, _ in calls], ["ernierna", "rnaernie"])
        self.assertTrue(all(path.is_relative_to(self.root / "new") for _, path in calls))
        self.assertEqual(len(closed), 2)

    def test_extract_only_never_reaches_fit_planner_or_training(self):
        self.env.update(execution_plan=forbidden, run_pending_group=forbidden)
        self.execute("fc1f77cc")

    def test_gated_for_both_encoders_precedes_concat(self):
        runs = [SimpleNamespace(role="replacement", encoder_key=key, variant=head)
                for key in ("rnaernie", "ernierna") for head in ("mil", "concat")]
        plan = SimpleNamespace(runs=runs, require_ready=lambda: runs)
        calls = []
        self.env.update(RUN_TRAINING=True, execution_plan=lambda key: plan,
                        run_pending_group=lambda b, key, selected: calls.extend((r.encoder_key, r.variant) for r in selected))
        self.execute("fc1f77cc")
        self.assertEqual(calls, [("rnaernie", "mil"), ("ernierna", "mil"),
                                 ("rnaernie", "concat"), ("ernierna", "concat")])

    def test_rna_only_train_dispatch_never_requests_completed_fusion_heads(self):
        self.env["RUN_ERNIE_RNA_SINGLES"] = True
        self.execute("swaps-selection")
        self.assertEqual(self.env["INVENTORY_ENCODERS"], ["rnaernie", "ernierna"])
        runs = [SimpleNamespace(role="replacement", encoder_key=key, variant=head)
                for key in ("rnaernie", "ernierna") for head in ("mil", "concat", "unimodal:rna")]
        plan = SimpleNamespace(runs=runs, require_ready=lambda: runs)
        calls = []
        self.env.update(RUN_TRAINING=True, execution_plan=lambda key: plan,
                        run_pending_group=lambda b, key, selected: calls.extend((r.encoder_key, r.variant) for r in selected))
        self.execute("fc1f77cc")
        self.assertEqual(calls, [("rnaernie", "unimodal:rna"), ("ernierna", "unimodal:rna")])

    def test_nucleicbert_stages_share_cache_and_select_only_their_fits(self):
        encoder = "nucleicbert"
        self.env.update(
            EXPERIMENT="ecoli_nucleicbert",
            SWAPS=[("rna", encoder)],
            FOCUSED_FIT_VARIANTS=("mil",),
        )
        self.execute("swaps-selection")
        self.assertEqual(self.env["requested_variants"]("rna", encoder), ("mil",))
        self.assertEqual(self.env["cache_directory"](BENCHMARK, encoder),
                         self.root / "new" / BENCHMARK / encoder)
        self.assertFalse(self.env["cache_is_read_only"](encoder))
        self.assertTrue(self.env["cache_is_read_only"](ORIGINAL["dna"]))

        def settings(seed):
            return vars(train.TrainConfig(tconv="equation", seed=seed))

        records_dir = self.env["RESULTS_ROOT"] / BENCHMARK / encoder
        records_dir.mkdir(parents=True)
        for variant, encoders in (
            ("mil", {**ORIGINAL, "rna": encoder}),
            ("concat", {**ORIGINAL, "rna": encoder}),
            ("unimodal:rna", {"rna": encoder}),
        ):
            record = {
                "benchmark": BENCHMARK, "variant": variant,
                "config": {**settings(0), "entropy_lambda": 0.01 if variant == "mil" else 0.0},
                "identity": {"inputs": {"encoders": encoders}},
                "epochs": 1, "best_epoch": 0, "seconds": 1,
                "val_score": 0.5, "test_score": 0.5,
            }
            (records_dir / (variant.replace(":", "-") + ".json")).write_text(json.dumps(record))

        self.env.update(training_settings_for_seed=settings, swap_results=swap_results)
        self.execute("swaps-replacement-reader")
        select = self.env["select_replacement_fit_records"]
        gated = select(BENCHMARK, "rna", encoder, 0, 0.01)
        self.assertEqual([fit["data"]["variant"] for fit in gated.require_unique()], ["mil"])
        self.assertEqual(gated.issues, [])

        self.env["FOCUSED_FIT_VARIANTS"] = ("concat", "unimodal:rna")
        remaining = select(BENCHMARK, "rna", encoder, 0, 0.01)
        self.assertEqual([fit["data"]["variant"] for fit in remaining.require_unique()],
                         ["concat", "unimodal:rna"])
        self.assertEqual(remaining.issues, [])

        runs = [SimpleNamespace(role="replacement", encoder_key=encoder, variant=variant)
                for variant in ("unimodal:rna", "mil", "concat")]
        plan = SimpleNamespace(runs=runs, require_ready=lambda: runs)
        calls = []
        self.env.update(RUN_TRAINING=True, execution_plan=lambda key: plan,
                        run_pending_group=lambda b, key, selected: calls.extend(r.variant for r in selected))
        self.execute("fc1f77cc")
        self.assertEqual(calls, ["concat", "unimodal:rna"])

    def test_rna_only_accuracy_requires_matched_pairs_and_complete_mean(self):
        fusion_root, singles_root = self.setup_ecoli_readout()
        self.write_ecoli_fit(self.env["REFERENCE_SWAP_ROOT"], "rinalmo", 0, "concat")
        for seed in (0, 1, 2):
            for head in TEST_HEADS:
                self.write_ecoli_fit(fusion_root, "rnaernie", seed, head)
        for seed in (0, 2):
            self.write_ecoli_fit(singles_root, "rnaernie", seed, "unimodal:rna")

        native = ("RNAErnie", "Native single")
        gated = ("RNAErnie", "MIL gated")
        concat = ("RNAErnie", "Concatenation")
        plotted_gated = (*gated, "E. coli RNA follow-up")
        plotted_concat = (*concat, "E. coli RNA follow-up")
        status, table, plotted = self.show_ecoli_readout()
        self.assertRegex(status, r"RNAErnie.*seed 1.*Native single")
        self.assertEqual(table.index.names, ["RNA encoder", "Predictor"])
        self.assertEqual(table.loc[native, "Seed 0 (%)"], 50.)
        self.assertTrue(np.isnan(table.loc[native, "Mean (%)"]))
        self.assertEqual(table.loc[gated, "Mean (%)"], 100.)
        self.assertTrue(np.isnan(plotted.loc[plotted_gated, "Seed 1 (%)"]))

        self.write_ecoli_fit(singles_root, "rnaernie", 1, "unimodal:rna")
        self.write_ecoli_fit(fusion_root, "rnaernie", 1, "mil", rna_inputs="different")
        status, table, plotted = self.show_ecoli_readout()
        self.assertIn("RNA cache", status)
        self.assertRegex(status, r"RNAErnie.*seed 1.*MIL gated")
        self.assertEqual(table.loc[native, "Mean (%)"], 50.)
        self.assertEqual(table.loc[gated, "Seed 1 (%)"], 100.)
        self.assertTrue(np.isnan(plotted.loc[plotted_gated, "Seed 1 (%)"]))
        self.assertTrue(np.isnan(plotted.loc[plotted_gated, "Mean (%)"]))
        self.assertEqual(plotted.loc[plotted_concat, "Mean (%)"], 100.)

        self.write_ecoli_fit(fusion_root, "rnaernie", 1, "concat", row_hash="b" * 64)
        status, table, plotted = self.show_ecoli_readout()
        self.assertIn("ordered inputs", status)
        self.assertRegex(status, r"RNAErnie.*seed 1.*Concatenation")
        self.assertTrue(np.isnan(table.loc[concat, "Seed 1 (%)"]))
        self.assertTrue(np.isnan(plotted.loc[plotted_concat, "Seed 1 (%)"]))

    def test_nucleicbert_appears_in_both_displays_only_after_nine_valid_fits(self):
        nucleicbert = self.env["NUCLEICBERT_FIT_ROOT"]
        reference = self.env["REFERENCE_SWAP_ROOT"]
        ernie_fusion, ernie_only = self.setup_ecoli_readout()
        encoder = SimpleNamespace(label="NucleicBERT", checkpoint="fixture.pt", revision="fixture")
        self.env["ENCODERS"]["nucleicbert"] = encoder
        for seed in (0, 1, 2):
            for key in ("rnaernie", "ernierna"):
                for head in TEST_HEADS:
                    self.write_ecoli_fit(ernie_fusion, key, seed, head)
                self.write_ecoli_fit(ernie_only, key, seed, "unimodal:rna")
            for head in TEST_HEADS:
                self.write_ecoli_fit(reference, "rinalmo", seed, head)
                self.write_ecoli_fit(nucleicbert, "nucleicbert", seed, head)
            self.write_ecoli_fit(reference, "rinalmo", seed, "unimodal:rna")
            if seed < 2:
                self.write_ecoli_fit(nucleicbert, "nucleicbert", seed, "unimodal:rna")

        status, raw, plotted = self.show_ecoli_readout()
        self.assertIn("8/9 compatible fit records", status)
        self.assertNotIn("NucleicBERT", raw.index.get_level_values("RNA encoder"))
        self.assertNotIn("NucleicBERT", plotted.index.get_level_values("RNA encoder"))

        self.write_ecoli_fit(nucleicbert, "nucleicbert", 2, "unimodal:rna")
        status, raw, plotted = self.show_ecoli_readout()
        self.assertEqual(status.splitlines()[0],
                         "27/27 RNA encoder swap fits available on E. coli. "
                         "18/18 same-seed comparisons with each encoder's native single verified.")
        self.assertEqual(raw.loc[("NucleicBERT", "Concatenation"), "Mean (%)"], 100)
        self.assertEqual(plotted.loc[("NucleicBERT", "Native single", "E. coli RNA follow-up")].tolist(), [50, 50, 50, 50])
        self.assertEqual(raw.loc[("RiNALMo Mega", "Native single"), "Mean (%)"], 50)
        for head in ("MIL gated", "Concatenation"):
            self.assertEqual(plotted.loc[("RiNALMo Mega", head, "four-benchmark study"), "Mean (%)"], 100)

        self.write_ecoli_fit(nucleicbert, "nucleicbert", 2, "concat", score=0.6)
        status, raw, plotted = self.show_ecoli_readout()
        self.assertIn("Saved test accuracy differs", status)
        self.assertNotIn("NucleicBERT", raw.index.get_level_values("RNA encoder"))
        self.assertNotIn("NucleicBERT", plotted.index.get_level_values("RNA encoder"))
        self.assertEqual(plotted.loc[("RNAErnie", "Concatenation", "E. coli RNA follow-up"), "Mean (%)"], 100)

        self.write_ecoli_fit(nucleicbert, "nucleicbert", 2, "concat", dna="different")
        status, _, _ = self.show_ecoli_readout()
        self.assertIn("DNA or protein cache differs", status)

    def test_single_selection_remains_unavailable(self):
        self.execute("swaps-single-selection")
        self.assertIsNone(self.env["validation_selected_single"]({"unimodal:dna": object()}, benchmark=BENCHMARK))

    def test_focused_writable_display_uses_one_seed_and_leaves_missing_scores_blank(self):
        def reader(folders, **kwargs):
            records = ([{"data": {"variant": "mil", "test_score": 0.6}}]
                       if kwargs["encoders"]["rna"] == "rinalmo" else [])
            return SimpleNamespace(require_unique=lambda: records)

        displayed = []
        self.env.update(swap_results=SimpleNamespace(read_results=reader), display=displayed.append,
                        SEED=2, resolve_ernie_extension=forbidden,
                        selected_mil_penalty=lambda b: 0.01,
                        training_settings_for_seed=lambda seed: {"seed": seed})
        self.execute("swaps-ecoli-followup-defs")
        self.execute("swaps-ernie-table")
        table, = displayed
        self.assertEqual(list(table.columns), ["Seed 2 (%)"])
        self.assertEqual(table.loc[("RiNALMo Mega", "MIL gated"), "Seed 2 (%)"], 60)
        self.assertTrue(pd.isna(table.loc[("RNAErnie", "MIL gated"), "Seed 2 (%)"]))
        self.assertTrue(pd.isna(table.loc[("ERNIE-RNA", "Concatenation"), "Seed 2 (%)"]))

    def test_saved_table_shows_all_three_seeds_without_averaging_partial_rows(self):
        def reader(folders, *, benchmark, config, encoders, mil_lambda, variants):
            encoder, seed = encoders["rna"], config["seed"]
            expected_root = self.env["REFERENCE_SWAP_ROOT"] if encoder == "rinalmo" else self.env["RESULTS_ROOT"]
            if variants == ("unimodal:rna",):
                singles = expected_root if encoder == "rinalmo" else (
                    expected_root.parent.parent / "ecoli_ernie_singles" / "phaseB"
                )
                self.assertEqual(folders, [singles / BENCHMARK / encoder])
                self.assertIsNone(mil_lambda)
                return SimpleNamespace(require_unique=lambda: [])
            self.assertEqual(folders, [expected_root / BENCHMARK / encoder])
            self.assertEqual((benchmark, mil_lambda, variants), (BENCHMARK, 0.01, ("mil", "concat")))
            # One extension's middle concatenation seed is absent. Its gated fit is still complete.
            records = [{"data": {"variant": v, "test_score": (0.6 if v == "mil" else 0.7) + 0.05 * seed}}
                       for v in variants if (encoder, v, seed) != ("ernierna", "concat", 1)]
            return SimpleNamespace(require_unique=lambda: records)

        displayed = []
        self.env.update(READ_SAVED_RESULTS=True, SEED=2, SCALE={BENCHMARK: 100},
                        resolve_ernie_extension=forbidden, benchmark_score_table=forbidden,
                        swap_results=SimpleNamespace(read_results=reader), display=displayed.append,
                        selected_mil_penalty=lambda b: 0.01,
                        training_settings_for_seed=lambda seed: {"seed": seed})
        self.execute("swaps-ecoli-followup-defs")
        self.env.update(ecoli_reference_inputs=lambda record: ({}, {}),
                        verify_ecoli_fit=lambda key, record, inputs, caches: (record["test_score"], {}))
        self.execute("bcddefb4")
        status = self.execute("swaps-ernie-table")
        self.assertIn("NucleicBERT: 0/9 compatible fit records; result folder missing", status)
        table, = displayed
        self.assertEqual(table.shape, (6, 4))
        self.assertEqual(list(table.columns), ["Seed 0 (%)", "Seed 1 (%)", "Seed 2 (%)", "Mean (%)"])
        self.assertEqual(table.loc[("RNAErnie", "MIL gated")].tolist(), [60, 65, 70, 65])
        partial = table.loc[("ERNIE-RNA", "Concatenation")]
        self.assertEqual((partial["Seed 0 (%)"], partial["Seed 2 (%)"]), (70, 80))
        self.assertTrue(partial[["Seed 1 (%)", "Mean (%)"]].isna().all())

    def test_four_benchmark_view_combines_default_or_explicit_returned_workspaces(self):
        code = self.root / "Code"
        default = code / "stage4/results"
        for main, followup in (
            (None, None),
            (self.root / "alternate main", None),
            (None, self.root / "alternate follow-up"),
            (self.root / "alternate main", self.root / "alternate follow-up"),
        ):
            with self.subTest(main=main, followup=followup):
                main_root = (main or default / "newton_h100_seeds012") / "outputs/phaseB"
                followup_root = (followup or default / "newton_ecoli_ernie") / "outputs/ecoli_ernie/phaseB"
                received = set()

                def reader(folders, *, benchmark, config, encoders, mil_lambda, variants):
                    key, seed = encoders["rna"], config["seed"]
                    self.assertEqual(benchmark, BENCHMARK)
                    if variants == ("unimodal:rna",):
                        expected_root = main_root if key == "rinalmo" else followup_root.parent.parent / "ecoli_ernie_singles" / "phaseB"
                        self.assertEqual(folders, [expected_root / benchmark / key])
                        self.assertEqual(encoders, {**ORIGINAL, "rna": key} if key == "rinalmo" else {"rna": key})
                        self.assertIsNone(mil_lambda)
                        received.add((key, seed, variants))
                        return SimpleNamespace(require_unique=lambda: [])
                    expected_root = main_root if key == "rinalmo" else followup_root
                    self.assertEqual(folders, [expected_root / benchmark / key])
                    received.add((key, seed, variants))
                    records = [{"data": {"variant": v, "test_score": 0.625}} for v in variants]
                    return SimpleNamespace(require_unique=lambda: records)

                shown = []
                self.env.update(CODE_DIR=code, blf=SimpleNamespace(ENCODER_OF_MODALITY=ORIGINAL),
                                swap_results=SimpleNamespace(read_results=reader), display=shown.append,
                                selected_mil_penalty=lambda b: 0.01,
                                training_settings_for_seed=lambda seed: {"seed": seed})
                self.execute("swaps-run-mode")
                self.execute("swaps-settings")
                paths = {"FOUR_BENCHMARK_WORKSPACE": main, "ECOLI_FOLLOWUP_WORKSPACE": followup}
                self.execute("swaps-locations", **{key: str(path) for key, path in paths.items() if path is not None})
                self.assertEqual(self.env["EXPERIMENT"], "encoder_swaps")
                self.assertNotIn(("rna", "rnaernie"), self.env["SWAPS"])
                self.execute("swaps-ecoli-followup-defs")
                self.env.update(ecoli_reference_inputs=lambda record: ({}, {}),
                                verify_ecoli_fit=lambda key, record, inputs, caches: (record["test_score"], {}))
                self.execute("swaps-ernie-table")
                table, = shown
                self.assertEqual(table.shape, (6, 4))
                self.assertEqual(received, {
                    (key, seed, variants) for key in ("rinalmo", "rnaernie", "ernierna")
                    for seed in (0, 1, 2) for variants in (TEST_HEADS, ("unimodal:rna",))
                })

    def test_other_full_panel_scopes_do_not_read_the_bundled_extension(self):
        for name, reading, benchmarks in [
            ("historical", True, (BENCHMARK,)),
            ("newton", True, (BENCHMARK,)),
            ("newton_h100_seeds012", False, (BENCHMARK,)),
            ("newton_h100_seeds012", True, ("fungal_expression",)),
        ]:
            with self.subTest(name=name, reading=reading, benchmarks=benchmarks):
                self.env.update(EXPERIMENT="encoder_swaps", READ_SAVED_RESULTS=reading, BENCHMARKS=benchmarks,
                                RESULT_PATHS=SimpleNamespace(name=name), FOUR_BENCHMARK_WORKSPACE=None,
                                ECOLI_FOLLOWUP_WORKSPACE=None,
                                resolve_ernie_extension=forbidden, read_ecoli_followup=forbidden, display=forbidden)
                self.execute("swaps-ernie-table")

    def test_invalid_followup_workspace_reports_unavailable_without_reading_scores(self):
        main = self.root / "main return"
        self.env.update(EXPERIMENT="encoder_swaps", READ_SAVED_RESULTS=True,
                        CODE_DIR=self.root / "Code", RESULT_PATHS=SimpleNamespace(name="newton_h100_seeds012"),
                        FOUR_BENCHMARK_WORKSPACE=main, ECOLI_FOLLOWUP_WORKSPACE=main,
                        resolve_ernie_extension=resolve_ernie_extension,
                        read_ecoli_followup=forbidden, display=forbidden)
        self.assertIn("E. coli RNA swap scores unavailable:", self.execute("swaps-ernie-table"))

    def test_extension_saved_report_branch_does_not_compute(self):
        self.env.update(READ_SAVED_RESULTS=True, RUN_SAVED_COMPARISONS=False, build_or_reuse_report=forbidden)
        self.execute("swaps-paired-report-run")
        self.assertEqual(self.env["SAVED_COMPARISON_REPORTS"], {})

    def test_mrnafm_comparison_displays_report_and_calculates_only_on_request(self):
        from matplotlib import pyplot as plt
        from shared_code.fusion import swap_figures

        followup, _ = self.setup_ecoli_readout()
        self.execute("swaps-run-mode")
        self.assertFalse(self.env["RUN_ECOLI_MRNAFM_COMPARISON"])
        self.env["ENCODERS"]["nucleicbert"] = SimpleNamespace(label="NucleicBERT")
        self.env.update(
            CODE_DIR=self.root / "Code", ecoli_followup_root=followup,
            ecoli_mrnafm_report=ecoli_mrnafm_report, COMPARISON_DRAWS=2000,
            COMPARISON_BOOTSTRAP_SEED=0, swap_figures=swap_figures, plt=plt,
        )
        contrasts = [(encoder, head) for encoder in ("rnaernie", "ernierna", "nucleicbert")
                     for head in TEST_HEADS]
        summary = [
            dict(encoder=encoder, first=f"{encoder}/{head}", second="mrnafm/unimodal:rna",
                 first_score=56.0 + index / 4, second_score=58.25,
                 difference=56.0 + index / 4 - 58.25, ci_low=-3.0, ci_high=0.75,
                 available_seeds=[0, 1, 2], missing_seeds=[], status="complete")
            for index, (encoder, head) in enumerate(contrasts)
        ]
        per_seed = [dict(first=row["first"], seed=seed, difference=row["difference"])
                    for row in summary for seed in (0, 1, 2)]
        report = {"analysis": {"seed_summary": summary, "per_seed": per_seed}}
        path = self.root / "paired-report.json"

        for calculate in (False, True):
            with self.subTest(calculate=calculate):
                displayed = []
                figure = object()
                self.env.update(display=displayed.append, RUN_ECOLI_MRNAFM_COMPARISON=calculate)
                with (patch.object(ecoli_mrnafm_report, "read_report", return_value=(report, path)) as read,
                      patch.object(ecoli_mrnafm_report, "build_report", return_value=(report, path, True)) as build,
                      patch.object(swap_figures, "plot_ecoli_mrnafm_comparison", return_value=figure) as plot,
                      patch.object(plt, "show", side_effect=lambda: displayed.append(figure)),
                      patch.object(plt, "close") as close):
                    output = self.execute("swaps-ecoli-mrnafm-report")
                (build if calculate else read).assert_called_once()
                (read if calculate else build).assert_not_called()
                plot.assert_called_once_with(
                    summary, {"rnaernie": "RNAErnie", "ernierna": "ERNIE-RNA", "nucleicbert": "NucleicBERT"},
                    {"mil": "MIL gated", "concat": "Concatenation"},
                    seed_gaps={(row["first"], row["seed"]): row["difference"] for row in per_seed},
                )
                close.assert_called_once_with(figure)
                shown_figure, table = displayed
                self.assertIs(shown_figure, figure)
                self.assertEqual(table.index.names, ["RNA encoder", "Fusion head"])
                self.assertEqual(table.shape, (6, 4))
                self.assertEqual(list(table.columns), [
                    "Mean test accuracy (%)", "Mean difference vs mRNA-FM (pp)",
                    "95% paired interval (pp)", "Per-seed differences (pp)",
                ])
                self.assertEqual(table["Mean test accuracy (%)"].tolist(), [row["first_score"] for row in summary])
                self.assertIn("mRNA-FM native single: 58.25% mean test accuracy.", output)

        for reading, followup_root in ((False, followup), (True, None)):
            with self.subTest(reading=reading, followup_root=followup_root):
                self.env.update(READ_SAVED_RESULTS=reading, ecoli_followup_root=followup_root,
                                RUN_ECOLI_MRNAFM_COMPARISON=False, display=forbidden)
                with (patch.object(ecoli_mrnafm_report, "read_report", side_effect=forbidden) as read,
                      patch.object(ecoli_mrnafm_report, "build_report", side_effect=forbidden) as build):
                    self.assertEqual(self.execute("swaps-ecoli-mrnafm-report"), "")
                read.assert_not_called()
                build.assert_not_called()

    def test_returned_extension_is_immutable_and_cannot_overlap_old_results(self):
        code = self.root / "Code"
        reference = code / "stage4/results/newton_h100_seeds012"
        resolved = resolve_ernie_extension(code)
        self.assertEqual(resolved.swaps, resolved.root / "outputs/ecoli_ernie/phaseB")
        self.assertEqual(resolved.originals[BENCHMARK], (reference / "outputs/phaseA" / BENCHMARK,))
        with self.assertRaisesRegex(ValueError, "read-only"):
            resolved.require_writable_fits()
        for conflict in (reference, reference / "outputs", reference.parent):
            with self.subTest(conflict=conflict), self.assertRaisesRegex(ValueError, "overlaps"):
                resolve_ernie_extension(code, workspace=conflict)


if __name__ == "__main__":
    unittest.main()
