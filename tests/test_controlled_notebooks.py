"""Source and guarded-fixture checks; neither research notebook is executed."""

import ast
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))
from shared_code import datasets
from shared_code.encoders import ENCODERS
from shared_code.fusion import controlled_experiment as experiment, controlled_models, train


NAMES = ("gate_diagnostics.ipynb", "anchor_cross_attention.ipynb")


def notebook(name):
    document = json.loads((ROOT / "Code/stage4" / name).read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in document["cells"]
             if cell["cell_type"] == "code"}
    return document, cells


class ControlledNotebookTests(unittest.TestCase):
    def fixture(self, name, root):
        _, cells = notebook(name)
        forbidden = Mock(side_effect=AssertionError("No research action in a reading fixture"))
        namespace = dict(CODE_DIR=root / "Code", Path=Path, train=train, replace=replace,
                         asdict=asdict, np=np, pd=pd, torch=torch, json=json, hashlib=hashlib,
                         print=Mock(), display=Mock(), experiment=experiment, controlled_models=controlled_models,
                         datasets=SimpleNamespace(DATASETS=datasets.DATASETS), ENCODERS=ENCODERS,
                         study_references=SimpleNamespace(read_reference=Mock(return_value=None),
                             collect_reference_diagnostics=forbidden),
                         study_inputs=SimpleNamespace(open_streams=forbidden),
                         correction_experiment=SimpleNamespace(_publish=forbidden),
                         study_selection=SimpleNamespace(select_anchor=forbidden, read_anchor=forbidden),
                         token_embeddings=SimpleNamespace(CacheVerification=Mock()))
        exec(cells["settings"], namespace)
        return cells, namespace, forbidden

    def test_valid_source_and_single_settings_injection_boundary(self):
        for name in NAMES:
            with self.subTest(name=name):
                document, cells = notebook(name)
                self.assertEqual(len({cell["id"] for cell in document["cells"]}), len(document["cells"]))
                tagged = [cell for cell in document["cells"]
                          if "fusion-study-settings" in cell["metadata"].get("tags", [])]
                self.assertEqual(len(tagged), 1)
                self.assertEqual(tagged[0]["id"], "settings")
                assigned = {target.id for node in ast.walk(ast.parse(cells["settings"]))
                            if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name)}
                self.assertTrue({"DATA_ROOT", "CACHE_ROOT", "REFERENCE_ROOT", "GROUPED_SPLIT_PATH",
                                 "RESULTS_ROOT", "READ_SAVED_RESULTS", "PRODUCER"} <= assigned)
                for cell in document["cells"]:
                    if cell["cell_type"] == "code":
                        compile("".join(cell["source"]), f"{name}:{cell['id']}", "exec")
                        self.assertFalse(any(output["output_type"] == "error" for output in cell["outputs"]),
                                         f"{name}:{cell['id']} contains a saved execution error")

    def test_default_reading_does_not_open_inputs_fit_infer_or_analyze(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                cells, namespace, forbidden = self.fixture(name, Path(folder))
                self.assertIs(namespace["READ_SAVED_RESULTS"], True)
                self.assertIsNone(namespace["BENCHMARK"])
                for switch in ("RUN_TRAINING", "RUN_DIAGNOSTICS", "RUN_ANALYSIS", "RUN_PARAMETER_PREVIEW"):
                    self.assertIs(namespace[switch], False, switch)
                with patch.object(torch.cuda, "is_available", side_effect=AssertionError("No GPU check while reading")):
                    exec(cells["execution-guards"], namespace)
                reference_display = ("saved-reference-choices",) if "saved-reference-choices" in cells else ()
                gate_design_display = ("gate-design-figure",) if "gate-design-figure" in cells else ()
                for identity in ("panel", "configuration-helpers", "parameter-preview", "reference-readers", "selection-helper",
                                 *reference_display, "saved-fit-readers", "training-helper", "diagnostic-helper",
                                 "report-source-helpers", "comparison-helper", "mechanism-contrast-helper", "interval-helper", "gate-summary-helper",
                                 "coverage", "training", "diagnostics", "analysis", "saved-report-plot", *gate_design_display,
                                 "gate-analysis", "saved-gate-plot", "saved-diagnostic-detail"):
                    exec(cells[identity], namespace)
                forbidden.assert_not_called()
                self.assertFalse(list(Path(folder).rglob("*")))

    def test_gate_reader_displays_saved_selections_and_coverage_by_benchmark(self):
        with tempfile.TemporaryDirectory() as folder:
            cells, namespace, forbidden = self.fixture("gate_diagnostics.ipynb", Path(folder))
            exec(cells["execution-guards"], namespace)
            exec(cells["panel"], namespace)
            choices = {
                ("cov_vac_degradation", "original"): "rna",
                ("cov_vac_degradation", "mrnafm"): "prot",
                ("ecoli_proteins", "original"): "prot",
                ("ecoli_proteins", "mrnafm"): "rna",
            }
            for benchmark, bundle in choices:
                path = namespace["RESULTS_ROOT"] / benchmark / bundle / "anchor-selection.json"
                path.parent.mkdir(parents=True)
                path.write_text("{}", encoding="utf-8")
            namespace["selected_anchor"] = Mock(side_effect=lambda benchmark, bundle: {
                "modality": choices[benchmark, bundle], "layout": "native",
            })
            exec(cells["saved-reference-choices"], namespace)
            display = namespace["display"]
            shown = display.call_args.args[0]["Validation-selected single"]
            self.assertEqual(shown.tolist()[:4], [
                "RNA-FM native single", "ESM-2 8M native single", "ESM-2 8M native single", "mRNA-FM native single",
            ])
            # Fungal expression is declared and has no saved selection until its fits return.
            self.assertEqual(len(shown), 6)
            self.assertTrue(shown.iloc[4:].isna().all())
            self.assertEqual(namespace["selected_anchor"].call_count, 4)
            namespace["RUN_DIAGNOSTICS"] = True
            exec(cells["saved-reference-choices"], namespace)
            self.assertEqual(namespace["selected_anchor"].call_count, 4)

            def fit_source(benchmark, bundle, entry, seed):
                missing = (benchmark, bundle, entry["key"], seed) == (
                    "ecoli_proteins", "original", "mil_entropy", 1,
                )
                return (None if missing else SimpleNamespace(test_score=0.5)), None

            namespace["fit_source"] = fit_source
            display.reset_mock()
            exec(cells["coverage"], namespace)
            summary, missing = [call.args[0] for call in display.call_args_list]
            self.assertEqual(summary["New fits"].tolist(), ["42/42", "42/42", "42/42"])
            self.assertEqual(summary["Reused MIL fits"].tolist(), ["6/6", "5/6", "6/6"])
            self.assertEqual(summary["Missing"].tolist(), [0, 1, 0])
            self.assertEqual(missing.iloc[0]["model"], "mil_entropy")
            self.assertEqual(len(namespace["coverage_table"]), 144)
            forbidden.assert_not_called()

    def test_gate_overview_and_lookup_keep_references_and_metric_units_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            cells, namespace, forbidden = self.fixture("gate_diagnostics.ipynb", Path(folder))
            seed_interval = {
                "difference": 0.012, "ci_low": 0.001, "ci_high": 0.025,
                "first_wins": 0.975, "rows": 8, "groups": 4,
            }
            evidence = []
            for benchmark in namespace["BENCHMARKS"]:
                for bundle in namespace["BUNDLES"]:
                    context = {"benchmark": benchmark, "bundle": bundle}
                    evidence.append({**context, **seed_interval, "comparison": "position_sigmoid minus concat"})
                    evidence.append({**context, **seed_interval, "ci_low": 0.0,
                                     "comparison": "position_sigmoid minus selected_single"})
            recorded_selections = [
                {"benchmark": "cov_vac_degradation", "bundle": "original",
                 "seed": 0, "selected single": "unimodal:rna"},
                {"benchmark": "cov_vac_degradation", "bundle": "mrnafm",
                 "seed": 0, "selected single": "unimodal-grid:rna"},
                {"benchmark": "ecoli_proteins", "bundle": "original",
                 "seed": 0, "selected single": "unimodal:prot"},
                {"benchmark": "ecoli_proteins", "bundle": "mrnafm",
                 "seed": 0, "selected single": "unimodal:rna"},
            ]
            selection_sources = {
                "study/cov_vac_degradation/original/anchor-selection.json": "cov-original",
                "study/cov_vac_degradation/mrnafm/anchor-selection.json": "cov-mrnafm",
                "study/ecoli_proteins/original/anchor-selection.json": "ecoli-original",
            }
            namespace.update(report={"paired_intervals": evidence, "per_seed": recorded_selections,
                                     "sources": selection_sources},
                             gate_report=None)
            exec(cells["saved-report-plot"], namespace)
            overview = namespace["display"].call_args.args[0]
            self.assertEqual(len(overview), 6)
            self.assertEqual(overview["Encoder combination"].tolist(), ["RNA-FM", "mRNA-FM"] * 3)
            self.assertEqual(overview["Same-input concatenation"].tolist(),
                             ["1 above zero / 0 include zero / 0 below zero"] * 6)
            self.assertEqual(overview["Validation-selected single"].tolist(),
                             ["0 above zero / 1 include zero / 0 below zero"] * 6)

            detail_source = cells["saved-diagnostic-detail"]
            source = detail_source.replace(
                'lookup_benchmark = "cov_vac_degradation"', 'lookup_benchmark = "ecoli_proteins"', 1,
            )
            exec(source, namespace)
            lookup = namespace["display"].call_args.args[0]
            self.assertEqual(lookup["Reference"].tolist(), ["Same-input concatenation", "ESM-2 8M native single"])
            self.assertEqual(lookup["Units"].tolist(), ["Accuracy difference (percentage points)"] * 2)
            self.assertEqual(lookup["Test score difference"].tolist(), [1.2, 1.2])
            self.assertEqual(lookup["95% paired lower"].tolist(), [0.1, 0.0])
            self.assertEqual(evidence[0]["difference"], 0.012)

            for context, expected in (
                (detail_source, "RNA-FM native single"),
                (detail_source.replace('lookup_bundle = "original"', 'lookup_bundle = "mrnafm"', 1),
                 "mRNA-FM codon-grid single"),
                (source.replace('lookup_bundle = "original"', 'lookup_bundle = "mrnafm"', 1),
                 "Validation-selected single (identity unavailable)"),
            ):
                with self.subTest(reference=expected):
                    exec(context, namespace)
                    lookup = namespace["display"].call_args.args[0]
                    self.assertEqual(lookup["Reference"].tolist(), ["Same-input concatenation", expected])

            conflicting_selection = {**recorded_selections[0], "seed": 1,
                                     "selected single": "unimodal:prot"}
            malformed_selection = {**conflicting_selection, "selected single": ["unimodal:rna"]}
            for extra_selection in (conflicting_selection, malformed_selection):
                with self.subTest(extra_selection=extra_selection):
                    namespace["report"]["per_seed"] = [*recorded_selections, extra_selection]
                    exec(detail_source, namespace)
                    lookup = namespace["display"].call_args.args[0]
                    self.assertEqual(lookup["Reference"].iloc[1], "Validation-selected single (identity unavailable)")
            namespace["report"]["per_seed"] = recorded_selections

            saved_score = {
                "benchmark": "ecoli_proteins", "bundle": "original", "model": "position_sigmoid",
                "mean score": 0.581, "mean minus concat": -0.02,
                "mean minus selected single": 0.012, "seed SD": 0.015,
            }
            namespace["report"]["summary"] = [saved_score]
            exec(source.replace('lookup_view = "paired intervals"', 'lookup_view = "mean scores"', 1), namespace)
            scores = namespace["display"].call_args.args[0].iloc[0]
            self.assertEqual(scores["Mean test accuracy (%)"], 58.1)
            self.assertEqual(scores["Mean minus same-input concatenation (pp)"], -2.0)
            self.assertEqual(scores["Mean minus validation-selected single (pp)"], 1.2)
            self.assertEqual(scores["SD of test scores across training seeds (pp)"], 1.5)
            self.assertEqual(saved_score["mean score"], 0.581)
            forbidden.assert_not_called()

    def test_attention_lookup_preserves_reference_and_metric_units(self):
        with tempfile.TemporaryDirectory() as folder:
            cells, namespace, forbidden = self.fixture("anchor_cross_attention.ipynb", Path(folder))
            exec(cells["panel"], namespace)
            model = "attention_sequence_sigmoid"
            context = {"benchmark": "ecoli_proteins", "bundle": "original"}
            summary = {**context, "model": model, "mean score": 0.581}
            intervals = [
                {**context, "comparison": f"{model} minus {reference}",
                 "difference": 0.012, "ci_low": lower, "ci_high": 0.025,
                 "first_wins": 0.9, "rows": 8, "groups": 4}
                for reference, lower in (("concat", 0.001), ("anchor_concat_control", -0.001))
            ]
            namespace.update(
                report={"summary": [summary], "paired_intervals": intervals,
                        "per_seed": [{**context, "seed": 0, "selected single": "unimodal:prot"}]},
                gate_report=None, paired_figures=Mock(), plt=Mock(),
                ENCODERS={"esm2_8m": SimpleNamespace(label="ESM-2 8M")},
            )
            exec(cells["saved-report-plot"], namespace)
            overview = namespace["display"].call_args.args[0]
            self.assertEqual(overview.index.get_level_values("Metric").tolist(), ["Accuracy (%)"])
            self.assertEqual(overview.index.get_level_values("Validation-selected single").tolist(),
                             ["ESM-2 8M native single"])
            self.assertEqual(overview["Anchor-skip with sequence-level gates"].tolist(), [58.1])
            figure = namespace["paired_figures"].plot_paired_intervals.call_args
            self.assertIn("percentage points", figure.kwargs["xlabel"])

            exec(cells["saved-diagnostic-detail"], namespace)
            lookup = namespace["display"].call_args.args[0]
            self.assertEqual(lookup["Reference"].tolist(), ["Same-input concatenation", "Same-size mixer"])
            self.assertEqual(lookup["Test score difference"].tolist(), [1.2, 1.2])
            self.assertEqual(lookup["95% paired lower"].tolist(), [0.1, -0.1])
            self.assertEqual(lookup["Test-sequence groups"].tolist(), [4, 4])
            self.assertEqual(summary["mean score"], 0.581)
            self.assertEqual(intervals[0]["difference"], 0.012)
            forbidden.assert_not_called()

    def test_injected_paths_and_seed_survive_until_helpers(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                cells, namespace, _ = self.fixture(name, root)
                paths = {key: root / key for key in
                         ("DATA_ROOT", "CACHE_ROOT", "REFERENCE_ROOT", "GROUPED_SPLIT_PATH", "RESULTS_ROOT")}
                namespace.update(paths, SEED=2, BENCHMARK="cov_vac_degradation", DEVICE="cuda",
                                 READ_SAVED_RESULTS=False, RUN_TRAINING=True, PRODUCER={"synthetic": True})
                with patch.object(torch.cuda, "is_available", return_value=True):
                    exec(cells["execution-guards"], namespace)
                exec(cells["configuration-helpers"], namespace)
                self.assertEqual(namespace["CONFIG"].seed, 2)
                for key, expected in paths.items():
                    self.assertEqual(namespace[key], expected)

    def test_training_requires_explicit_cuda_and_diagnostic_producer(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                cells, namespace, _ = self.fixture(name, Path(folder))
                namespace.update(READ_SAVED_RESULTS=False, RUN_TRAINING=True,
                                 BENCHMARK="cov_vac_degradation", PRODUCER={"synthetic": True})
                with self.assertRaisesRegex(RuntimeError, "CUDA"):
                    exec(cells["execution-guards"], namespace)
                namespace.update(READ_SAVED_RESULTS=True, RUN_TRAINING=False,
                                 RUN_DIAGNOSTICS=True, PRODUCER=None)
                with self.assertRaisesRegex(ValueError, "producer"):
                    exec(cells["execution-guards"], namespace)

    def test_grouped_stability_reads_grouped_references_and_fits_every_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            cells, namespace, _ = self.fixture("gate_diagnostics.ipynb", Path(folder))
            self.assertEqual(namespace["GROUPED_BENCHMARKS"], ("mrna_stability",))
            self.assertNotIn("mrna_stability", namespace["BENCHMARKS"])
            self.assertEqual(namespace["GROUPED_REFERENCE_ROOT"], namespace["GROUPED_SPLIT_PATH"].parent)
            # Unnamed reading stays on the supplied-split panel; stability is chosen by name.
            exec(cells["execution-guards"], namespace)
            self.assertEqual(namespace["ACTIVE_BENCHMARKS"], namespace["BENCHMARKS"])
            namespace["BENCHMARK"] = "mrna_stability"
            exec(cells["execution-guards"], namespace)
            self.assertEqual(namespace["ACTIVE_BENCHMARKS"], ("mrna_stability",))
            namespace["BENCHMARK"] = "mrfp_expression"
            with self.assertRaisesRegex(ValueError, "outside the declared panel"):
                exec(cells["execution-guards"], namespace)
            namespace["BENCHMARK"] = "mrna_stability"
            for identity in ("panel", "configuration-helpers", "reference-readers",
                             "saved-fit-readers", "training-helper", "diagnostic-helper"):
                exec(cells[identity], namespace)
            grouped = Mock(return_value="grouped fit")
            namespace["grouped_references"] = SimpleNamespace(read_reference=grouped)
            supplied = namespace["study_references"].read_reference
            self.assertEqual(namespace["reference"]("mrna_stability", "mrnafm", "concat", 1), "grouped fit")
            self.assertEqual(grouped.call_args.args[:4],
                             (namespace["GROUPED_REFERENCE_ROOT"], "mrnafm", "concat", 1))
            self.assertEqual(grouped.call_args.args[4].entropy_lambda, 0)
            supplied.assert_not_called()
            namespace["reference"]("cov_vac_degradation", "mrnafm", "concat", 1)
            self.assertEqual(supplied.call_args.args[0], namespace["REFERENCE_ROOT"])
            self.assertEqual(grouped.call_count, 1)
            # The grouped MIL is not reused: its entry is a new fit read from the study folder.
            entry = next(item for item in namespace["PANEL"] if item["key"] == "mil_entropy")
            self.assertEqual(namespace["fit_source"]("mrna_stability", "original", entry, 0),
                             (None, namespace["fit_path"]("mrna_stability", "original", "mil_entropy", 0)))
            self.assertEqual(grouped.call_count, 1)

            split_paths = []
            @contextmanager
            def opened(*args, **kwargs):
                split_paths.append(kwargs["stability_split"])
                yield object(), {}, [], {}, {"fixture": True}
            namespace["study_inputs"] = SimpleNamespace(open_streams=opened)
            required = namespace["require_reference"] = Mock(return_value=object())
            namespace["selected_anchor"] = Mock(return_value={"key": "unimodal:prot", "modality": "prot"})
            run_fit, collect = Mock(), Mock()
            namespace["experiment"] = SimpleNamespace(run_fit=run_fit, collect_diagnostics=collect,
                SEQUENCE_VARIANTS=experiment.SEQUENCE_VARIANTS, ATTENTION_VARIANTS=experiment.ATTENTION_VARIANTS)
            namespace["run_context"]("mrna_stability", "original")
            self.assertEqual(split_paths, [namespace["GROUPED_SPLIT_PATH"]])
            self.assertEqual([call.args[2] for call in required.call_args_list], ["concat", "unimodal:prot"])
            self.assertEqual(run_fit.call_count, len(namespace["PANEL"]))
            fitted = [(call.args[1], call.args[2].entropy_lambda) for call in run_fit.call_args_list]
            self.assertEqual(fitted[:2], [("sequence_softmax", 0.01), ("sequence_softmax", 0.0)])
            # Diagnostics come from the study's own fits, never from grouped MIL weights.
            namespace["collect_context_diagnostics"]("mrna_stability", "original", 0)
            collected = [call.args[1] for call in collect.call_args_list]
            self.assertEqual(collected.count("sequence_softmax"), 2)
            self.assertNotIn("position_residual_control", collected)
            namespace["study_references"].collect_reference_diagnostics.assert_not_called()

    def test_training_dispatch_reuses_mil_and_keeps_contexts_explicit(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                cells, namespace, _ = self.fixture(name, Path(folder))
                for identity in ("panel", "configuration-helpers", "training-helper"):
                    exec(cells[identity], namespace)
                closed = []
                @contextmanager
                def opened(*args, **kwargs):
                    try:
                        yield object(), {}, [], {}, {"fixture": True}
                    finally:
                        closed.append(True)
                namespace["study_inputs"] = SimpleNamespace(open_streams=opened)
                namespace["require_reference"] = Mock(return_value=object())
                namespace["selected_anchor"] = Mock(return_value={"key": "unimodal:rna", "modality": "rna"})
                run_fit = Mock()
                namespace["experiment"] = SimpleNamespace(run_fit=run_fit,
                    SEQUENCE_VARIANTS=experiment.SEQUENCE_VARIANTS, ATTENTION_VARIANTS=experiment.ATTENTION_VARIANTS)
                namespace["run_context"]("cov_vac_degradation", "mrnafm")
                self.assertEqual(run_fit.call_count, 7 if name.startswith("gate") else 6)
                self.assertEqual(closed, [True])
                for call in run_fit.call_args_list:
                    variant, config, configured = call.args[1:4]
                    self.assertEqual(config.seed, 0)
                    self.assertEqual(config.entropy_lambda, 0)
                    self.assertEqual(config.tconv, "equation")
                    if variant == "position_residual_control":
                        self.assertEqual(configured["control_bottleneck"], 2)
                        self.assertEqual(configured["control_scale"], .5)
                        self.assertEqual(configured["control_initialization"], "zero_output_random_input")
                    if variant in ("anchor_only", "anchor_concat_control") or variant.startswith("attention_"):
                        self.assertEqual(configured["anchor"], "rna")
                namespace["require_reference"].side_effect = FileNotFoundError("Missing baseline")
                run_fit.reset_mock()
                with self.assertRaises(FileNotFoundError):
                    namespace["run_context"]("cov_vac_degradation", "mrnafm")
                run_fit.assert_not_called()

    def test_selection_reads_seed_zero_even_for_a_different_training_seed(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                cells, namespace, _ = self.fixture(name, Path(folder))
                for identity in ("reference-readers", "selection-helper"):
                    exec(cells[identity], namespace)
                calls = []
                def candidate(benchmark, bundle, model, seed, **kwargs):
                    calls.append((model, seed))
                    return SimpleNamespace(extra_fields={
                        "reference_source": {"path": str(Path(folder) / model.replace(":", "-"))},
                        "identity": {"inputs": {key: {} for key in ("rows", "targets", "splits", "split_targets")}}})
                namespace["require_reference"] = candidate
                selected = Mock(return_value={"modality": "rna"})
                namespace["study_selection"] = SimpleNamespace(select_anchor=selected)
                namespace["SEED"] = 2
                namespace["selected_anchor"]("cov_vac_degradation", "original", write=True)
                self.assertEqual([seed for _, seed in calls], [0, 0, 0, 0])
                self.assertEqual(selected.call_args.kwargs["evidence_root"], namespace["REFERENCE_ROOT"])

    def test_required_control_panel_counts_and_missing_new_fit_block_statistics(self):
        for name, expected_fits, missing_key in (
                # 84 completed on CoV-Vac and E. coli, and 42 declared for fungal expression.
                (NAMES[0], 126, "joint_sequence_sigmoid"),
                (NAMES[1], 72, "anchor_concat_control")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                cells, namespace, _ = self.fixture(name, Path(folder))
                for identity in ("panel", "configuration-helpers", "mechanism-contrast-helper", "interval-helper"):
                    exec(cells[identity], namespace)
                entries = namespace["PANEL"]
                self.assertEqual(sum(not e.get("reference") for e in entries)
                                 * len(namespace["BENCHMARKS"]) * len(namespace["BUNDLES"])
                                 * len(namespace["TRAINING_SEEDS"]), expected_fits)
                analyze = Mock(side_effect=AssertionError("Do not analyze an incomplete panel"))
                namespace.update(
                    ACTIVE_BENCHMARKS=namespace["BENCHMARKS"],
                    study_inputs=SimpleNamespace(benchmark_rows=lambda *a, **k: (None, "Split", [], {}, {})),
                    datasets=SimpleNamespace(DATASETS={b: SimpleNamespace(path="invented.csv", task="regression")
                                                       for b in namespace["BENCHMARKS"]}),
                    source_record=lambda *a: ("dataset/invented.csv", "a" * 64),
                    selected_anchor=lambda *a: {"key": "unimodal:rna"},
                    require_reference=lambda *a: object(),
                    fit_source=lambda b, bundle, entry, seed: (None if entry["key"] == missing_key else object(), None),
                    experiment=SimpleNamespace(paired_intervals=analyze))
                with self.assertRaisesRegex(FileNotFoundError, "entire declared panel"):
                    namespace["comparison_intervals"]()
                analyze.assert_not_called()

    def test_capacity_control_reader_uses_validation_anchor_and_declared_width(self):
        with tempfile.TemporaryDirectory() as folder:
            cells, namespace, _ = self.fixture(NAMES[1], Path(folder))
            for identity in ("panel", "configuration-helpers", "saved-fit-readers"):
                exec(cells[identity], namespace)
            entry = next(e for e in namespace["PANEL"] if e["key"] == "anchor_concat_control")
            path = namespace["fit_path"]("cov_vac_degradation", "original", entry["key"], 2)
            path.parent.mkdir(parents=True)
            path.write_text("synthetic marker")
            namespace["selected_anchor"] = Mock(return_value={"modality": "prot"})
            with patch.object(experiment, "read_panel_fit", return_value=object()) as reader:
                namespace["saved_new_fit"]("cov_vac_degradation", "original", entry, 2)
                self.assertEqual(reader.call_args.kwargs["settings"]["anchor"], "prot")
                self.assertEqual(reader.call_args.kwargs["settings"]["control_hidden_width"], 1203)
                namespace["selected_anchor"].return_value = None
                with self.assertRaisesRegex(FileNotFoundError, "validation anchor"):
                    namespace["saved_new_fit"]("cov_vac_degradation", "original", entry, 2)

    def test_diagnostics_skip_nongated_controls_without_starting_fits(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                cells, namespace, _ = self.fixture(name, Path(folder))
                for identity in ("panel", "configuration-helpers", "diagnostic-helper"):
                    exec(cells[identity], namespace)
                @contextmanager
                def opened(*args, **kwargs):
                    yield object(), {}, [], {}, {}
                new_inference, reference_inference = Mock(), Mock()
                namespace.update(study_inputs=SimpleNamespace(open_streams=opened),
                    selected_anchor=lambda *a, **k: {"modality": "rna"},
                    experiment=SimpleNamespace(collect_diagnostics=new_inference,
                        SEQUENCE_VARIANTS=experiment.SEQUENCE_VARIANTS,
                        ATTENTION_VARIANTS=experiment.ATTENTION_VARIANTS),
                    study_references=SimpleNamespace(collect_reference_diagnostics=reference_inference))
                namespace["collect_context_diagnostics"]("cov_vac_degradation", "original", 2)
                self.assertEqual(new_inference.call_count, 6 if name.startswith("gate") else 4)
                self.assertEqual(reference_inference.call_count, 1 if name.startswith("gate") else 0)
                self.assertTrue(all(call.args[2].seed == 2 for call in new_inference.call_args_list))

    def test_saved_reader_supplies_declared_bundle_architecture_and_selected_anchor(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                cells, namespace, _ = self.fixture(name, Path(folder))
                for identity in ("panel", "configuration-helpers", "saved-fit-readers"):
                    exec(cells[identity], namespace)
                variant = "sequence_sigmoid" if name.startswith("gate") else "attention_skip"
                entry = next(entry for entry in namespace["PANEL"] if entry["variant"] == variant)
                path = namespace["fit_path"]("cov_vac_degradation", "mrnafm", entry["key"], 2)
                path.parent.mkdir(parents=True)
                path.write_text("synthetic dispatch fixture")
                reader = Mock(return_value=object())
                namespace["experiment"] = SimpleNamespace(read_panel_fit=reader,
                    SEQUENCE_VARIANTS=experiment.SEQUENCE_VARIANTS,
                    ATTENTION_VARIANTS=experiment.ATTENTION_VARIANTS)
                namespace["selected_anchor"] = Mock(return_value={"modality": "rna"})
                namespace["saved_new_fit"]("cov_vac_degradation", "mrnafm", entry, 2)
                requested = reader.call_args.kwargs
                self.assertEqual(requested["config"].seed, 2)
                self.assertEqual(requested["encoders"], namespace["BUNDLES"]["mrnafm"])
                self.assertEqual(requested["settings"]["projection_width"], 600)
                if variant.startswith("attention_"):
                    self.assertEqual(requested["settings"]["anchor"], "rna")
                    namespace["selected_anchor"].return_value = None
                    with self.assertRaisesRegex(FileNotFoundError, "validation anchor"):
                        namespace["saved_new_fit"]("cov_vac_degradation", "mrnafm", entry, 2)

    def test_score_comparison_requires_complete_ordered_targets(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                cells, namespace, _ = self.fixture(name, Path(folder))
                exec(cells["comparison-helper"], namespace)
                signature = {key: {"fixed": True} for key in ("rows", "targets", "splits", "split_targets")}
                def result(score, truth=(0., 1.)):
                    return SimpleNamespace(test_truth=list(truth), test_score=score, extra_fields={
                        "identity": {"inputs": signature, "model": {
                            "parameter_counts": {"total": 100, "fusion": 50},
                            "implementation_sha256": {"synthetic.py": "a" * 64}}},
                        "reference_source": {"path": str(Path(folder) / "baseline.json"), "sha256": "synthetic"}})
                namespace.update(ACTIVE_BENCHMARKS=("cov_vac_degradation",), BUNDLES={"original": {}},
                    PANEL=({"key": "candidate"},), selected_anchor=lambda *a: {"key": "unimodal:rna"},
                    require_reference=lambda *a: result(.5 if a[2] == "concat" else .6),
                    source_record=lambda p: (str(p), "synthetic"),
                    fit_source=lambda b,c,e,s: (result(.7), Path(folder) / f"seed{s}.json"))
                rows, sources = namespace["comparison_rows"]()
                self.assertEqual(len(rows), 3)
                for row in rows:
                    self.assertAlmostEqual(row["minus concat"], .2)
                    self.assertAlmostEqual(row["minus selected single"], .1)
                def different_source(b,c,e,s):
                    changed = result(.7)
                    if s == 2:
                        changed.extra_fields["identity"]["model"]["implementation_sha256"] = {"synthetic.py": "b" * 64}
                    return changed, Path(folder) / f"seed{s}.json"
                namespace["fit_source"] = different_source
                with self.assertRaisesRegex(ValueError, "different recorded implementation"):
                    namespace["comparison_rows"]()
                namespace["fit_source"] = lambda *a: (result(.7, truth=(1., 0.)), Path(folder) / "fit.json")
                with self.assertRaisesRegex(ValueError, "ordered test targets"):
                    namespace["comparison_rows"]()
                namespace["fit_source"] = lambda *a: (None, Path(folder) / "missing.json")
                with self.assertRaises(FileNotFoundError):
                    namespace["comparison_rows"]()

    def test_gate_summary_gives_each_transcript_equal_weight(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                cells, namespace, _ = self.fixture(name, root)
                exec(cells["gate-summary-helper"], namespace)
                fit = root / "fit.json"
                fit.write_text("synthetic retained fit")
                def stem(b,c,key,seed):
                    return root / f"diagnostic{seed}"
                for seed in (0,1,2):
                    Path(str(stem(None,None,None,seed)) + ".json").write_text("{}")
                metadata = {"identity": {"fit_sha256": hashlib.sha256(fit.read_bytes()).hexdigest()},
                            "gate_modalities": ["rna"]}
                arrays = {"gates": np.array([[.1],[.9],[.9],[.9]]), "gates_lengths": np.array([1,3])}
                namespace.update(ACTIVE_BENCHMARKS=("cov_vac_degradation",), BUNDLES={"original": {}},
                    PANEL=({"key": "position", "variant": "position_sigmoid"},),
                    diagnostic_stem=stem, fit_source=lambda *a: (object(), fit),
                    selected_anchor=lambda *a: {"modality": "rna"},
                    source_record=lambda p: (str(p), "synthetic"),
                    experiment=SimpleNamespace(SEQUENCE_VARIANTS=experiment.SEQUENCE_VARIANTS,
                                               ATTENTION_VARIANTS=experiment.ATTENTION_VARIANTS,
                                               summarize_diagnostics=experiment.summarize_diagnostics,
                                               __file__=experiment.__file__,
                                               read_diagnostics=lambda *a: (metadata, arrays)))
                report, missing = namespace["summarize_saved_gates"]()
                self.assertEqual(missing, [])
                self.assertEqual(len(report["summary"]), 3)
                for row in report["summary"]:
                    self.assertAlmostEqual(row["median"], .5)
                    self.assertEqual(row["transcripts"], 2)

    def test_direct_mechanism_contrasts_and_versioned_destinations(self):
        expected = {
            NAMES[0]: {("sequence_sigmoid", "mil_no_entropy"), ("meanmax_softmax", "mil_no_entropy"),
                       ("meanmax_sigmoid", "sequence_sigmoid"), ("position_sigmoid", "sequence_sigmoid"),
                       ("joint_sequence_sigmoid", "sequence_sigmoid"), ("position_sigmoid", "joint_sequence_sigmoid")},
            NAMES[1]: {("attention_skip", "attention_ordinary"),
                       ("attention_sequence_sigmoid", "attention_skip"),
                       ("attention_position_sigmoid", "attention_sequence_sigmoid"),
                       ("attention_position_sigmoid", "attention_skip"),
                       ("attention_skip", "anchor_concat_control"),
                       ("attention_sequence_sigmoid", "anchor_concat_control"),
                       ("attention_position_sigmoid", "anchor_concat_control")},
        }
        for name in NAMES:
            _, cells = notebook(name)
            namespace = {}
            exec(cells["mechanism-contrast-helper"], namespace)
            self.assertEqual({(a, b) for _, a, b in namespace["mechanism_contrasts"]()}, expected[name])
            self.assertIn("comparisons.extend(mechanism_contrasts())", cells["interval-helper"])
            self.assertIn('"diagnostics-v2"', cells["configuration-helpers"])
            self.assertIn("three-seed-comparison-v2.json", cells["analysis"])
            if name == NAMES[0]:
                self.assertIn('"grouped-stability-three-seed-v1.json" if GROUPED_JOB else "three-seed-comparison-v4.json"', cells["analysis"])
                self.assertIn('"grouped-stability-gate-distributions-v1.json" if GROUPED_JOB else "gate-distributions-v3.json"', cells["gate-analysis"])
                self.assertIn("position_sigmoid minus position_residual_control", cells["interval-helper"])
            self.assertIn("gate-distributions-v2.json", cells["gate-analysis"])

    def test_legacy_saved_reports_read_without_new_analysis_or_writes(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                cells, namespace, forbidden = self.fixture(name, Path(folder))
                destination = namespace["RESULTS_ROOT"] / "reports"
                destination.mkdir(parents=True)
                legacy = {"sources": {}, "summary": []}
                for filename in ("three-seed-comparison.json", "gate-distributions.json"):
                    (destination / filename).write_text(json.dumps(legacy))
                namespace["verify_report_sources"] = Mock()
                originals = {p.name: p.read_bytes() for p in destination.iterdir()}
                exec(cells["analysis"], namespace)
                exec(cells["saved-report-plot"], namespace)
                exec(cells["gate-analysis"], namespace)
                exec(cells["saved-diagnostic-detail"], namespace)
                self.assertEqual(namespace["report"], legacy)
                self.assertEqual(namespace["gate_report"], legacy)
                self.assertEqual(originals, {p.name: p.read_bytes() for p in destination.iterdir()})
                forbidden.assert_not_called()

    def test_identical_versioned_report_reuses_json_without_republishing(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                cells, namespace, _ = self.fixture(name, root)
                for identity in ("mechanism-contrast-helper", "report-source-helpers"):
                    exec(cells[identity], namespace)
                source = root / "Code" / "stage4" / name
                source.parent.mkdir(parents=True)
                source.write_text("invented notebook source identity")
                evidence = namespace["RESULTS_ROOT"] / "synthetic-source.txt"
                evidence.parent.mkdir(parents=True)
                evidence.write_text("invented prediction evidence")
                source_map = {"study/synthetic-source.txt": hashlib.sha256(evidence.read_bytes()).hexdigest()}
                rows = [{"benchmark": "invented", "bundle": "test", "model": "candidate", "seed": seed,
                         "trainable parameters": 10, "fusion parameters": 5, "score": .5,
                         "minus concat": .1, "minus selected single": .05} for seed in (0, 1, 2)]
                def publish(path, payload):
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(payload))
                publication = Mock(side_effect=publish)
                namespace.update(RUN_ANALYSIS=True, comparison_rows=lambda: (rows, source_map),
                    comparison_intervals=lambda: ([], {}),
                    correction_experiment=SimpleNamespace(_publish=publication),
                    study_inputs=SimpleNamespace(__file__=str(source)))
                exec(cells["analysis"], namespace)
                original = namespace["REPORT_PATH"].read_bytes()
                exec(cells["analysis"], namespace)
                self.assertEqual(publication.call_count, 1)
                self.assertEqual(namespace["REPORT_PATH"].read_bytes(), original)
                namespace["RUN_ANALYSIS"] = False
                exec(cells["analysis"], namespace)
                self.assertEqual(namespace["report"]["schema"],
                    "controlled-fusion-three-seed-v4" if name.startswith("gate") else "controlled-fusion-three-seed-v3")
                # A changed source must still fail through the real reader, for every schema.
                evidence.write_text("changed fixture evidence")
                with self.assertRaisesRegex(ValueError, "source is missing, changed"):
                    exec(cells["analysis"], namespace)

    def test_report_versions_validate_bootstrap_and_keep_gate_only_records_readable(self):
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                cells, namespace, _ = self.fixture(name, Path(folder))
                exec(cells["report-source-helpers"], namespace)
                expected = {"draws": namespace["BOOTSTRAP_DRAWS"], "seed": namespace["BOOTSTRAP_SEED"],
                            "sampling_unit": "exact nucleotide sequence group",
                            "seeds_averaged_within_draw": [0, 1, 2]}
                for version in (1, 2, 3):
                    report = {"schema": f"controlled-fusion-three-seed-v{version}", "seeds": [0, 1, 2],
                              "sources": {}, "bootstrap": expected.copy()}
                    namespace["verify_report_sources"](report)
                    report["bootstrap"]["sampling_unit"] = "individual row"
                    with self.assertRaisesRegex(ValueError, "interval settings"):
                        namespace["verify_report_sources"](report)
                for version in (1, 2):
                    namespace["verify_report_sources"]({"schema": f"controlled-gate-distributions-v{version}",
                                                         "seeds": [0, 1, 2], "sources": {}})
                with self.assertRaisesRegex(ValueError, "contract"):
                    namespace["verify_report_sources"]({"schema": "unknown-v99", "seeds": [0, 1, 2]})

    def test_gate_notebook_reads_previous_v2_panel_as_history_through_real_validator(self):
        with tempfile.TemporaryDirectory() as folder:
            cells, namespace, _ = self.fixture(NAMES[0], Path(folder))
            exec(cells["report-source-helpers"], namespace)
            historical = {"schema": "controlled-fusion-three-seed-v2", "seeds": [0, 1, 2],
                          "sources": {}, "bootstrap": {"draws": namespace["BOOTSTRAP_DRAWS"],
                          "seed": namespace["BOOTSTRAP_SEED"], "sampling_unit": "exact nucleotide sequence group",
                          "seeds_averaged_within_draw": [0, 1, 2]}}
            path = namespace["RESULTS_ROOT"] / "reports/three-seed-comparison-v2.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(historical))
            exec(cells["analysis"], namespace)
            self.assertEqual(namespace["report"], historical)
            self.assertTrue(any("Historical report" in str(call) for call in namespace["print"].call_args_list))
            self.assertFalse(namespace["REPORT_PATH"].exists())

    def test_parameter_preview_requires_explicit_flag_and_does_not_retune_control(self):
        with tempfile.TemporaryDirectory() as folder:
            cells, namespace, forbidden = self.fixture(NAMES[0], Path(folder))
            self.assertFalse(namespace["RUN_PARAMETER_PREVIEW"])
            exec(cells["parameter-preview"], namespace)
            forbidden.assert_not_called()
            # Invented constructors exercise only metadata arithmetic and RNG preservation.
            class FakeModel:
                def __init__(self):
                    self.fusion = torch.nn.Linear(2, 1)
                    self.head = torch.nn.Linear(1, 1)
                def parameters(self):
                    return (*self.fusion.parameters(), *self.head.parameters())
            exec(cells["panel"], namespace)
            exec(cells["configuration-helpers"], namespace)
            namespace.update(RUN_PARAMETER_PREVIEW=True,
                token_embeddings=SimpleNamespace(grid_resolution=lambda key: "codon"))
            before = torch.get_rng_state().clone()
            with patch.object(experiment, "build_model", side_effect=lambda *a, **k: FakeModel()):
                exec(cells["parameter-preview"], namespace)
            torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
            self.assertEqual(namespace["CONTROL_BOTTLENECK"], 2)
            self.assertEqual(namespace["LEGACY_CONTROL_BOTTLENECK"], 150)
            alternatives = namespace["structural_options"]
            self.assertEqual(alternatives[0]["maximum affine-update rank"], 2)
            self.assertEqual(alternatives[0]["fixed-path width"], 600)
            self.assertEqual(alternatives[0]["difference from joint gate"], -1)
            self.assertEqual(alternatives[1]["fixed-path width"], 0)
            self.assertEqual(alternatives[1]["difference from joint gate"], 355347)

    def test_residual_control_retained_with_one_joint_sequence_comparator(self):
        with tempfile.TemporaryDirectory() as folder:
            cells, namespace, _ = self.fixture(NAMES[0], Path(folder))
            exec(cells["panel"], namespace)
            entries = namespace["PANEL"]
            self.assertEqual(len(entries), 8)
            self.assertEqual(sum(not entry.get("reference") for entry in entries), 7)
            keys = {entry["key"] for entry in entries}
            self.assertIn("position_residual_control", keys)
            self.assertNotIn("position_control", keys)
            exec(cells["configuration-helpers"], namespace)
            new_path = namespace["fit_path"]("synthetic", "original", "position_residual_control", 0)
            old_path = namespace["fit_path"]("synthetic", "original", "position_control", 0)
            self.assertNotEqual(new_path, old_path)
            namespace["CONTROL_SCALE"] = 1.
            with self.assertRaisesRegex(ValueError, "residual control"):
                exec(cells["execution-guards"], namespace)

    def test_imports_work_from_checkout_root_without_preexisting_project_path(self):
        # Fresh isolated process imports setup only; it cannot inherit this test's Code path.
        program = """
import json
from pathlib import Path
import sys
root = Path.cwd()
for name in ('gate_diagnostics', 'anchor_cross_attention'):
    code = str(root / 'Code')
    sys.path[:] = [path for path in sys.path if path != code]
    assert code not in sys.path
    cells = {cell['id']: ''.join(cell['source']) for cell in json.loads(
        (root / 'Code/stage4' / (name + '.ipynb')).read_text(encoding='utf-8'))['cells']}
    assert 'from shared_code' not in cells['imports']
    namespace = {}
    exec(cells['imports'], namespace)
    exec(cells['paths'], namespace)
    assert namespace['CODE_DIR'] == root / 'Code'
    assert namespace['datasets'].__name__ == 'shared_code.datasets'
"""
        environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "MPLBACKEND": "Agg"}
        completed = subprocess.run([sys.executable, "-I", "-B", "-c", program], cwd=ROOT,
                                   env=environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
