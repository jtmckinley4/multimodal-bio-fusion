"""Check encoder-swap figures using only synthetic saved-report summaries."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))
from shared_code.encoders import ENCODERS
from shared_code.fusion import swap_figures


FUNGAL = "fungal_expression"
ECOLI = "ecoli_proteins"
LABELS = {
    "first": "Fixture A",
    "second": "Fixture B",
    "third": "Fixture C",
    "fourth": "Fixture D",
    "fifth": "Fixture E",
}
INTERVAL_CASES = (
    ("first", 0.2, 0.1, 0.3, (), ""),
    ("second", -0.2, -0.3, -0.1, (), ""),
    ("third", 0.05, 0.0, 0.1, (), ""),
    ("fourth", 0.08, None, None, (), "undefined resampled score"),
    ("fifth", None, None, None, (2,), ""),
)


def summary_row(encoder, kind, comparison, first, second, difference, low, high, *,
                missing_seeds=(), interval_issue=""):
    return {
        "encoder": encoder,
        "kind": kind,
        "comparison": comparison,
        "first": f"{encoder}/{first}",
        "second": second,
        "difference": difference,
        "ci_low": low,
        "ci_high": high,
        "interval_issue": interval_issue,
        "status": "incomplete" if missing_seeds else "complete",
        "available_seeds": [seed for seed in (0, 1, 2) if seed not in missing_seeds],
        "missing_seeds": list(missing_seeds),
    }


def saved_report(benchmark, units, rows):
    return {
        "identity": {"benchmark": benchmark, "seeds": [0, 1, 2]},
        "analysis": {"units": units, "seed_summary": rows, "per_seed": [], "issues": []},
    }


class SwapFigureTests(unittest.TestCase):
    def figure(self, plot, reports, labels=LABELS):
        before = deepcopy((reports, labels))
        figure = plot(reports, labels)
        self.addCleanup(plt.close, figure)
        self.assertIsInstance(figure, Figure)
        self.assertEqual([axis.get_title() for axis in figure.axes],
                         ["CoV-Vac", "Fungal expression", "E. coli", "mRNA stability"])
        self.assertEqual((reports, labels), before)
        return figure

    def test_newton_overview_figures_and_lookup_use_the_same_report(self):
        notebook = json.loads((ROOT / "Code/stage4/encoder_swaps.ipynb").read_text(encoding="utf-8"))
        cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        reports = {}
        for benchmark, encoder in (("mrna_stability", "mrnafm"), (ECOLI, "rinalmo"),
                                   (FUNGAL, "mrnafm"), ("cov_vac_degradation", "rinalmo")):
            scale = 100 if benchmark == ECOLI else 1
            units = "accuracy percentage points" if benchmark == ECOLI else "Spearman"
            reference = "unimodal:prot" if benchmark == FUNGAL else "unimodal:rna"
            rows = [
                dict(summary_row(encoder, "complementarity", f"{head} vs validation-selected single",
                                 head, f"{encoder}/{reference}", gap * scale, 0.005 * scale, 0.1 * scale),
                     first_score=(0.70 + gap) * scale, second_score=0.70 * scale, seed_sd=0.01 * scale)
                for head, gap in (("concat", 0.02), ("mil", 0.03), ("cross", 0.04))
            ]
            if benchmark == FUNGAL:
                rows.append(dict(rows[0], kind="replacement", comparison="concat vs original concat",
                                 second="original/concat", second_score=0.68, difference=0.04))
            reports[benchmark] = saved_report(benchmark, units, rows)
            reports[benchmark]["identity"]["best_singles"] = {encoder: reference}

        before = deepcopy(reports)
        displayed = []
        state = dict(
            READ_SAVED_RESULTS=True, EXPERIMENT="encoder_swaps", np=np, pd=pd, plt=plt,
            RESULT_PATHS=SimpleNamespace(name="newton_h100_seeds012"),
            SAVED_COMPARISON_REPORTS=reports, swap_figures=swap_figures, display=displayed.append,
            ORIGINAL={"dna": "ntv2_100m", "rna": "rnafm", "prot": "esm2_8m"},
            ENCODERS=ENCODERS, SWAPS=[("rna", "rinalmo"), ("rna", "mrnafm")],
            RUN_ERNIE_RNA_SINGLES=False, FOCUSED_RNA_EXPERIMENTS=(),
        )
        with redirect_stdout(StringIO()), patch.object(plt, "show") as show:
            for cell in ("swaps-selection", "b9d38750", "swaps-newton-views", "swaps-paired-lookup"):
                exec(compile(cells[cell], f"synthetic:{cell}", "exec"), state)
        show.assert_called_once()
        overview, lookup = displayed
        order = [label.split(", ", 1)[0] for label in overview.index]
        self.assertEqual(len(state["figures"]), 3)
        for figure in state["figures"]:
            self.addCleanup(plt.close, figure)
            self.assertEqual([axis.get_title() for axis in figure.axes], order)
        reference_column = "Validation-selected single (score)"
        self.assertEqual(overview.loc["E. coli, RiNALMo Mega", reference_column],
                         "RiNALMo Mega native single (70.00%)")
        self.assertEqual(overview.loc["E. coli, RiNALMo Mega", "MIL gated"], "73.00%")
        fungal = overview.loc["Fungal expression, mRNA-FM"]
        selected = lookup.loc[("mRNA-FM", "Concatenation vs validation-selected single")]
        self.assertEqual(selected["Reference"], "ESM-2 8M native single")
        self.assertEqual(fungal[reference_column],
                         f"{selected['Reference']} ({selected['Reference mean test score']:.4f})")
        self.assertEqual(fungal["Concatenation"], f"{selected['Predictor mean test score']:.4f}")
        self.assertEqual(lookup.loc[("mRNA-FM", "Concatenation vs BioLangFusion reference"), "Reference"],
                         "Concatenation with NT v2 100M multi-species, RNA-FM, and ESM-2 8M")
        comparison_figure = state["figures"][1]
        fungal_axis = comparison_figure.axes[order.index("Fungal expression")]
        plotted_values = [text.get_text() for text in fungal_axis.texts]
        self.assertIn(f"{selected['Test score difference']:+.3f}", plotted_values)
        self.assertEqual(reports, before)

        # The overview and figures require the declared three-seed report.
        reports[FUNGAL]["identity"]["seeds"] = [0, 1]
        with redirect_stdout(StringIO()) as status, patch.object(plt, "show") as show:
            exec(cells["b9d38750"], state)
            exec(cells["swaps-newton-views"], state)
        show.assert_not_called()
        self.assertIn(FUNGAL, status.getvalue())
        self.assertEqual(displayed[-1].loc["Fungal expression, mRNA-FM", reference_column], "Unavailable")

    def test_native_and_fusion_grids_select_their_own_contrasts_and_units(self):
        def rows(scale):
            return [
                summary_row("first", "representation", "replacement single vs original single",
                            "unimodal:rna", "original/unimodal:rna",
                            0.123 * scale, 0.1 * scale, 0.15 * scale),
                summary_row("first", "complementarity", "concat vs validation-selected single",
                            "concat", "first/unimodal-grid:rna",
                            -0.067 * scale, -0.1 * scale, -0.05 * scale),
                summary_row("first", "replacement", "concat vs original concat",
                            "concat", "original/concat",
                            0.9 * scale, 0.8 * scale, 0.95 * scale),
                summary_row("first", "method", "cross vs concat", "cross", "first/concat",
                            0.4 * scale, 0.39 * scale, 0.41 * scale),
            ]

        reports = {
            FUNGAL: saved_report(FUNGAL, "Spearman", rows(1)),
            ECOLI: saved_report(ECOLI, "accuracy percentage points", rows(100)),
        }
        for plot, expected in (
            (swap_figures.plot_native_swap_gains, ("+0.123", "+12.30")),
            (swap_figures.plot_fusion_gains, ("-0.067", "-6.70")),
        ):
            with self.subTest(plot=plot.__name__):
                figure = self.figure(plot, reports, {"first": LABELS["first"]})
                for axis, result, units in zip((figure.axes[1], figure.axes[2]), expected,
                                                ("Spearman", "accuracy difference (percentage points)")):
                    values = [text.get_text().replace("−", "-") for text in axis.texts]
                    deltas = {value for value in values if value.startswith(("+", "-"))}
                    self.assertEqual(deltas, {result})
                    self.assertIn(units.lower(), axis.get_xlabel().lower())

    def test_native_grid_distinguishes_interval_statuses_without_inventing_missing_scores(self):
        rows = [
            summary_row(encoder, "representation", "replacement single vs original single",
                        "unimodal:rna", "original/unimodal:rna", difference, low, high,
                        missing_seeds=missing, interval_issue=issue)
            for encoder, difference, low, high, missing, issue in INTERVAL_CASES
        ]
        figure = self.figure(swap_figures.plot_native_swap_gains,
                             {FUNGAL: saved_report(FUNGAL, "Spearman", rows)})
        # The leftmost panel displays the encoder labels shared across panels.
        row_labels = [label.get_text() for label in figure.axes[0].get_yticklabels()]
        self.assertEqual(row_labels, list(LABELS.values()))
        axis = figure.axes[1]
        plotted = [text.get_text().replace("−", "-") for text in axis.texts]
        self.assertEqual(set(plotted), {"+0.200", "-0.200", "+0.050", "+0.080", "—"})

        image, = axis.images
        rendered_colors = image.to_rgba(image.get_array())
        legend, = figure.legends
        colors = {
            label.get_text(): handle.get_facecolor()
            for label, handle in zip(legend.get_texts(), legend.legend_handles)
        }
        statuses = ["Above zero", "Below zero", "Includes zero", "No interval", "Missing pair"]
        self.assertEqual(len({colors[status] for status in statuses}), len(statuses))
        self.assertEqual([tuple(color) for color in rendered_colors.reshape(-1, 4)],
                         [colors[status] for status in statuses])

    def test_head_intervals_keep_direction_unavailability_and_missing_pairs_distinct(self):
        rows = [
            summary_row(encoder, "method", f"{head} vs concat", head, f"{encoder}/concat",
                        difference, low, high, missing_seeds=missing, interval_issue=issue)
            for (encoder, difference, low, high, missing, issue), head
            in zip(INTERVAL_CASES, ("mil", "mil", "cross", "cross", "mil"))
        ]
        rows.append(summary_row("fifth", "complementarity", "mil vs validation-selected single",
                                "mil", "fifth/unimodal:rna", 0.6, 0.5, 0.7))
        figure = self.figure(swap_figures.plot_head_comparisons,
                             {FUNGAL: saved_report(FUNGAL, "Spearman", rows)})
        axis = figure.axes[1]
        points = {line.get_xdata()[0]: line for line in axis.lines if len(line.get_xdata()) == 1}
        self.assertEqual(set(points), {0.2, -0.2, 0.05, 0.08})
        self.assertTrue(any(tuple(line.get_xdata()) == (0, 0) for line in axis.lines))
        for difference in (0.2, -0.2):
            point = points[difference]
            self.assertEqual(to_rgba(point.get_markerfacecolor()), to_rgba(point.get_markeredgecolor()))
        unclear = points[0.05]
        self.assertNotEqual(to_rgba(unclear.get_markerfacecolor()), to_rgba(unclear.get_markeredgecolor()))
        self.assertEqual(points[0.08].get_marker(), "x")
        self.assertTrue(any("missing pair" in text.get_text().lower() for text in axis.texts))

        bounds = {
            (segment[0][0], segment[1][0])
            for artist in axis.collections if isinstance(artist, LineCollection)
            for segment in artist.get_segments()
        }
        self.assertEqual(bounds, {(0.1, 0.3), (-0.3, -0.1), (0.0, 0.1)})
        self.assertIn("Spearman", axis.get_xlabel())

    def test_ecoli_plot_pairs_raw_accuracy_and_keeps_exact_gains(self):
        baseline = [50.981, 52.433, 51.112]
        gated = [55.612, 52.433, 48.329]
        predictors = [
            ("Native single", [*baseline, sum(baseline) / 3]),
            ("MIL gated", [*gated, sum(gated) / 3]),
            ("Concatenation", [52.045, float("nan"), 51.112, 51.579]),
        ]
        for encoders in (["Fixture A", "Fixture B"], ["Fixture A", "Fixture B", "Fixture C"]):
            with self.subTest(encoders=encoders):
                index = [("RiNALMo", head, "reference") for head in ("MIL gated", "Concatenation")]
                values = [[60.0, 61.0, 62.0, 61.0]] * len(index)
                for encoder in encoders:
                    for predictor, scores in predictors:
                        index.append((encoder, predictor, "follow-up"))
                        values.append(scores)
                accuracy = pd.DataFrame(
                    values,
                    index=pd.MultiIndex.from_tuples(index, names=["RNA encoder", "predictor", "result source"]),
                    columns=["Seed 0 (%)", "Seed 1 (%)", "Seed 2 (%)", "Mean (%)"],
                )
                before = accuracy.copy(deep=True)

                figure = swap_figures.plot_ecoli_paired_accuracy(accuracy)
                self.addCleanup(plt.close, figure)
                plot, numbers = figure.axes
                pd.testing.assert_frame_equal(accuracy, before)
                self.assertEqual([label.get_text() for label in plot.get_yticklabels()],
                                 [f"{encoder}\n{head}" for encoder in encoders
                                  for head in ("MIL gated", "Concatenation")])
                self.assertEqual(plot.get_xlabel(), "Test accuracy (%)")
                segments = [line for line in plot.lines if len(line.get_xdata()) == 2]
                self.assertEqual(len(segments), len(encoders) * 6)
                self.assertEqual([tuple(line.get_xdata()) for line in segments[:4]],
                                 [*zip(baseline, gated), (sum(baseline) / 3, sum(gated) / 3)])
                self.assertGreater(segments[3].get_linewidth(), segments[0].get_linewidth())
                self.assertNotEqual(segments[0].get_ydata()[0], segments[1].get_ydata()[0])
                self.assertEqual(to_rgba(plot.lines[1].get_markerfacecolor()), to_rgba("white"))
                self.assertEqual(to_rgba(plot.lines[2].get_markerfacecolor()),
                                 to_rgba(plot.lines[2].get_color()))
                self.assertEqual([text.get_text() for text in numbers.texts[:8]],
                                 ["+4.63", "+0.00", "-2.78", "+0.62",
                                  "+1.06", "—", "+0.00", "—"])
                self.assertEqual([label.get_text() for label in numbers.get_xticklabels()],
                                 ["Seed 0", "Seed 1", "Seed 2", "Mean"])
                self.assertEqual(numbers.get_title(), "Gain over the same encoder’s native single (pp)")
                figure.canvas.draw()
                seed_key, endpoint_key = figure.legends
                self.assertEqual(seed_key.get_title().get_text(), "Seed and mean")
                self.assertEqual([text.get_text() for text in seed_key.get_texts()],
                                 ["Seed 0", "Seed 1", "Seed 2", "Three-seed mean"])
                self.assertEqual(endpoint_key.get_title().get_text(), "Line endpoints")
                self.assertEqual([text.get_text() for text in endpoint_key.get_texts()],
                                 ["Native single (open)", "Fusion (filled)"])
                self.assertLess(seed_key.get_window_extent().x1, endpoint_key.get_window_extent().x0)

    def test_ecoli_plot_pairs_rinalmo_with_its_own_rna_only_source(self):
        accuracy = pd.DataFrame(
            [[51.0, 52.0, 53.0, 52.0], [57.0, 58.0, 59.0, 58.0],
             [60.0, 61.0, 62.0, 61.0], [70.0, 71.0, 72.0, 71.0]],
            index=pd.MultiIndex.from_tuples([
                ("RiNALMo", "RNA-only", "four-benchmark study"),
                ("RiNALMo", "MIL gated", "four-benchmark study"),
                ("RiNALMo", "Concatenation", "four-benchmark study"),
                ("RiNALMo", "Concatenation", "other result source"),
            ], names=["RNA encoder", "predictor", "result source"]),
            columns=["Seed 0 (%)", "Seed 1 (%)", "Seed 2 (%)", "Mean (%)"],
        )
        figure = swap_figures.plot_ecoli_paired_accuracy(accuracy)
        self.addCleanup(plt.close, figure)
        plot, numbers = figure.axes
        self.assertEqual([label.get_text() for label in plot.get_yticklabels()],
                         ["RiNALMo\nMIL gated", "RiNALMo\nConcatenation"])
        self.assertEqual([text.get_text() for text in numbers.texts],
                         ["+6.00"] * 4 + ["+9.00"] * 4)

    def test_ecoli_mrnafm_plot_uses_saved_estimates_bounds_and_absolute_scores(self):
        cases = (
            ("first", "mil", -4.0, -6.5, -1.25),
            ("first", "concat", -0.75, -3.0, 2.5),
            ("second", "mil", -1.5, -2.75, 1.0),
            ("second", "concat", 0.75, -0.25, 3.75),
            ("third", "mil", 1.0, -0.5, 2.0),
            ("third", "concat", 2.5, 0.75, 4.75),
        )
        summary = [
            dict(summary_row(encoder, "complementarity", f"{head} vs native mRNA-FM", head,
                             "mrnafm/unimodal:rna", gap, low, high),
                 first_score=58.25 + gap, second_score=58.25)
            for encoder, head, gap, low, high in cases
        ]
        seed_cases = (
            ((-5.0, -7.0, 0.0), "None"),
            ((-1.75, -1.5, 1.0), "Seed 2"),
            ((-5.0, 0.001, 0.499), "Seeds 1, 2"),  # Positive before rounding.
            ((1.75, -0.5, 1.0), "Seeds 0, 2"),
            ((0.0, 0.0, 3.0), "Seed 2"),
            ((1.5, 2.5, 3.5), "Seeds 0, 1, 2"),
        )
        seed_gaps = {
            (row["first"], seed): gap
            for row, (gaps, _) in zip(summary, seed_cases)
            for seed, gap in enumerate(gaps)
        }
        encoder_labels = {encoder: LABELS[encoder] for encoder in ("first", "second", "third")}
        head_labels = {"mil": "MIL gated", "concat": "Concatenation"}
        before = deepcopy((summary, encoder_labels, head_labels, seed_gaps))

        figure = swap_figures.plot_ecoli_mrnafm_comparison(
            summary, encoder_labels, head_labels, seed_gaps=seed_gaps,
        )
        self.addCleanup(plt.close, figure)
        figure.canvas.draw()
        self.assertEqual((summary, encoder_labels, head_labels, seed_gaps), before)
        axis, = figure.axes
        self.assertTrue(any(tuple(line.get_xdata()) == (0, 0) for line in axis.lines))
        points = {line.get_xdata()[0]: line.get_ydata()[0]
                  for line in axis.lines if len(line.get_xdata()) == 1}
        self.assertEqual(set(points), {gap for _, _, gap, _, _ in cases})
        self.assertEqual(len(set(points.values())), len(cases))
        bounds = {
            (segment[0][0], segment[1][0], segment[0][1])
            for artist in axis.collections if isinstance(artist, LineCollection)
            for segment in artist.get_segments() if segment[0][1] == segment[1][1]
        }
        self.assertEqual(bounds, {(low, high, points[gap]) for _, _, gap, low, high in cases})
        shown = "\n".join(text.get_text() for text in [
            *figure.texts, *axis.texts, *axis.get_yticklabels(), axis.title,
        ])
        self.assertIn("mRNA-FM native single at 58.25% mean test accuracy across seeds 0–2", shown)
        self.assertIn("Seeds above\nmRNA-FM", shown)
        self.assertIn("Dots show mean accuracy differences across three seeds.", shown)
        raw_scores = {text.get_text(): text.get_position()[1] for text in axis.texts
                      if text.get_text().endswith("%")}
        self.assertEqual(raw_scores, {f"{row['first_score']:.2f}%": points[row["difference"]]
                                      for row in summary})
        seed_wins = {
            text.get_position()[1]: text.get_text() for text in axis.texts
            if text.get_position()[1] in points.values()
            and (text.get_text() == "None" or text.get_text().startswith(("Seed ", "Seeds ")))
        }
        self.assertEqual(seed_wins, {points[row["difference"]]: label
                                     for row, (_, label) in zip(summary, seed_cases)})
        row_labels = dict(zip(axis.get_yticks(), [tick.get_text() for tick in axis.get_yticklabels()]))
        for encoder, head, gap, _, _ in cases:
            self.assertIn(encoder_labels[encoder], row_labels[points[gap]])
            self.assertIn(head_labels[head], row_labels[points[gap]])


if __name__ == "__main__":
    unittest.main()
