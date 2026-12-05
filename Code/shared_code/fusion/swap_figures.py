"""
Draw encoder-swap comparisons from saved Newton results.

The notebook verifies the evidence and prepares the differences and any
interval bounds. These functions turn those values into figures for display.
"""

from collections import Counter
from math import isfinite

from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .paired_figures import draw_paired_interval, paired_interval_legend_handles


NEWTON_BENCHMARKS = {
    "cov_vac_degradation": "CoV-Vac",
    "fungal_expression": "Fungal expression",
    "ecoli_proteins": "E. coli",
    "mrna_stability": "mRNA stability",
}

_TRAINING_SEEDS = (0, 1, 2)
_INTERVAL_COLORS = {
    "Above zero": "#B9D9F2",
    "Below zero": "#F5C4AA",
    "Includes zero": "#E2E5E9",
    "No interval": "#F6E5B8",
    "Missing pair": "#F8F8F8",
}
_HEAD_COMPARISONS = (
    ("cross vs concat", "Cross-attention", "#326BA5", -0.17),
    ("mil vs concat", "MIL gated", "#9A4F22", 0.17),
)


def plot_native_swap_gains(reports, encoder_labels):
    """Compare each native single with the BioLangFusion encoder it replaces."""
    return _plot_gain_grid(
        reports, encoder_labels, kind="representation",
        columns=(("replacement single vs original single", ""),),
        title=(
            "Replacement native single score minus the reference score\n"
            "Reference native singles: NT v2 100M multi-species (DNA), RNA-FM (RNA), ESM-2 8M (protein)"
        ),
    )


def plot_fusion_gains(reports, encoder_labels):
    """Show each fusion head minus its validation-selected single."""
    return _plot_gain_grid(
        reports, encoder_labels, kind="complementarity",
        columns=(
            ("concat vs validation-selected single", "Concatenation"),
            ("mil vs validation-selected single", "MIL gated"),
            ("cross vs validation-selected single", "Cross-attention"),
        ),
        title="Fusion head minus validation-selected single",
        show_counts=True,
    )


def plot_head_comparisons(reports, encoder_labels):
    """Show paired intervals for each head minus same-input concatenation."""
    fig, axes = _benchmark_panels(
        encoder_labels, "Fusion head minus same-input concatenation", bottom=0.34,
    )
    for ax, benchmark in zip(axes, NEWTON_BENCHMARKS):
        comparisons = _summary_rows(reports, benchmark, "method")
        ax.axvline(0, color="#6B7280", linewidth=1)
        count_lines = ["Intervals above / including / below zero"]
        for comparison, label, color, offset in _HEAD_COMPARISONS:
            counts = Counter()
            for index, encoder in enumerate(encoder_labels):
                difference, low, high, status = _interval(comparisons.get((encoder, comparison)))
                counts[status] += 1
                y = index + offset
                if status == "Missing pair":
                    ax.text(0.98, y, status, transform=ax.get_yaxis_transform(),
                            ha="right", va="center", color=color, fontsize=8)
                    continue
                draw_paired_interval(ax, y, difference, low, high, color=color)
            count_lines.append(
                f"{label}   {counts['Above zero']} / {counts['Includes zero']} / {counts['Below zero']}"
            )
        ax.set_xlabel(_units(reports, benchmark))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.text(0.5, -0.27, "\n".join(count_lines), transform=ax.transAxes,
                ha="center", va="top", fontsize=8)

    handles = [Line2D([], [], color=color, label=label) for _, label, color, _ in _HEAD_COMPARISONS]
    handles.extend(paired_interval_legend_handles())
    handles.append(Line2D([], [], color="#222222", marker="x", linestyle="none", label="No interval"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               title="95% paired intervals")
    return fig


def plot_ecoli_paired_accuracy(accuracy_table):
    """Plot native single and fusion accuracies paired by encoder and training seed."""
    columns = [*(f"Seed {seed} (%)" for seed in _TRAINING_SEEDS), "Mean (%)"]
    scores = list(zip(
        accuracy_table.index,
        accuracy_table[columns].to_numpy(dtype=float, na_value=float("nan")),
    ))
    singles = {(encoder, source): values
               for (encoder, predictor, source), values in scores
               if predictor in {"Native single", "RNA-only"}}
    rows = [(f"{encoder}\n{predictor}", singles[encoder, source], values)
            for (encoder, predictor, source), values in scores
            if predictor in {"MIL gated", "Concatenation"} and (encoder, source) in singles]
    if not rows:
        raise ValueError("No matched native single and fusion fits to plot.")

    height = 1.67 + 0.57 * len(rows)
    fig, (plot, numbers) = plt.subplots(
        1, 2, sharey=True, figsize=(12, height),
        gridspec_kw={"width_ratios": (1.65, 1)},
    )
    fig.subplots_adjust(left=0.21, right=0.98, top=1 - 0.85 / height, bottom=1.0 / height, wspace=0.07)
    fig.suptitle("E. coli test accuracy by RNA encoder and predictor")

    # Vertical offsets keep each seed's pair and the mean pair distinct.
    styles = (
        ("Seed 0", "o", "#326BA5", -0.30, 5, 1),
        ("Seed 1", "s", "#9A4F22", -0.10, 5, 1),
        ("Seed 2", "^", "#217346", 0.10, 5, 1),
        ("Three-seed mean", "D", "#222222", 0.30, 6, 1.6),
    )
    plot.set_axisbelow(True)
    plot.grid(axis="x", color="#E2E5E9", linewidth=0.8)
    plot.set_yticks(range(len(rows)), labels=[label for label, _, _ in rows])
    plot.set_ylim(len(rows) - 0.5, -0.5)
    plot.set_xlabel("Test accuracy (%)")
    plot.xaxis.set_major_locator(MaxNLocator(7))
    plot.tick_params(axis="y", length=0)
    plot.spines[["top", "right", "left"]].set_visible(False)

    numbers.xaxis.tick_top()
    numbers.set_xticks(range(len(columns)), labels=["Seed 0", "Seed 1", "Seed 2", "Mean"])
    numbers.set_xlim(-0.5, len(columns) - 0.5)
    numbers.set_title("Gain over the same encoder’s native single (pp)", fontsize=10, pad=15)
    numbers.tick_params(length=0, labelleft=False, labelsize=9)
    numbers.spines[:].set_visible(False)

    for row, (_, baseline, fusion) in enumerate(rows):
        if row % 2 == 0:
            for axis in (plot, numbers):
                axis.axhspan(row - 0.5, row + 0.5, color="#F3F5F7", zorder=0)
        available = [isfinite(single) and isfinite(fused) for single, fused in zip(baseline, fusion)]
        available[-1] &= all(available[:-1])
        for column, (_, marker, color, offset, size, width) in enumerate(styles):
            gain = "—"
            if available[column]:
                single, fused = baseline[column], fusion[column]
                y = row + offset
                plot.plot([single, fused], [y, y], color=color, linewidth=width)
                # Use a larger open endpoint so a zero gain still shows both predictors.
                plot.plot(single, y, marker=marker, color=color, markerfacecolor="white",
                          markersize=size + 1.5, linestyle="none")
                plot.plot(fused, y, marker=marker, color=color, markersize=size - 1,
                          linestyle="none")
                gain = f"{fused - single:+.2f}"
            numbers.text(
                column, row, gain, ha="center", va="center", fontsize=9,
                fontweight="bold" if column == len(columns) - 1 else "normal",
            )

    seed_handles = [
        Line2D([], [], label=label, marker=marker, color=color, linestyle="none", markersize=size)
        for label, marker, color, _, size, _ in styles
    ]
    endpoint_handles = [
        Line2D([], [], label="Native single (open)", marker="o", color="#222222",
               markerfacecolor="white", linestyle="none"),
        Line2D([], [], label="Fusion (filled)", marker="o", color="#222222", linestyle="none"),
    ]
    fig.legend(handles=seed_handles, title="Seed and mean", loc="lower center",
               bbox_to_anchor=(0.42, 0), ncol=4, frameon=False)
    fig.legend(handles=endpoint_handles, title="Line endpoints", loc="lower center",
               bbox_to_anchor=(0.82, 0), ncol=2, frameon=False)
    return fig


def plot_ecoli_mrnafm_comparison(summary, encoder_labels, head_labels, *, seed_gaps):
    """Show paired gaps, raw fusion scores, and seeds with a positive gap."""
    fig, ax = plt.subplots(figsize=(11.75, 4.7))
    fig.subplots_adjust(left=0.235, right=0.73, bottom=0.19, top=0.77)
    fig.suptitle("E. coli fusion versus the mRNA-FM native single", y=0.97)
    reference_score = summary[0]["second_score"]
    fig.text(
        0.5, 0.875,
        f"Zero marks the mRNA-FM native single at {reference_score:.2f}% mean test accuracy across seeds 0–2",
        ha="center", fontsize=10,
    )

    accuracy_column = 1.14
    seed_column = 1.38
    labels = []
    for y, row in enumerate(summary):
        head = row["first"].split("/")[1]
        labels.append(f"{encoder_labels[row['encoder']]}\n{head_labels[head]}")
        if y % 4 == 0:
            ax.axhspan(y - 0.5, y + 1.5, color="#F3F5F7", zorder=0)
        draw_paired_interval(
            ax, y, row["difference"], row["ci_low"], row["ci_high"],
            color="#285777", open_if_includes_zero=False,
        )
        ax.text(accuracy_column, y, f"{row['first_score']:.2f}%", ha="center", va="center",
                transform=ax.get_yaxis_transform())
        winning_seeds = [str(seed) for seed in _TRAINING_SEEDS if seed_gaps[row["first"], seed] > 0]
        seed_label = "Seed" if len(winning_seeds) == 1 else "Seeds"
        wins = f"{seed_label} {', '.join(winning_seeds)}" if winning_seeds else "None"
        ax.text(seed_column, y, wins, ha="center", va="center",
                transform=ax.get_yaxis_transform())

    ax.axvline(0, color="#6B7280", linewidth=1.2, linestyle="--", zorder=1)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlabel("Fusion minus the mRNA-FM native single (percentage points)")
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.grid(axis="x", color="#E2E5E9", linewidth=0.8)
    ax.tick_params(axis="y", length=0)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.text(0, 1.025, "mRNA-FM higher", transform=ax.transAxes, fontsize=9)
    ax.text(1, 1.025, "Fusion higher", transform=ax.transAxes, fontsize=9, ha="right")
    ax.text(accuracy_column, 1.025, "Mean test\naccuracy", transform=ax.transAxes, fontsize=9, ha="center")
    ax.text(seed_column, 1.025, "Seeds above\nmRNA-FM", transform=ax.transAxes, fontsize=9, ha="center")
    fig.text(0.55, 0.045, "Dots show mean accuracy differences across three seeds. Lines show 95% paired intervals.",
             ha="center", fontsize=9)
    return fig


def _benchmark_panels(encoder_labels, title, *, bottom):
    fig, axes = plt.subplots(
        1, len(NEWTON_BENCHMARKS), sharey=True,
        figsize=(13, max(4, 2.2 + 0.4 * len(encoder_labels))),
    )
    fig.subplots_adjust(left=0.16, right=0.985, top=0.78, bottom=bottom, wspace=0.34)
    fig.suptitle(f"{title}\nMean difference across training seeds 0, 1, and 2")
    axes[0].set_yticks(range(len(encoder_labels)), labels=list(encoder_labels.values()))
    axes[0].set_ylim(len(encoder_labels) - 0.5, -0.5)
    for ax, label in zip(axes, NEWTON_BENCHMARKS.values()):
        ax.set_title(label)
    return fig, axes


def _units(reports, benchmark):
    report = reports.get(benchmark)
    units = report["analysis"].get("units") if report is not None else None
    if not units:
        units = "accuracy percentage points" if benchmark == "ecoli_proteins" else "Spearman"
    if units == "accuracy percentage points":
        return "Accuracy difference (percentage points)"
    return units.capitalize()


def _summary_rows(reports, benchmark, kind):
    report = reports.get(benchmark)
    if report is None or tuple(report["identity"]["seeds"]) != _TRAINING_SEEDS:
        return {}
    return {
        (row["encoder"], row["comparison"]): row
        for row in report["analysis"]["seed_summary"]
        if row["kind"] == kind
    }


def _interval(row):
    if row is None or row["status"] != "complete" or tuple(row["available_seeds"]) != _TRAINING_SEEDS:
        return None, None, None, "Missing pair"
    difference, low, high = (row.get(field) for field in ("difference", "ci_low", "ci_high"))
    if difference is None or not isfinite(difference):
        return None, None, None, "Missing pair"
    if low is None or high is None or not (isfinite(low) and isfinite(high)) or low > high:
        return difference, None, None, "No interval"
    # Classify the interval before formatting rounded values for display.
    if low > 0:
        return difference, low, high, "Above zero"
    if high < 0:
        return difference, low, high, "Below zero"
    return difference, low, high, "Includes zero"


def _plot_gain_grid(reports, encoder_labels, *, kind, columns, title, show_counts=False):
    fig, axes = _benchmark_panels(encoder_labels, title, bottom=0.32 if show_counts else 0.24)
    colors = ListedColormap(list(_INTERVAL_COLORS.values()))
    color_index = {status: index for index, status in enumerate(_INTERVAL_COLORS)}
    for ax, benchmark in zip(axes, NEWTON_BENCHMARKS):
        comparisons = _summary_rows(reports, benchmark, kind)
        color_grid = []
        counts = Counter()
        precision = 2 if benchmark == "ecoli_proteins" else 3
        for y, encoder in enumerate(encoder_labels):
            color_row = []
            for x, (comparison, _) in enumerate(columns):
                difference, _, _, status = _interval(comparisons.get((encoder, comparison)))
                color_row.append(color_index[status])
                counts[status] += 1
                # Leave missing comparisons visibly empty of numeric values.
                label = "—" if difference is None else f"{difference:+.{precision}f}"
                ax.text(x, y, label, ha="center", va="center", fontsize=9)
            color_grid.append(color_row)

        ax.imshow(color_grid, cmap=colors, vmin=0, vmax=len(_INTERVAL_COLORS) - 1,
                  aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(columns)), labels=[label for _, label in columns], fontsize=8)
        ax.set_xticks([i - 0.5 for i in range(1, len(columns))], minor=True)
        ax.set_yticks([i - 0.5 for i in range(1, len(encoder_labels))], minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="both", length=0)

        caption = _units(reports, benchmark)
        if show_counts:
            caption += (f"\n{counts['Above zero']} above zero · {counts['Below zero']} below zero"
                        f"\n{counts['Includes zero']} include zero")
            for status in ("No interval", "Missing pair"):
                if counts[status]:
                    caption += f"\n{counts[status]} {status.lower()}"
        ax.set_xlabel(caption)

    handles = [Patch(facecolor=color, edgecolor="#AAAAAA", label=status)
               for status, color in _INTERVAL_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               title="95% paired intervals")
    return fig
