"""
Draw Gate Diagnostics figures from comparison rows selected by the notebook.
"""

from .paired_figures import draw_paired_interval, paired_interval_legend_handles


def plot_gate_design_intervals(rows, comparison_labels, bundle_labels, *, seeds):
    """Draw the saved gate-design contrasts on separate benchmark scales."""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    panels = rows.groupby("Benchmark", sort=False)
    figure, axes = plt.subplots(1, panels.ngroups, figsize=(11, 4.6), sharey=True, squeeze=False)
    colors = dict(zip(bundle_labels, ("#326BA5", "#9A4F22"), strict=True))
    for axis, (benchmark, panel) in zip(axes[0], panels, strict=True):
        axis.axvline(0, color="#6B7280", linewidth=1)
        intervals = panel.set_index(["comparison", "bundle"])
        for position, comparison in enumerate(comparison_labels):
            for offset, bundle in zip((-0.15, 0.15), bundle_labels, strict=True):
                row = intervals.loc[comparison, bundle]
                draw_paired_interval(axis, position + offset, row["difference"],
                                     row["ci_low"], row["ci_high"], color=colors[bundle])
        axis.set(title=benchmark, xlabel=panel["Units"].iloc[0])
    axes[0, 0].set_yticks(range(len(comparison_labels)), labels=list(comparison_labels.values()))
    axes[0, 0].set_ylim(len(comparison_labels) - 0.5, -0.5)
    figure.suptitle(f"Gate design comparisons\nTraining seeds {seeds}")
    handles = [Line2D([], [], color=colors[key], label=label) for key, label in bundle_labels.items()]
    handles.extend(paired_interval_legend_handles())
    figure.legend(handles=handles, title="95% paired intervals", loc="lower center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0.20, 1, 1))
    return figure


def plot_gate_contributions(weights, contributions, *, title, seeds):
    """Show a seed dot for each saved median on separate weight and norm axes."""
    from matplotlib import pyplot as plt

    modalities = {"dna": "DNA", "rna": "RNA", "prot": "Protein"}
    positions = {key: i for i, key in enumerate(modalities)}
    colors = ("#326BA5", "#9A4F22", "#267451")
    offsets = (-0.16, 0, 0.16)
    figure, axes = plt.subplots(1, 2, figsize=(8.5, 4))
    for axis, data, heading in zip(
        axes, (weights, contributions), ("Gate weight", "Weighted feature norm"), strict=True,
    ):
        for seed, offset, color in zip(seeds, offsets, colors, strict=True):
            rows = data.loc[data["seed"] == seed]
            axis.scatter(rows["modality"].map(positions) + offset, rows["median"],
                         color=color, label=f"Seed {seed}")
        axis.set(title=heading, ylabel="Median across test sequences", xlim=(-0.45, 2.45))
        axis.set_xticks(list(positions.values()), labels=list(modalities.values()))
    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylim(bottom=0)
    figure.suptitle(title)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(seeds), frameon=False)
    figure.tight_layout(rect=(0, 0.10, 1, 1))
    return figure
