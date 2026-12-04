"""
Draw saved paired differences and interval bounds supplied by a notebook.
"""


def draw_paired_interval(ax, y, difference, low, high, *, color, open_if_includes_zero=True):
    """Draw a point with its interval, or an x when the bounds are unavailable."""
    has_interval = low is not None and high is not None
    if has_interval:
        ax.hlines(y, low, high, color=color, linewidth=1.2)
    includes_zero = has_interval and low <= 0 <= high
    ax.plot(
        difference, y, linestyle="none", color=color, markersize=5,
        marker="o" if has_interval else "x",
        markerfacecolor="white" if includes_zero and open_if_includes_zero else color,
    )


def paired_interval_legend_handles():
    """Explain the filled and open markers used for paired intervals."""
    from matplotlib.lines import Line2D

    return [
        Line2D([], [], color="#222222", marker="o", linestyle="none", label="Interval excludes zero"),
        Line2D([], [], color="#222222", marker="o", linestyle="none",
               markerfacecolor="white", label="Interval includes zero"),
    ]


def plot_paired_intervals(labels, intervals, *, title, subtitle, xlabel):
    """Return a single panel with one label per (difference, low, high) triple."""
    from matplotlib import pyplot as plt

    height = 0.53 * len(labels) + 2.5
    fig, ax = plt.subplots(figsize=(11, height))
    fig.suptitle(f"{title}\n{subtitle}")
    ax.axvline(0, color="#6B7280", linewidth=1)
    for y, (difference, low, high) in enumerate(intervals):
        draw_paired_interval(ax, y, difference, low, high, color="#285777")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)

    above_zero = sum(low > 0 for _, low, _ in intervals)
    below_zero = sum(high < 0 for _, _, high in intervals)
    includes_zero = len(intervals) - above_zero - below_zero
    fig.text(
        0.5, 0.72 / height,
        f"Interval counts: {above_zero} above zero, {includes_zero} include zero, {below_zero} below zero",
        ha="center", va="center", fontsize=9,
    )
    fig.legend(
        handles=paired_interval_legend_handles(), loc="lower center",
        bbox_to_anchor=(0.5, 0.06 / height), ncol=2, frameon=False,
        title="95% paired intervals",
    )
    fig.tight_layout(rect=(0, 0.95 / height, 1, 1))
    return fig
