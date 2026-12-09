"""Two partner-task figures: what a split costs, and how much of each table is popularity.

    python make_partner_figures.py <output dir>

  partner_popularity   the degree baseline per split on the three binding tables
  partner_splits       test rows and discarded pairs per split, on all five tables

Both read the measured values recorded in docs/run-records.md for 2026-11-18, which came from
pair_tasks.disjoint_split and pair_tasks.degree_baseline at split seed 42 on the built tables.
No value here is quoted from a paper. Set SLIDE_BG to render on the deck's canvas colour.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SURFACE = os.environ.get("SLIDE_BG", "#fcfcfb")
# A deck slide carries its own footnote, and the figure's own caption is unreadable at
# slide size, so it is written only for the manuscript rendering.
CAPTION = "SLIDE_BG" not in os.environ
# One colour per split, dark to light as the split gets harder to cheat.
LEFT, RIGHT, BOTH = "#8c8a82", "#d4823a", "#2f6f52"
WARN = "#b2402c"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
    "pdf.fonttype": 42,
})
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)

SPLITS = [("left held out", LEFT), ("right held out", RIGHT), ("both held out", BOTH)]

# table -> (degree AUROC per split), measured at split seed 42
POPULARITY = {
    "rpi2241\nRNA + RBP": (0.420, 0.867, 0.500),
    "npinter-matched\nRNA + RBP": (0.555, 0.249, 0.500),
    "dapseq\nDNA + TF": (0.401, 0.502, 0.500),
}

# table -> (test rows per split, pairs, dropped on the both split)
COST = {
    "rpi2241": ((894, 688, 132), 4479, 2201),
    "npinter-matched": ((3434, 6295, 351), 22516, 8445),
    "dapseq": ((2359, 2385, 376), 15905, 7189),
    "davis": ((3876, 3790, 570), 25772, 11912),
    "kiba": ((14961, 18315, 2088), 117657, 52625),
}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def frame(ax, *, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, length=3, width=0.8, labelsize=7.5)


# ====================================================== how much of a table is popularity
def popularity():
    """What a scorer that reads no sequence achieves, per table and per split.

    The baseline multiplies each entity's share of positive training pairs. It never sees a
    base or a residue, so whatever it scores is the part of the table that is explained by
    which molecules are popular rather than by what they are.
    """
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    names = list(POPULARITY)
    width, gap = 0.26, 0.06
    centres = np.arange(len(names))
    for index, (label, colour) in enumerate(SPLITS):
        offset = (index - 1) * (width + gap)
        values = [POPULARITY[name][index] for name in names]
        bars = ax.bar(centres + offset, values, width, color=colour, edgecolor="none",
                      label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=7.5, color=INK,
                    fontweight="bold" if value > 0.8 else "normal")
    ax.axhline(0.5, color=MUTED, linewidth=1.0, linestyle="--")
    ax.text(-0.50, 0.513, "0.50  a coin flip", fontsize=7, color=MUTED,
            ha="left", va="bottom")
    # The one cell where counting alone is nearly as good as a method would hope to be.
    ax.annotate("counting partners alone\nreaches 0.87 here",
                xy=(0.26, 0.867), xytext=(0.72, 0.95), fontsize=7.5, color=WARN,
                ha="left", va="top",
                arrowprops=dict(arrowstyle="-|>", color=WARN, linewidth=0.9,
                                shrinkA=2, shrinkB=3))
    ax.set_xticks(centres)
    ax.set_xticklabels(names, fontsize=7.5, color=INK)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("AUROC of the degree baseline", fontsize=8, color=INK2)
    frame(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=3,
              bbox_to_anchor=(0.0, 1.16), handlelength=1.1, columnspacing=1.2,
              labelcolor=INK2)
    if CAPTION:
        fig.text(0.0, -0.10,
                 "The baseline predicts a pair from how many partners each of its two entities "
                 "has in training, and reads no sequence at all. On the both-held-out split it "
                 "has no\ninformation about either entity, so it predicts one value for every row "
                 "and scores 0.50 by construction. Measured at split seed 42; the two affinity "
                 "tables are\nscored in Spearman and are not comparable on this axis.",
                 fontsize=6.8, color=MUTED, ha="left", va="top")
    save(fig, "partner_popularity")


# ====================================================== what a dual-disjoint split costs
def splits():
    """How many pairs survive each split, and how many a dual-disjoint split discards."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.8),
                                  gridspec_kw={"width_ratios": (1.35, 1.0)})
    names = list(COST)
    centres = np.arange(len(names))
    width, gap = 0.26, 0.05
    for index, (label, colour) in enumerate(SPLITS):
        offset = (index - 1) * (width + gap)
        values = [COST[name][0][index] for name in names]
        ax.bar(centres + offset, values, width, color=colour, edgecolor="none", label=label)
    for position, name in zip(centres, names):
        value = COST[name][0][2]
        ax.text(position + (width + gap), value * 1.18, f"{value:,}", ha="center",
                va="bottom", fontsize=7, color=BOTH)
    ax.set_yscale("log")
    ax.set_xticks(centres)
    ax.set_xticklabels(names, fontsize=7.5, color=INK, rotation=18, ha="right")
    ax.set_ylabel("test pairs (log scale)", fontsize=8, color=INK2)
    ax.set_ylim(60, 60000)
    frame(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=3,
              bbox_to_anchor=(0.0, 1.18), handlelength=1.1, columnspacing=1.0,
              labelcolor=INK2)

    shares = [COST[name][2] / COST[name][1] for name in names]
    ax2.barh(centres, shares, 0.52, color=BOTH, edgecolor="none")
    for position, (name, share) in zip(centres, zip(names, shares)):
        ax2.text(share + 0.012, position, f"{share:.0%}", va="center", fontsize=7.5,
                 color=INK)
    ax2.set_yticks(centres)
    ax2.set_yticklabels(names, fontsize=7.5, color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.62)
    ax2.set_xticks([0, 0.2, 0.4, 0.6])
    ax2.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax2.set_xlabel("pairs discarded to keep both sides disjoint", fontsize=8, color=INK2)
    frame(ax2, grid_axis="x")

    if CAPTION:
        fig.text(0.0, -0.13,
                 "Holding out 15% of left groups and 15% of right groups leaves roughly 2% of a "
                 "dense grid in the test cell, and every pair whose two entities fall in "
                 "different\npartitions has to be discarded. The both-held-out split is the one a "
                 "method should be judged on and the one with the fewest rows to judge it with.",
                 fontsize=6.8, color=MUTED, ha="left", va="top")
    fig.tight_layout(w_pad=2.4)
    save(fig, "partner_splits")


if __name__ == "__main__":
    popularity()
    splits()
    print(f"wrote partner_popularity and partner_splits to {OUT}")
