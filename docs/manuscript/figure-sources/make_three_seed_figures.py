"""Three-seed Phase B figures from the Newton paired reports.

Reads the four saved reports in
Code/stage4/results/newton_h100_seeds012/local_analyses/paired-report-v1/ (504 fits, seeds 0, 1
and 2; 2,000 draws; identical test sequences resampled together; intervals condition on the three
fitted seeds and are unadjusted) and draws:

  seeds_encoder_alone  each swapped encoder read alone against the encoder it replaces
  seeds_four_gains     the four candidate gains: each seed and the three-seed mean
  seeds_fusion_grid    every fusion head minus the single encoder validation chose, three-seed mean
  seeds_operation      cross-attention and the gated head minus concatenation of the same inputs

Every reference here is a fit from the same cohort: the Newton batch re-fitted the original
encoders alone under one configuration (equation convolution, 100 channels) on seeds 0, 1 and 2,
so no reference is carried in from another session or hard-coded into this script.

E. coli values are already accuracy percentage points in the reports.

    python make_three_seed_figures.py <paired-report-v1 dir> <output dir>

Set SLIDE_BG=#f6f5f4 to render on the deck's canvas color instead of the manuscript's.
"""
import glob
from report_keys import fusion_comparison_key
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from figure_style import DNA, RNA, PROT
from figure_style import CROSS, GATED
from figure_style import INK, INK2, MUTED
from figure_style import GRID, AXIS, SURFACE
SURFACE = os.environ.get("SLIDE_BG", SURFACE)
from figure_style import WIN, LOSS, TIE
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titlepad": 7,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 7.5, "legend.labelcolor": INK2, "pdf.fonttype": 42,
})

REPORTS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
BENCH = [("fungal_expression", "Fungal", "Spearman difference"),
         ("cov_vac_degradation", "CoV-Vac", "Spearman difference"),
         ("ecoli_proteins", "E. coli", "accuracy difference (pp)"),
         ("mrna_stability", "Stability", "Spearman difference")]
SWAPS = [("nt500m", "NT 500M", DNA), ("hyenadna", "HyenaDNA", DNA), ("rinalmo", "RiNALMo", RNA),
         ("mrnafm", "mRNA-FM", RNA), ("calm", "CaLM", RNA), ("esm2_35m", "ESM-2 35M", PROT),
         ("esm2_150m", "ESM-2 150M", PROT), ("protbert", "ProtBERT", PROT)]
HEADS = [("concat", "concat"), ("mil", "MIL gated"), ("cross", "cross")]

mean, seed = {}, {}
for f in glob.glob(os.path.join(REPORTS, "*.json")):
    d = json.load(open(f))
    b = d["identity"]["benchmark"]
    for r in d["analysis"]["seed_summary"]:
        assert r["status"] == "complete", (b, r["encoder"], r["comparison"])
        mean[(b, r["encoder"], r["comparison"])] = r
    for r in d["analysis"]["per_seed"]:
        seed[(b, r["encoder"], r["comparison"], r["seed"])] = r


def verdict(r):
    return "ahead" if r["ci_low"] > 0 else "behind" if r["ci_high"] < 0 else "tie"


def save(fig, name, **kw):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, **kw)
    plt.close(fig)


# ------------------------------------------------------------------ the four candidate gains
FOUR = [("cov_vac_degradation", "hyenadna", "cross", "CoV-Vac, HyenaDNA\ncross-attention", "Spearman"),
        ("cov_vac_degradation", "rinalmo", "cross", "CoV-Vac, RiNALMo\ncross-attention", "Spearman"),
        ("ecoli_proteins", "rinalmo", "concat", "E. coli, RiNALMo\nconcatenation", "accuracy difference (pp)"),
        ("ecoli_proteins", "rinalmo", "mil", "E. coli, RiNALMo\nMIL gated", "accuracy difference (pp)")]
fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.35), gridspec_kw={"wspace": 0.16})
fig.subplots_adjust(left=0.165, right=0.99, top=0.80, bottom=0.27)
ROWS = [(0, "seed 0"), (1, "seed 1"), (2, "seed 2"), (None, "three-seed mean")]
for ax, (b, k, h, title, unit) in zip(axes, FOUR):
    comp = fusion_comparison_key(h)
    for yi, (s, _) in enumerate(ROWS[::-1]):
        r = mean[(b, k, comp)] if s is None else seed[(b, k, comp, s)]
        res = verdict(r) != "tie"
        lw, ms = (1.9, 44) if s is None else (1.1, 22)
        ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=INK, lw=lw, solid_capstyle="butt", zorder=2)
        ax.scatter([r["difference"]], [yi], s=ms, zorder=3, color=INK if res else SURFACE,
                   edgecolor=INK, linewidth=1.0, marker="s" if s is None else "o")
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    ax.axhline(0.5, color=AXIS, lw=0.6, ls=(0, (3, 2)))
    ax.set_ylim(-0.6, 3.6)
    ax.set_yticks(range(4))
    ax.set_yticklabels([lab for _, lab in ROWS[::-1]] if ax is axes[0] else [])
    ax.set_title(title, fontsize=7.8, pad=5)
    ax.set_xlabel(f"gain, {unit}", fontsize=6.8)
    ax.grid(axis="x"); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].get_yticklabels()[0].set_fontweight("bold")
fig.legend(handles=[Line2D([], [], color=INK, marker="o", ms=5, mfc=INK, mec=INK, lw=1.1, label="interval excludes zero"),
                    Line2D([], [], color=INK, marker="o", ms=5, mfc=SURFACE, mec=INK, lw=1.1, label="difference unresolved")],
           loc="lower center", bbox_to_anchor=(0.54, -0.02), ncol=2, fontsize=7.2, handlelength=1.6, columnspacing=1.8)
save(fig, "seeds_four_gains")

# ------------------------------------------------------------------ all 96 fusion-minus-single cells
def fmt(b, v):
    return f"{v:+.1f}" if b == "ecoli_proteins" else f"{v:+.3f}"


def panel_grid(ax, big=1.0):
    n = len(SWAPS)
    for ri, (k, lab, colour) in enumerate(SWAPS):
        y = n - 1 - ri
        for bi, (b, _, _) in enumerate(BENCH):
            for hi, (h, _) in enumerate(HEADS):
                x = bi * 3 + hi + bi * 0.35
                r = mean[(b, k, fusion_comparison_key(h))]
                v = verdict(r)
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor={"ahead": WIN, "behind": LOSS, "tie": TIE}[v],
                                       edgecolor=SURFACE, lw=1.6))
                ax.text(x + 0.5, y + 0.5, fmt(b, r["difference"]), ha="center", va="center",
                        fontsize=6.9 * big, color=INK, fontweight="normal" if v == "tie" else "bold")
        ax.text(-0.28, y + 0.5, lab, ha="right", va="center", fontsize=7.4 * big, color=INK2)
        ax.add_patch(Rectangle((-0.17, y + 0.18), 0.08, 0.64, facecolor=colour, edgecolor="none"))
    for bi, (b, name, _) in enumerate(BENCH):
        x0 = bi * 3 + bi * 0.35
        ax.text(x0 + 1.5, n + 0.95, name + (" (pts)" if b == "ecoli_proteins" else ""), ha="center",
                va="bottom", fontsize=8.0 * big, color=INK, fontweight="bold")
        for hi, (_, hl) in enumerate(HEADS):
            ax.text(x0 + hi + 0.5, n + 0.12, hl, ha="center", va="bottom", fontsize=6.9 * big, color=INK2)
    ax.set_xlim(-0.2, 12 + 3 * 0.35 + 0.05)
    ax.set_ylim(-0.1, n + 1.7)
    ax.axis("off")


def legend_grid(fig, y, big=1.0):
    hs = [Patch(facecolor=WIN, label="fusion ahead, interval above zero"),
          Patch(facecolor=LOSS, label="fusion behind, interval below zero"),
          Patch(facecolor=TIE, label="difference unresolved: interval includes zero")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.55, y), ncol=3, fontsize=7.2 * big,
               handlelength=1.4, columnspacing=1.6)


fig, ax = plt.subplots(figsize=(7.6, 3.5))
fig.subplots_adjust(left=0.13, right=0.995, top=0.99, bottom=0.10)
panel_grid(ax)
legend_grid(fig, 0.0)
save(fig, "seeds_fusion_grid", bbox_inches="tight")

big = 1.3
fig, ax = plt.subplots(figsize=(11.6, 4.0))
fig.subplots_adjust(left=0.13, right=0.995, top=0.98, bottom=0.12)
panel_grid(ax, big=big)
legend_grid(fig, -0.02, big=big)
save(fig, "seeds_fusion_grid_slide", bbox_inches="tight")

# ------------------------------------------------------------------ each swap read alone
REPLACES = {"nt500m": "NT v2 100M", "hyenadna": "NT v2 100M", "rinalmo": "RNA-FM",
            "mrnafm": "RNA-FM", "calm": "RNA-FM", "esm2_35m": "ESM-2 8M",
            "esm2_150m": "ESM-2 8M", "protbert": "ESM-2 8M"}


def panel_alone(axes, big=1.0):
    """Each replacement read alone (filled) against the original it replaces (open).

    Both scores come from this cohort's own fits, so the pair in each row shares its
    configuration, its machine and its three seeds.
    """
    order = SWAPS[::-1]
    for ax, (b, name, _) in zip(axes, BENCH):
        for yi, (k, _, colour) in enumerate(order):
            r = mean[(b, k, "replacement single vs original single")]
            ax.scatter([r["second_score"]], [yi], s=26 * big, facecolor=SURFACE,
                       edgecolor=MUTED, linewidth=1.0, zorder=3)
            ax.scatter([r["first_score"]], [yi], s=26 * big, color=colour, zorder=3)
            ax.plot([r["second_score"], r["first_score"]], [yi, yi], color=colour, lw=1.0,
                    alpha=0.55, zorder=2)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([])
        ax.set_title(name, fontsize=8.6 * big)
        ax.grid(axis="x"); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticklabels([f"{lab}  (for {REPLACES[k]})" for k, lab, _ in order],
                            fontsize=7.4 * big)


fig, axes = plt.subplots(1, 4, figsize=(7.6, 3.1), gridspec_kw={"wspace": 0.12})
fig.subplots_adjust(left=0.235, right=0.995, top=0.86, bottom=0.14)
panel_alone(axes)
fig.legend(handles=[Line2D([], [], color=MUTED, marker="o", ms=5, mfc=INK, mec=INK, lw=0,
                           label="the replacement, read alone"),
                    Line2D([], [], color=MUTED, marker="o", ms=5, mfc=SURFACE, mec=MUTED, lw=0,
                           label="the encoder it replaces, read alone")],
           loc="lower center", bbox_to_anchor=(0.6, -0.02), ncol=2, fontsize=7.2,
           handlelength=1.2, columnspacing=1.8)
save(fig, "seeds_encoder_alone", bbox_inches="tight")

big = 1.25
fig, axes = plt.subplots(1, 4, figsize=(11.6, 4.0), gridspec_kw={"wspace": 0.12})
fig.subplots_adjust(left=0.2, right=0.995, top=0.88, bottom=0.14)
panel_alone(axes, big=big)
fig.legend(handles=[Line2D([], [], color=MUTED, marker="o", ms=6, mfc=INK, mec=INK, lw=0,
                           label="the replacement, read alone"),
                    Line2D([], [], color=MUTED, marker="o", ms=6, mfc=SURFACE, mec=MUTED, lw=0,
                           label="the encoder it replaces, read alone")],
           loc="lower center", bbox_to_anchor=(0.6, -0.02), ncol=2, fontsize=8.6,
           handlelength=1.2, columnspacing=1.8)
save(fig, "seeds_encoder_alone_slide", bbox_inches="tight")

# ------------------------------------------------------------------ the operation question
CONTRASTS = [("cross vs concat", "cross-attention minus concatenation", CROSS, -0.17),
             ("mil vs concat", "MIL gated minus concatenation", GATED, 0.17)]
fig, axes = plt.subplots(1, 4, figsize=(7.6, 3.55), gridspec_kw={"wspace": 0.10})
fig.subplots_adjust(left=0.115, right=0.995, top=0.76, bottom=0.215)
order = SWAPS[::-1]
for ax, (b, name, unit) in zip(axes, BENCH):
    counts = {c: {"ahead": 0, "tie": 0, "behind": 0} for c, *_ in CONTRASTS}
    for yi, (k, _, _) in enumerate(order):
        for comp, _, colour, dy in CONTRASTS:
            r = mean[(b, k, comp)]
            v = verdict(r)
            counts[comp][v] += 1
            ax.plot([r["ci_low"], r["ci_high"]], [yi + dy, yi + dy], color=colour, lw=1.1,
                    solid_capstyle="butt", zorder=2)
            ax.scatter([r["difference"]], [yi + dy], s=22, zorder=3, color=SURFACE if v == "tie" else colour,
                       edgecolor=colour, linewidth=1.0)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    for yb in (5.5, 2.5):
        ax.axhline(yb, color=AXIS, lw=0.6, ls=(0, (3, 2)))
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_yticks(range(len(order)))
    ax.set_title(name, pad=27)
    ax.set_xlabel(unit, fontsize=7.0)
    ax.grid(axis="x"); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    c, g = counts["cross vs concat"], counts["mil vs concat"]
    ax.text(0.0, 1.02, f"cross: {c['ahead']} ahead, {c['tie']} unresolved, {c['behind']} behind\n"
                        f"gated: {g['ahead']} ahead, {g['tie']} unresolved, {g['behind']} behind",
            transform=ax.transAxes, fontsize=6.5, color=INK2, va="bottom", linespacing=1.35)
axes[0].set_yticklabels([lab for _, lab, _ in order], fontsize=7.4)
for ax in axes[1:]:
    ax.set_yticklabels([])
handles = [Line2D([], [], color=c, marker="o", ms=5, mfc=c, mec=c, lw=1.1, label=lab) for _, lab, c, _ in CONTRASTS]
handles.append(Line2D([], [], color=MUTED, marker="o", ms=5, mfc=SURFACE, mec=MUTED, lw=0,
                      label="open marker: difference unresolved"))
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.0), ncol=3, fontsize=7.2,
           handlelength=1.6, columnspacing=1.6)
save(fig, "seeds_operation")
print("seeds_encoder_alone, seeds_encoder_alone_slide, seeds_four_gains, "
      "seeds_fusion_grid, seeds_fusion_grid_slide, seeds_operation")
