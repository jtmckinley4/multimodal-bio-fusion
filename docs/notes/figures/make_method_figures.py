"""Two method figures: how the three-seed cohort is built, and what the gate controls change.

    python make_method_figures.py <output dir>

  seed_protocol   what 504 fits are, and how a comparison and its interval are formed
  gate_controls   where each gate's weight applies, and the parameter count of each arm

Parameter counts are computed from the control models themselves at the gate panel's own
settings (projection width 600, scorer width 100, tanh projections, no normalization) with the
original encoders' token widths, not quoted from a document. Set SLIDE_BG to render on the
deck's canvas colour.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

DNA, RNA, PROT = "#2a78d6", "#1baf7a", "#eb6834"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SURFACE = os.environ.get("SLIDE_BG", "#fcfcfb")
CARD, EDGE, GOLD = "#ffffff", "#dedcd4", "#f0d79a"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
    "pdf.fonttype": 42,
})
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
MODALITIES = [("DNA", DNA), ("RNA", RNA), ("protein", PROT)]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def card(ax, x, y, w, h, *, fill=CARD, edge=EDGE, lw=0.9, radius=0.03):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=fill, edgecolor=edge, linewidth=lw))


def arrow(ax, start, end, *, color=MUTED, lw=0.9, style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=7,
                                 color=color, linewidth=lw, shrinkA=0, shrinkB=0))


def text(ax, x, y, s, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("color", INK)
    ax.text(x, y, s, **kw)


# ============================================================ the three-seed cohort
fig, ax = plt.subplots(figsize=(9.2, 3.0))
ax.set_xlim(0, 124)
ax.set_ylim(0, 42)
ax.axis("off")

COLUMNS = [(0, 26, "One configuration"), (34, 30, "Three independent fits"),
           (72, 24, "One comparison"), (102, 22, "Its interval")]
for x, w, title in COLUMNS:
    text(ax, x, 39.4, title, ha="left", fontsize=9.2, fontweight="bold")

card(ax, 0, 21, 26, 15)
text(ax, 13, 31.6, "benchmark, encoder swap,", fontsize=7.6, color=INK2)
text(ax, 13, 28.8, "fusion head", fontsize=7.6, color=INK2)
text(ax, 13, 24.6, "42 of these per benchmark,", fontsize=7.6, fontweight="bold")
text(ax, 13, 22.6, "per seed", fontsize=7.6, fontweight="bold")

for index in range(3):
    y = 30.5 - index * 5.4
    card(ax, 34, y, 30, 4.4)
    text(ax, 38.8, y + 2.2, f"seed {index}", fontsize=7.6, fontweight="bold")
    ax.plot([43.6, 43.6], [y + 0.5, y + 3.9], color=EDGE, lw=0.8)
    text(ax, 45.2, y + 2.2, "trained head, saved predictions", fontsize=6.4, color=INK2,
         ha="left")
    arrow(ax, (26.4, 28.5), (33.6, y + 2.2))
text(ax, 49, 15.6, "same data, same recipe; only the random initialization\nand batch order differ",
     fontsize=7, color=MUTED, linespacing=1.35)

card(ax, 72, 21, 24, 15)
text(ax, 84, 32.0, "fusion minus its reference,", fontsize=7.4, color=INK2)
text(ax, 84, 29.4, "on the same test rows", fontsize=7.4, color=INK2)
text(ax, 84, 25.6, "score is the mean of", fontsize=7.4, fontweight="bold")
text(ax, 84, 23.6, "the three fits", fontsize=7.4, fontweight="bold")
for index in range(3):
    arrow(ax, (64.4, 32.7 - index * 5.4), (71.6, 28.5))

card(ax, 102, 21, 22, 15)
text(ax, 113, 32.0, "resample test-sequence", fontsize=7.4, color=INK2)
text(ax, 113, 29.4, "groups, 2,000 draws", fontsize=7.4, color=INK2)
text(ax, 113, 25.6, "both arms resampled", fontsize=7.4, fontweight="bold")
text(ax, 113, 23.6, "together, so it is paired", fontsize=7.4, fontweight="bold")
arrow(ax, (96.4, 28.5), (101.6, 28.5))

text(ax, 0, 11.4, "The cohort", ha="left", fontsize=7.6, color=MUTED, fontstyle="italic")
card(ax, 0, 1.6, 124, 8.0, fill=SURFACE, edge=AXIS, lw=0.8)
pieces = [("42", "fits per benchmark\nper seed", 12), ("4", "benchmarks", 36),
          ("3", "seeds", 56), ("504", "fits on Newton,\n14 to 16 November", 80),
          ("96", "fusion-versus-single\ncomparisons", 108)]
for value, label, x in pieces:
    text(ax, x, 7.2, value, fontsize=13, fontweight="bold")
    text(ax, x, 3.6, label, fontsize=6.9, color=INK2, linespacing=1.3)
for x in (24, 46, 68, 94):
    ax.plot([x, x], [2.6, 8.6], color=AXIS, lw=0.7)
save(fig, "seed_protocol")

# ============================================================ what each gate changes
# Counted from the models at the gate panel's settings; see this file's docstring.
VARIANTS = [
    ("Sequence gate, softmax", "one weight per modality,\nweights compete and sum to one",
     "sequence", True, "1,245,701", "the published head,\nand the one that collapses"),
    ("Joint sequence gate, sigmoid", "one weight per modality,\nindependent, no competition",
     "sequence", False, "890,403", "new: the position gate's structure,\nread over the whole sequence"),
    ("Position gate, sigmoid", "one weight per modality\nat every codon, independent",
     "position", False, "890,403", "the plan's step 4 design,\nmatched to the gate on its left"),
    ("Ungated control", "no weights at all;\na low-rank mixer instead",
     "none", False, "1,245,750", "every stream kept and mixed:\nwhat a gate has to beat"),
]
fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.95))
fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.04, wspace=0.30)
for ax, (title, how, kind, competing, count, note) in zip(axes, VARIANTS):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, fontsize=8.2, fontweight="bold", color=INK, pad=9)
    text(ax, 5, 9.1, how, fontsize=6.6, color=INK2, linespacing=1.3)
    for row, (name, colour) in enumerate(MODALITIES):
        y = 6.4 - row * 1.45
        text(ax, 0.9, y, name, fontsize=6.6, color=colour, ha="right", fontweight="bold")
        for position in range(5):
            x = 1.4 + position * 1.55
            ax.add_patch(Rectangle((x, y - 0.42), 1.25, 0.84, facecolor=CARD,
                                   edgecolor=EDGE, lw=0.7))
        if kind == "sequence":
            ax.add_patch(Circle((9.35, y), 0.34, facecolor=GOLD if competing else CARD,
                                edgecolor=colour, lw=1.1, zorder=3))
        elif kind == "position":
            for position in range(5):
                ax.add_patch(Circle((2.02 + position * 1.55, y + 0.62), 0.16,
                                    facecolor=CARD, edgecolor=colour, lw=0.9, zorder=3))
    if kind == "sequence" and competing:
        ax.plot([9.9, 9.9], [3.3, 6.5], color=MUTED, lw=0.8)
        for end in (3.3, 6.5):
            ax.plot([9.6, 9.9], [end, end], color=MUTED, lw=0.8)
    text(ax, 5.0, 1.85, note, fontsize=6.4, color=MUTED, linespacing=1.35, wrap=True)
    text(ax, 5.0, 0.5, f"{count} parameters", fontsize=7.4, color=INK, fontweight="bold")
handles = [Line2D([], [], marker="o", ms=6, mfc=GOLD, mec=MUTED, lw=0, label="competing weight"),
           Line2D([], [], marker="o", ms=6, mfc=CARD, mec=MUTED, lw=0, label="independent weight"),
           Line2D([], [], marker="s", ms=6, mfc=CARD, mec=EDGE, lw=0, label="one codon's features")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3,
           frameon=False, fontsize=7, handlelength=1.2, columnspacing=2.0,
           labelcolor=INK2)
save(fig, "gate_controls")
print("seed_protocol, gate_controls")
