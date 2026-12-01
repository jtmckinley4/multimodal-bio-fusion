"""Figures for the Newton controlled studies (November 19 to 24) and the first partner panel.

Every value is read from a saved result file under Code/stage4/results; nothing is typed in.

  newton_grouped_stability  grouped mRNA stability: each head and the encoder swap, with intervals
  newton_gate_study         what the gated head keeps, and what each design change buys
  newton_anchor_attention   anchor-preserving attention arms against the best single encoder
  newton_anchor_correction  correcting the best single encoder, beside the two sham controls
  newton_ernie_swaps        RNAErnie and ERNIE-RNA against RiNALMo on E. coli, seed by seed
  partner_panel_rpi2241     the six partner arms on rpi2241's three splits, with the degree baseline
  ecoli_rna_followup        four RNA encoders on E. coli: each alone, and what each fusion head adds
  partner_panel_rpi2241_newton  the six partner arms on rpi2241 at three seeds, fitted on Newton

Intervals are 95% paired bootstraps over exact-sequence groups with the three seeds averaged inside
each draw, as saved by the reports. A filled marker means the interval excludes zero.

    python make_newton_figures.py <repository root> <output dir>
"""
import glob
import json
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DNA, RNA, PROT = "#2a78d6", "#1baf7a", "#eb6834"
CROSS, GATED = "#7a4fb5", "#c98a12"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", os.environ.get("SLIDE_BG", "#fcfcfb")
PAIR, SINGLE = "#3d3c39", "#c9c7c0"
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

ROOT, OUT = sys.argv[1], sys.argv[2]
R = os.path.join(ROOT, "Code", "stage4", "results")
os.makedirs(OUT, exist_ok=True)


def load(*parts):
    path = os.path.join(R, *parts)
    if any(ch in path for ch in "*?"):
        found = sorted(glob.glob(path))
        assert len(found) == 1, (path, found)
        path = found[0]
    with open(path) as handle:
        return json.load(handle)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def resolved(lo, hi):
    return lo > 0 or hi < 0


def mark(ax, y, d, lo, hi, color, size=5.5):
    ax.plot([lo, hi], [y, y], color=color, lw=1.7, solid_capstyle="butt", zorder=2)
    ax.plot([d], [y], "o", ms=size, mfc=color if resolved(lo, hi) else SURFACE,
            mec=color, mew=1.4, zorder=3)


def zero(ax):
    ax.axvline(0, color=INK2, lw=0.9, zorder=1)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def rows_axis(ax, labels):
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.5, -0.6)
    ax.tick_params(axis="y", length=0)


filled_open = [Line2D([], [], marker="o", ls="", mfc=INK2, mec=INK2, label="interval excludes zero"),
               Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=INK2, label="interval crosses zero")]

# ------------------------------------------------------------------ 1. grouped stability
g = load("grouped_stability_v1", "reports", "mrna_stability__*.json")
gs = {r["comparison"]: r for r in g["analysis"]["seed_summary"]}
spec = [
    ("mRNA-FM alone minus RNA-FM alone", "mRNA-FM single vs RNA-FM single", RNA),
    (None, "BioLangFusion's encoders: head minus ESM-2 alone", None),
    ("concatenation", "concat vs selected single (original)", INK2),
    ("gated head", "mil vs selected single (original)", GATED),
    ("cross-attention", "cross vs selected single (original)", CROSS),
    (None, "mRNA-FM in the RNA slot: head minus mRNA-FM alone", None),
    ("concatenation", "concat vs selected single (mrnafm)", INK2),
    ("gated head", "mil vs selected single (mrnafm)", GATED),
    ("cross-attention", "cross vs selected single (mrnafm)", CROSS),
]
fig, ax = plt.subplots(figsize=(6.4, 3.3))
labels = []
for y, (label, key, color) in enumerate(spec):
    if label is None:
        labels.append("")
        ax.text(-0.115, y, key, fontsize=7.5, fontweight="bold", color=INK, va="center", ha="left")
        continue
    r = gs[key]
    mark(ax, y, r["difference"], r["ci_low"], r["ci_high"], color)
    ax.text(r["ci_high"] + 0.003, y, f"{r['difference']:+.3f}", fontsize=7, color=INK2, va="center")
    labels.append(label)
rows_axis(ax, labels)
zero(ax)
ax.set_xlim(-0.115, 0.115)
ax.set_xlabel("Spearman difference on 3,496 test rows in 1,687 sequence groups")
ax.set_title("Grouped mRNA stability: the encoder swap resolves, no head beats its best single encoder")
ax.legend(handles=filled_open, loc="lower right", fontsize=7)
save(fig, "newton_grouped_stability")

# ------------------------------------------------------------------ 2. gate study
dist = load("gate_diagnostics_v1", "reports", "gate-distributions-v3.json")["summary"]
cmp_ = load("gate_diagnostics_v1", "reports", "three-seed-comparison-v4.json")
gates = {}
for r in dist:
    if (r["quantity"] == "gates" and r["benchmark"] == "cov_vac_degradation"
            and r["bundle"] == "original" and r["model"] in ("mil_entropy", "sequence_sigmoid")):
        gates.setdefault((r["model"], r["modality"]), []).append(r["median"])
intervals = {(p["comparison"], p["benchmark"], p["bundle"]): p for p in cmp_["paired_intervals"]}
contrasts = [("Sigmoid minus softmax\n(removes competition)", "sequence_sigmoid minus mil_no_entropy"),
             ("Without minus with\nthe entropy term", "mil_no_entropy minus mil_entropy"),
             ("Per codon minus\nper sequence", "position_sigmoid minus joint_sequence_sigmoid"),
             ("Per-codon gate minus\nsame-size ungated control", "position_sigmoid minus position_residual_control")]

fig = plt.figure(figsize=(7.6, 3.0))
panel = {0: [0.06, 0.24, 0.25, 0.64], 1: [0.535, 0.24, 0.205, 0.64], 2: [0.775, 0.24, 0.205, 0.64]}
ax = fig.add_axes(panel[0])
mods = [("dna", "DNA", DNA), ("rna", "RNA-FM", RNA), ("prot", "protein", PROT)]
for i, (m, name, color) in enumerate(mods):
    for j, (model, shade) in enumerate((("mil_entropy", 0.35), ("sequence_sigmoid", 1.0))):
        vals = gates[(model, m)]
        x = i + (j - 0.5) * 0.38
        ax.bar(x, np.mean(vals), width=0.34, color=color, alpha=shade, edgecolor=color, lw=0.8)
        ax.plot([x] * len(vals), vals, "o", ms=2.6, color=INK, zorder=3)
ax.set_xticks(range(3))
ax.set_xticklabels([m[1] for m in mods])
ax.set_ylim(0, 1.05)
ax.set_ylabel("gate weight (median over test sequences)")
ax.set_title("(a) Gate weights, CoV-Vac")
ax.legend(handles=[Patch(facecolor=INK2, alpha=0.35, label="softmax, as published"),
                   Patch(facecolor=INK2, label="sigmoid")], loc="upper center", fontsize=7,
          bbox_to_anchor=(0.5, -0.12), ncol=2)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.grid(axis="y")
ax.set_axisbelow(True)

for k, (bench, title, unit, scale) in enumerate(
        (("cov_vac_degradation", "(b) CoV-Vac: each change", "Spearman difference", 1),
         ("ecoli_proteins", "(c) E. coli: each change", "accuracy difference (points)", 100))):
    ax = fig.add_axes(panel[k + 1])
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    for y, (label, key) in enumerate(contrasts):
        for off, bundle, color in ((-0.14, "original", INK2), (0.14, "mrnafm", RNA)):
            p = intervals[(key, bench, bundle)]
            mark(ax, y + off, p["difference"] * scale, p["ci_low"] * scale, p["ci_high"] * scale, color, 5)
    rows_axis(ax, [c[0] for c in contrasts])
    if k == 1:
        ax.set_yticklabels([])
    zero(ax)
    ax.set_xlabel(unit)
    ax.set_title(title)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, label="BioLangFusion's encoders"),
                    Line2D([], [], marker="o", ls="", color=RNA, label="mRNA-FM in the RNA slot")] + filled_open,
           loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.06))
save(fig, "newton_gate_study")

# ------------------------------------------------------------------ 3. anchor attention
att = load("anchor_cross_attention_v1", "reports", "three-seed-comparison-v3.json")
ai = {(p["comparison"], p["benchmark"], p["bundle"]): p for p in att["paired_intervals"]}
arms = [("projected anchor alone", "anchor_only"), ("same-size mixer, no attention", "anchor_concat_control"),
        ("attention, no skip", "attention_ordinary"), ("attention with skip", "attention_skip"),
        ("skip with sequence gate", "attention_sequence_sigmoid"), ("skip with position gate", "attention_position_sigmoid")]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True, gridspec_kw={"wspace": 0.12})
for ax, (bench, title, unit, scale) in zip(axes, (
        ("cov_vac_degradation", "(a) CoV-Vac: every arm below", "Spearman difference", 1),
        ("ecoli_proteins", "(b) E. coli: gains with the paper's encoders", "accuracy difference (points)", 100))):
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    for y, (label, key) in enumerate(arms):
        for off, bundle, color in ((-0.14, "original", INK2), (0.14, "mrnafm", RNA)):
            p = ai[(f"{key} minus selected_single", bench, bundle)]
            mark(ax, y + off, p["difference"] * scale, p["ci_low"] * scale, p["ci_high"] * scale, color, 5)
    rows_axis(ax, [a[0] for a in arms])
    zero(ax)
    ax.set_xlabel(unit)
    ax.set_title(title)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, label="BioLangFusion's encoders"),
                    Line2D([], [], marker="o", ls="", color=RNA, label="mRNA-FM in the RNA slot")] + filled_open,
           loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.55, -0.13))
fig.text(0.5, 1.02, "Each arm minus the best single encoder; zero is the best single encoder",
         ha="center", fontsize=8, color=INK2)
save(fig, "newton_anchor_attention")

# ------------------------------------------------------------------ 4. anchor correction
corr = {}
for path in glob.glob(os.path.join(R, "anchor_correction", "*", "analyses", "seed-summary-*.json")):
    d = json.load(open(path))
    corr[d["identity"]["benchmark"]] = d
configs = [("CoV-Vac", "cov_vac_degradation", "original", "dna+prot", "RNA-FM corrected by DNA + protein"),
           ("CoV-Vac", "cov_vac_degradation", "mrnafm", "dna+rna", "ESM-2 corrected by DNA + RNA"),
           ("Stability, grouped", "mrna_stability", "original", "rna", "ESM-2 corrected by RNA"),
           ("Stability, grouped", "mrna_stability", "mrnafm", "dna+prot", "mRNA-FM corrected by DNA + protein"),
           ("Fungal", "fungal_expression", "original", "rna+prot", "NT corrected by RNA + protein"),
           ("Fungal", "fungal_expression", "mrnafm", "dna+prot", "mRNA-FM corrected by DNA + protein")]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
labels = []
for y, (bench_label, bench, bundle, streams, how) in enumerate(configs):
    d = corr[bench]
    means = {r["model"]: r["mean"] for r in d["analysis"]["summary"] if r["bundle"] == bundle}
    anchor = means["anchor"]
    rows = {r["comparison"]: r for r in d["analysis"]["paired"][bundle]["seed_summary"]}
    p = rows[f"{streams}/textcnn: correction vs anchor"]
    for sham, marker in (("row_shuffle_v1", "s"), ("random", "^")):
        ax.plot([means[f"{streams}/{sham}/textcnn"] - anchor], [y], marker, ms=4.2, mfc=SURFACE,
                mec=MUTED, mew=1.0, zorder=2)
    mark(ax, y, p["difference"], p["ci_low"], p["ci_high"], INK2)
    ax.text(max(p["ci_high"], 0.0) + 0.003, y, f"{p['difference']:+.3f}", fontsize=7, color=INK2, va="center")
    labels.append(f"{bench_label}: {how}")
rows_axis(ax, labels)
zero(ax)
ax.set_xlabel("Spearman difference from the anchor (the best single encoder)")
ax.set_title("Correcting the best single encoder helps where it is weak, and beats both shams")
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, label="real corrector, with interval"),
                   Line2D([], [], marker="s", ls="", mfc=SURFACE, mec=MUTED, label="sham: shuffled rows"),
                   Line2D([], [], marker="^", ls="", mfc=SURFACE, mec=MUTED, label="sham: random features")],
          loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.4, -0.32))
save(fig, "newton_anchor_correction")

# ------------------------------------------------------------------ 5. ERNIE swaps
er = load("newton_ecoli_ernie", "local_analyses", "ecoli_ernie_three_seed.json")
names = {"rinalmo": "RiNALMo\n(reference)", "rnaernie": "RNAErnie", "ernierna": "ERNIE-RNA"}
colors = {"rinalmo": INK2, "rnaernie": RNA, "ernierna": DNA}
fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, head in zip(axes, ("MIL gated", "Concatenation")):
    rows = [r for r in er["rows"] if r["head"] == head]
    ref = next(r for r in rows if r["rna_encoder"] == "rinalmo")["mean_accuracy_percent"]
    ax.axhline(ref, color=INK2, lw=0.8, ls="--", zorder=1)
    for x, r in enumerate(rows):
        vals = [s["test_accuracy"] * 100 for s in r["seeds"]]
        c = colors[r["rna_encoder"]]
        ax.plot([x - 0.12, x, x + 0.12], vals, "o", ms=3.6, color=c, alpha=0.75, zorder=3)
        ax.plot([x - 0.26, x + 0.26], [r["mean_accuracy_percent"]] * 2, color=c, lw=2.4, zorder=4)
        ax.text(x + 0.3, r["mean_accuracy_percent"], f"{r['mean_accuracy_percent']:.1f}",
                fontsize=7, color=INK2, va="center")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([names[r["rna_encoder"]] for r in rows])
    ax.set_xlim(-0.5, len(rows) - 0.2)
    ax.set_title("Gated head" if head == "MIL gated" else "Concatenation")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("E. coli accuracy (%), 712 test rows")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=MUTED, label="one training seed"),
                    Line2D([], [], color=MUTED, lw=2.4, label="three-seed mean"),
                    Line2D([], [], color=INK2, lw=0.8, ls="--", label="RiNALMo mean")],
           loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.1))
save(fig, "newton_ernie_swaps")

# ------------------------------------------------------------------ 6. partner panel
arms = [("cross_attention", "cross-attention", True), ("bilinear", "bilinear", True),
        ("concat", "concatenation", True), ("interleaved_mamba", "interleaved Mamba", True),
        ("left_only", "RNA alone", False), ("right_only", "protein alone", False)]
splits = [("held_out_both", "(a) Both held out"), ("held_out_left", "(b) RNAs held out"),
          ("held_out_right", "(c) Proteins held out")]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True, gridspec_kw={"wspace": 0.1})
for ax, (split, title) in zip(axes, splits):
    degree = None
    for y, (key, label, pair) in enumerate(arms):
        d = load("partner_tasks", "rpi2241", split, f"{key}__seed0.json")
        auc = d["result"]["test"]["auroc"]
        degree = d["controls"]["degree"]["auroc"]
        ax.barh(y, auc - 0.4, left=0.4, height=0.62, color=PAIR if pair else SINGLE)
        ax.text(auc + 0.006, y, f"{auc:.3f}", fontsize=7, color=INK2, va="center")
    ax.axvline(degree, color=PROT, lw=1.2, ls="--", zorder=3)
    ax.text(degree, -0.85, f"counting partners\n{degree:.3f}", fontsize=6.5, color=INK2,
            ha="center", va="bottom")
    rows_axis(ax, [a[1] for a in arms])
    ax.set_ylim(len(arms) - 0.5, -1.25)
    ax.set_xlim(0.4, 0.97)
    ax.set_xlabel("test AUROC")
    ax.set_title(title, pad=22)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
fig.legend(handles=[Patch(color=PAIR, label="reads both molecules"), Patch(color=SINGLE, label="reads one molecule"),
                    Line2D([], [], color=PROT, ls="--", label="degree baseline, reads no sequence")],
           loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.12))
save(fig, "partner_panel_rpi2241")

# ------------------------------------------------------------------ 7. E. coli RNA follow-up
ECOLI = "ecoli_proteins"
FOLLOWUP = [
    ("rinalmo", "RiNALMo", ("newton_h100_seeds012", "outputs", "phaseB"), ("newton_h100_seeds012", "outputs", "phaseB")),
    ("rnaernie", "RNAErnie", ("newton_ecoli_ernie", "outputs", "ecoli_ernie_singles", "phaseB"),
     ("newton_ecoli_ernie", "outputs", "ecoli_ernie", "phaseB")),
    ("ernierna", "ERNIE-RNA", ("newton_ecoli_ernie", "outputs", "ecoli_ernie_singles", "phaseB"),
     ("newton_ecoli_ernie", "outputs", "ecoli_ernie", "phaseB")),
    ("nucleicbert", "NucleicBERT", ("newton_ecoli_nucleicbert", "outputs", "ecoli_nucleicbert", "phaseB"),
     ("newton_ecoli_nucleicbert", "outputs", "ecoli_nucleicbert", "phaseB")),
]
HEADS = [("mil__lambda0.01", "gated", GATED), ("concat__lambda0.0", "concatenation", PAIR)]


def ecoli_accuracy(root, encoder, tag):
    """Three test accuracies, in percent, for one predictor of one RNA encoder."""
    values = []
    for seed in (0, 1, 2):
        d = load(*root, ECOLI, encoder, f"{ECOLI}__{tag}__ch100__equation__seed{seed}.json")
        assert len(d["test_prediction"]) == 712 and d["config"]["seed"] == seed
        values.append(100 * d["test_score"])
    return np.array(values)


mrnafm = ecoli_accuracy(("newton_h100_seeds012", "outputs", "phaseB"), "mrnafm", "unimodal-rna__lambda0.0").mean()
fig, ax = plt.subplots(figsize=(6.2, 3.1))
labels, y = [], 0
for encoder, name, single_root, fused_root in FOLLOWUP:
    alone = ecoli_accuracy(single_root, encoder, "unimodal-rna__lambda0.0")
    for tag, head, color in HEADS:
        fused = ecoli_accuracy(fused_root, encoder, tag)
        ax.plot([alone.mean(), fused.mean()], [y, y], color=color, lw=1.6, zorder=2)
        ax.plot(fused, [y] * 3, "o", ms=3.2, color=color, alpha=0.45, zorder=3)
        ax.plot([alone.mean()], [y], "o", ms=6, mfc=SURFACE, mec=RNA, mew=1.5, zorder=4)
        ax.plot([fused.mean()], [y], "o", ms=6, color=color, zorder=5)
        ax.text(64.9, y, f"{fused.mean():.1f}  (+{(fused - alone).mean():.1f})", fontsize=7,
                color=INK2, va="center", ha="right")
        labels.append(f"{name}, {head}")
        y += 1
    y += 0.55
positions = [i + 0.55 * (i // 2) for i in range(len(labels))]
ax.axvline(mrnafm, color=RNA, lw=1.0, ls="--", zorder=1)
ax.text(mrnafm, -0.75, f"mRNA-FM alone {mrnafm:.1f}", fontsize=6.8, color=INK2, ha="center", va="bottom")
ax.set_yticks(positions)
ax.set_yticklabels(labels)
ax.set_ylim(positions[-1] + 0.6, -0.7)
ax.tick_params(axis="y", length=0)
ax.set_xlim(49.5, 65.0)
ax.set_xticks(range(50, 63, 2))
ax.text(64.9, -0.75, "fused  (gain)", fontsize=6.8, color=INK2, ha="right", va="bottom")
ax.set_xlabel("E. coli accuracy (%), 712 test rows, three-seed mean")
ax.grid(axis="x")
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=RNA, mew=1.5, label="RNA encoder alone"),
                    Line2D([], [], marker="o", ls="-", color=GATED, label="fused, gated head"),
                    Line2D([], [], marker="o", ls="-", color=PAIR, label="fused, concatenation"),
                    Line2D([], [], marker="o", ls="", ms=3.2, color=MUTED, label="one seed")],
           loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.08))
save(fig, "ecoli_rna_followup")

# ------------------------------------------------------------------ 8. partner panel, three seeds on Newton
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True, gridspec_kw={"wspace": 0.1})
for ax, (split, title) in zip(axes, splits):
    degree = None
    for y, (key, label, pair) in enumerate(arms):
        fits = [load("partner_tasks_newton", "rpi2241", split, f"{key}__seed{seed}.json") for seed in (0, 1, 2)]
        assert [d["result"]["config"]["seed"] for d in fits] == [0, 1, 2]
        scores = np.array([d["result"]["test"]["auroc"] for d in fits])
        degree = fits[0]["controls"]["degree"]["auroc"]
        ax.barh(y, scores.mean() - 0.4, left=0.4, height=0.62, color=PAIR if pair else SINGLE)
        ax.plot(scores, [y] * 3, "o", ms=2.6, mfc=SURFACE, mec=INK2, mew=0.6, zorder=4)
        ax.text(scores.max() + 0.014, y, f"{scores.mean():.3f}", fontsize=7, color=INK2, va="center")
    ax.axvline(degree, color=PROT, lw=1.2, ls="--", zorder=3)
    near_right = degree > 0.7
    ax.text(degree + (-0.012 if near_right else 0.012), -0.85, f"counting partners\n{degree:.3f}",
            fontsize=6.5, color=INK2, ha="right" if near_right else "left", va="bottom")
    rows_axis(ax, [a[1] for a in arms])
    ax.set_ylim(len(arms) - 0.5, -1.25)
    ax.set_xlim(0.4, 0.97)
    ax.set_xlabel("test AUROC")
    ax.set_title(title, pad=22)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
fig.legend(handles=[Patch(color=PAIR, label="reads both molecules, three-seed mean"),
                    Patch(color=SINGLE, label="reads one molecule"),
                    Line2D([], [], marker="o", ls="", ms=2.6, mfc=SURFACE, mec=INK2, mew=0.6, label="one seed"),
                    Line2D([], [], color=PROT, ls="--", label="degree baseline, reads no sequence")],
           loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.12))
save(fig, "partner_panel_rpi2241_newton")
print("wrote eight figures to", OUT)
