"""Colors for the project reports. Keep review markup separate from plot semantics."""

DNA, RNA, PROT = "#2a78d6", "#1baf7a", "#eb6834"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
PAIR, SINGLE = "#3d3c39", "#c9c7c0"
BASELINE = "#936138"
CONCAT, GATED, CROSS = INK2, "#c98a12", "#7a4fb5"
METHOD_COLORS = {"concat": CONCAT, "gated": GATED, "xattn": CROSS}

# A signed score difference and a decision about its interval are distinct.
# Retain the legend colors named in both reports for categorical intervals.
NEGATIVE, POSITIVE = "#8c2d55", "#00665e"
WIN, LOSS, TIE = "#cfe1f5", "#f7d6c6", "#f1f0ec"
ABOVE_ZERO = "#234f87"
DIVERGING = [NEGATIVE, "#df96b2", "#fbfaf7", "#7fcdbb", POSITIVE]
SEQUENTIAL = ["#fafafa", "#d6d8dd", "#aeb3be", "#808899", "#505b70", "#192438"]


def cell_text(rgb):
    """Choose the higher-contrast text for both extremes of a signed heatmap."""
    def linear(x):
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    luminance = sum(w * linear(c) for w, c in zip((0.2126, 0.7152, 0.0722), rgb))
    return "white" if luminance < 0.179 else "#000000"
