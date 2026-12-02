"""The paper's color scheme (same values as paper/palette.tex; keep the two in sync).

Method identities are fixed wherever a method appears:
  TPQ          blue (cVQ), circle markers. Filled circle; an open circle is reserved for TPQ trained with its codebook
               kept at the k-means initialization (only in figures that spell this out).
  FSQ          burnt orange (cFSQ), square markers.
  Post-hoc PQ  teal (cPQ), triangle markers.
Graphs: method colors for curves, ink dashed for the 16-bit baseline, GRID for major gridlines.
Diagrams: SURFACE fill for shared stages, CONNECTOR for arrows and outlines; a method-specific stage
gets its method color as outline and tint(color, 0.10) as fill. One FOCUS highlight per figure at most.
"""
from __future__ import annotations

# text and structure
INK = "#20242A"
MUTED = "#56616D"
CONNECTOR = "#697581"
GRID = "#DCE1E6"
SURFACE = "#F2F4F6"
CANVAS = "#FFFFFF"

# emphasis
FOCUS = "#A31F34"
FOCUS_FILL = "#F8E9EC"
NOTE = "#6B5591"
NOTE_FILL = "#F1EDF6"

# method identities
TPQ = "#2468A2"
FSQ = "#B45A12"
POSTHOC_PQ = "#16786F"
MARKER = {"tpq": "o", "fsq": "s", "posthoc": "^"}


def tint(hex_color: str, frac: float = 0.10) -> str:
    """Mix `frac` of the color with white (LaTeX's color!10 is frac=0.10)."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(255 - frac * (255 - c)):02X}" for c in rgb)


RC = {  # matplotlib defaults matching the palette
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": CONNECTOR,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": CANVAS, "figure.facecolor": CANVAS,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
}
