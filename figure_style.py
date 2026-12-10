"""Shared publication rendering settings; no experiment data or outcomes."""
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent/'results'/'application_figures'
OUT.mkdir(parents=True,exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymupdf

BLUE = "#0072B2"
ORANGE = "#D55E00"
NEUTRAL = "#606B78"
INK = "#20252B"
GRAY = "#67717B"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": .65, "lines.linewidth": 1.35, "lines.markersize": 4,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "mathtext.fontset": "dejavusans",
})

STYLES = {
    "neutral": {"label": "Neutral + learn", "color": NEUTRAL,
                "linestyle": (0, (5, 2)), "marker": "o", "markerfacecolor": "white"},
    "frozen": {"label": "Frozen estimate", "color": BLUE,
               "linestyle": (0, (4, 1.5, 1, 1.5)), "marker": "^", "markerfacecolor": "white"},
    "learned": {"label": "Estimated + learn", "color": ORANGE,
                  "linestyle": "-", "marker": "s", "markerfacecolor": ORANGE},
}

def clean(ax, axis="y"):
    ax.grid(axis=axis, color="#DCE1E6", linewidth=.55)
    ax.tick_params(length=3, width=.6, pad=2)

def save(fig, stem):
    path = OUT / f"{stem}.pdf"
    fig.savefig(path, metadata={"Title": stem.replace("_", " "),
        "Creator": "create_application_figures.py",
        "Subject": "Application-study paired-seed simulation results"})
    plt.close(fig)
    with pymupdf.open(path) as doc:
        assert len(doc) == 1
        assert not doc[0].get_images(), "Publication PDF must remain vector"
        doc[0].get_pixmap(matrix=pymupdf.Matrix(3,3), alpha=False).save(OUT/f"{stem}_preview.png")
        rect = doc[0].rect
        print(f"{stem}: {rect.width / 72:.2f} x {rect.height / 72:.2f} in", flush=True)

