"""plot_common.py -- shared style and output helpers for the plot scripts."""
from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAS = (0.6, 0.8, 1.0)
# one hue, light to dark with increasing NA
NA_COLORS = {0.6: "#74a9cf", 0.8: "#2b6cb0", 1.0: "#08244f"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "plots")
YLABEL = "2P peak (relative to no aberration)"


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.titlelocation": "left", "axes.titleweight": "normal",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "lines.linewidth": 1.6,
        "svg.fonttype": "none",            # keep text editable in the SVG
    })


def na_label(NA: float) -> str:
    return f"NA {NA:.1f}"


def save(fig, name: str):
    """Write name.png (200 dpi) and name.svg into output/plots."""
    os.makedirs(OUT, exist_ok=True)
    for ext, kw in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", **kw)


def write_csv(name: str, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
