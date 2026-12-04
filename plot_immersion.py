"""
plot_immersion.py -- what if the immersion water is replaced by a liquid of the
same index as the tissue (n = 1.36)?

The objective is designed for water between its front lens and the focus.
With water immersion, only the tissue above the focus has the wrong index, so
the aberration grows with depth. With an n = 1.36 immersion liquid the whole
path from the front lens to the focus has the wrong index: the aberration no
longer depends on depth, but it equals that of a tissue layer as thick as the
working distance (here 3 mm). The model assumes a flat front lens; an objective
whose front surface is curved around the focus is less affected.

    python plot_immersion.py        -> output/plots/immersion.png, .svg, .csv
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import psf_core as pc
import plot_common as cm

WD = 3000.0   # working distance (um)


def compute(depths=np.arange(0, 1001, 20.0)):
    rows = []
    for NA in cm.NAS:
        obj = pc.Objective(NA)
        # water immersion: tissue only above the focus
        for T in depths:
            peak, shift, rms = pc.peak_2p_radial(obj, lambda rp: rp.layers([(T, pc.TISSUE)]), pc.TISSUE)
            rows.append([NA, "water immersion", T + shift, peak, rms])
        # n = 1.36 immersion: the whole working distance, independent of depth
        peak, shift, rms = pc.peak_2p_radial(obj, lambda rp: rp.layers([(WD, pc.TISSUE)]), pc.TISSUE)
        for T in depths:
            rows.append([NA, "n = 1.36 immersion", T, peak, rms])
    return rows


def plot(rows):
    cm.style()
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for NA in cm.NAS:
        for case, ls in (("water immersion", "-"), ("n = 1.36 immersion", "--")):
            r = [x for x in rows if x[0] == NA and x[1] == case]
            ax.plot([x[2] for x in r], [x[3] for x in r], ls=ls, color=cm.NA_COLORS[NA])
    flat = [100 * [x for x in rows if x[0] == NA and x[1] == "n = 1.36 immersion"][0][3]
            for NA in cm.NAS]
    flat_txt = ", ".join(f"{v:.1f} %" if v < 10 else f"{v:.0f} %" for v in flat)
    ax.set_xlim(0, 1000); ax.set_ylim(0, 1.02)
    ax.set_xlabel("depth of the focus below the surface (µm)")
    ax.set_ylabel(cm.YLABEL)
    ax.set_title(f"Water vs n = 1.36 immersion, tissue n = 1.36, WD {WD / 1000:g} mm")
    h1 = [Line2D([], [], color=cm.NA_COLORS[NA], label=cm.na_label(NA)) for NA in cm.NAS]
    h2 = [Line2D([], [], color="0.35", ls="-", label="water immersion"),
          Line2D([], [], color="0.35", ls="--",
                 label=f"n = 1.36 immersion (3 mm WD, flat front lens):\n"
                       f"{flat_txt} at NA 0.6, 0.8, 1.0, at any depth")]
    leg = ax.legend(handles=h1, loc="upper right", bbox_to_anchor=(1.0, 0.87), handlelength=1.8)
    ax.add_artist(leg)
    ax.legend(handles=h2, loc="lower left", bbox_to_anchor=(0, -0.42), handlelength=2.4)
    return fig


if __name__ == "__main__":
    rows = compute()
    cm.write_csv("immersion", ["NA", "case", "focus_depth_um", "rel_2p_peak", "rms_waves"], rows)
    cm.save(plot(rows), "immersion")
