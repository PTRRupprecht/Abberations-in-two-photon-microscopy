"""
plot_depth.py -- 2P peak versus imaging depth in brain tissue, water objective.

Tissue has a higher refractive index than the immersion water it replaces, so
focusing deeper adds spherical aberration that grows with depth. Two cases:
  * grey matter throughout (n = 1.36),
  * 200 um of corpus callosum (n = 1.40) on top, grey matter below, as when
    imaging CA1 through a hippocampal window.
The microscope is refocused at every depth; no correction collar. The peak is
relative to an aberration-free focus in the medium the focus lies in. Set
CASES to add other layer thicknesses.

At high NA and strong aberration the focus breaks up into several lobes along
the axis; where the brightest lobe hands over to another one, the curve has a
kink or a small bump (see plot_axial_lobes.py).

    python plot_depth.py            -> output/plots/depth.png, .svg, .csv
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import psf_core as pc
import plot_common as cm

CASES = [("grey matter, n = 1.36", 0.0, "-"),
         ("200 µm corpus callosum (n = 1.40), then n = 1.36", 200.0, "--")]


def branches(T, t_cc):
    """Layers above the nominal focal plane T (um) and the medium at the focus,
    for a focus inside the corpus callosum and for a focus below it.

    With the stage moved by T, a focus at true depth D in a medium of index n_f
    sees the phase  sum_i t_i (kz_i - kz_water) + (D - T) kz_f,  where the
    layer thicknesses t_i add up to T. The last term is a pure defocus, removed
    by refocusing; D = T + focus shift. For a focus below the corpus callosum
    the grey-matter 'layer' is T - t_cc, which may be slightly negative just
    above the boundary: the formula still holds."""
    out = []
    if t_cc > 0:
        out.append(([(T, pc.CORPUS_CALLOSUM)], pc.CORPUS_CALLOSUM, lambda D: D <= t_cc))
    out.append(([(t_cc, pc.CORPUS_CALLOSUM), (T - t_cc, pc.TISSUE)], pc.TISSUE, lambda D: D >= t_cc))
    return out


def compute(depths=np.arange(0, 1001, 10.0)):
    rows = []
    for NA in cm.NAS:
        obj = pc.Objective(NA)
        for label, t_cc, _ in CASES:
            # finer steps around the boundary between corpus callosum and grey matter
            Ts = np.unique(np.concatenate([depths, np.arange(t_cc - 20, t_cc + 10.1, 2.0)]))
            pts = []
            for T in Ts[Ts >= 0]:
                for lay, n_focus, valid in branches(T, t_cc):
                    peak, shift, rms = pc.peak_2p_radial(obj, lambda rp: rp.layers(lay), n_focus)
                    if valid(T + shift):     # keep only a focus that lies in n_focus
                        pts.append([NA, label, T, T + shift, peak, shift, rms])
            rows += sorted(pts, key=lambda r: r[3])
    return rows


def plot(rows):
    cm.style()
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for NA in cm.NAS:
        for label, t_cc, ls in CASES:
            r = [x for x in rows if x[0] == NA and x[1] == label]
            ax.plot([x[3] for x in r], [x[4] for x in r], ls=ls, color=cm.NA_COLORS[NA])
    ax.set_xlim(0, 1000); ax.set_ylim(0, 1.02)
    ax.set_xlabel("depth of the focus below the surface (µm)")
    ax.set_ylabel(cm.YLABEL)
    ax.set_title("Index mismatch with depth, water objective, refocused")
    h1 = [Line2D([], [], color=cm.NA_COLORS[NA], label=cm.na_label(NA)) for NA in cm.NAS]
    h2 = [Line2D([], [], color="0.35", ls=ls, label=label) for label, _, ls in CASES]
    leg = ax.legend(handles=h1, loc="upper right", bbox_to_anchor=(1.0, 0.87), handlelength=1.8)
    ax.add_artist(leg)
    ax.legend(handles=h2, loc="lower left", bbox_to_anchor=(0, -0.48), handlelength=2.4)
    return fig


if __name__ == "__main__":
    rows = compute()
    cm.write_csv("depth", ["NA", "case", "nominal_depth_um", "focus_depth_um", "rel_2p_peak",
                           "focus_shift_um", "rms_waves"], rows)
    cm.save(plot(rows), "depth")
