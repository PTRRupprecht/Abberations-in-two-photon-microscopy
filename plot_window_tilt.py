"""
plot_window_tilt.py -- 2P peak versus tilt of a cranial window.

A 170 um glass window (n = 1.51), with the correction collar set for 170 um of
glass, tilted about the y axis. Tilt adds mostly coma and some astigmatism and
moves the focus sideways. The brightest point is searched in 3D because coma
moves it off the axis.

    python plot_window_tilt.py      -> output/plots/window_tilt.png, .svg, .csv
"""
import numpy as np
import matplotlib.pyplot as plt

import psf_core as pc
import plot_common as cm

GLASS_UM = 170.0


def compute(tilts=np.arange(0, 10.01, 0.25)):
    rows = []
    for NA in cm.NAS:
        obj = pc.Objective(NA)
        for a in tilts:
            # tilted plate minus the untilted plate that the collar corrects for
            fn = lambda p, a=a: (pc.phase_tilted_plate(p, GLASS_UM, pc.GLASS, a)
                                 - pc.phase_layers(p, [(GLASS_UM, pc.GLASS)]))
            peak, pos, rms = pc.peak_2p_3d(obj, fn)
            rows.append([NA, a, peak, pos[0], rms])
    return rows


def plot(rows):
    cm.style()
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for NA in cm.NAS:
        r = [x for x in rows if x[0] == NA]
        ax.plot([x[1] for x in r], [x[2] for x in r], color=cm.NA_COLORS[NA], label=cm.na_label(NA))
    ax.set_xlim(0, 10); ax.set_ylim(0, 1.02)
    ax.set_xlabel("window tilt (°)")
    ax.set_ylabel(cm.YLABEL)
    ax.set_title("Tilted 170 µm window, collar set for the glass")
    ax.legend(loc="lower left", handlelength=1.8)
    return fig


if __name__ == "__main__":
    rows = compute()
    cm.write_csv("window_tilt", ["NA", "tilt_deg", "rel_2p_peak", "lateral_shift_um", "rms_waves"], rows)
    cm.save(plot(rows), "window_tilt")
