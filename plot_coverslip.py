"""
plot_coverslip.py -- 2P peak versus coverslip (window) thickness for a water
objective without correction collar (designed for no glass).

Glass (n = 1.51) between objective and focus adds spherical aberration that
grows with thickness and steeply with NA. 170 um is one #1.5 coverslip; stacked
windows reach 340 or 510 um. The focus sits in water just below the glass, and
the microscope is refocused.

    python plot_coverslip.py        -> output/plots/coverslip.png, .svg, .csv
"""
import numpy as np
import matplotlib.pyplot as plt

import psf_core as pc
import plot_common as cm


def compute(thickness=np.arange(0, 511, 5.0)):
    rows = []
    for NA in cm.NAS:
        obj = pc.Objective(NA)
        for t in thickness:
            peak, shift, rms = pc.peak_2p_radial(obj, lambda rp: rp.layers([(t, pc.GLASS)]), pc.WATER)
            rows.append([NA, t, peak, shift, rms])
    return rows


def plot(rows):
    cm.style()
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for t in (170, 340, 510):                     # 1, 2 and 3 stacked #1.5 coverslips
        ax.axvline(t, color="0.85", lw=0.8, zorder=0)
    for NA in cm.NAS:
        r = [x for x in rows if x[0] == NA]
        ax.plot([x[1] for x in r], [x[2] for x in r], color=cm.NA_COLORS[NA], label=cm.na_label(NA))
    ax.set_xlim(0, 515); ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 85, 170, 255, 340, 425, 510])
    ax.set_xlabel("glass thickness (µm); grey lines: 1, 2, 3 coverslips of 170 µm")
    ax.set_ylabel(cm.YLABEL)
    ax.set_title("Coverslip glass (n = 1.51), water objective without collar")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), handlelength=1.8)
    return fig


if __name__ == "__main__":
    rows = compute()
    cm.write_csv("coverslip", ["NA", "glass_um", "rel_2p_peak", "focus_shift_um", "rms_waves"], rows)
    cm.save(plot(rows), "coverslip")
