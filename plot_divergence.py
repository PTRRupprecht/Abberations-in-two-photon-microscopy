"""
plot_divergence.py -- 2P peak when the focus is moved by a divergent or
convergent beam at the back aperture (tunable lens, moving relay lens, beam not
collimated), with refocusing.

The beam's curvature adds a phase that is quadratic in the pupil radius. An
objective obeying the sine condition needs a different, non-quadratic phase to
move the focus, so part of the curvature becomes spherical aberration. The x
axis is the real shift of the brightest point (positive = deeper), which is
somewhat smaller than the paraxial estimate. Focus in water.

    python plot_divergence.py       -> output/plots/divergence.png, .svg, .csv
"""
import numpy as np
import matplotlib.pyplot as plt

import psf_core as pc
import plot_common as cm

RANGE = 100   # um, half-width of the plotted focus-shift range


def compute(paraxial=np.arange(-110, 110.1, 1.0)):
    rows = []
    for NA in cm.NAS:
        obj = pc.Objective(NA)
        for d in paraxial:
            peak, shift, rms = pc.peak_2p_radial(obj, lambda rp: rp.divergence(d), pc.WATER)
            rows.append([NA, d, shift, peak, rms])
    return rows


def plot(rows):
    cm.style()
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for NA in cm.NAS:
        r = [x for x in rows if x[0] == NA]
        ax.plot([x[2] for x in r], [x[3] for x in r], color=cm.NA_COLORS[NA], label=cm.na_label(NA))
    ax.set_xlim(-RANGE, RANGE); ax.set_ylim(0, 1.02)
    ax.set_xlabel("focus shift by beam divergence (µm, + = deeper)")
    ax.set_ylabel(cm.YLABEL)
    ax.set_title("Focus moved by a divergent or convergent beam, refocused")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), handlelength=1.8)
    return fig


if __name__ == "__main__":
    rows = compute()
    cm.write_csv("divergence", ["NA", "paraxial_shift_um", "focus_shift_um", "rel_2p_peak", "rms_waves"], rows)
    cm.save(plot(rows), "divergence")
