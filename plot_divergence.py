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

RANGES = (200, 100, 60)


def compute(paraxial=np.arange(-280, 280.1, 2.0)):
    rows = []
    for NA in cm.NAS:
        obj = pc.Objective(NA)
        for d in paraxial:
            peak, shift, rms = pc.peak_2p_radial(obj, lambda rp: rp.divergence(d), pc.WATER)
            rows.append([NA, d, shift, peak, rms])
    return rows


def plot(rows):
    cm.style()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, R in zip(axs, RANGES):
        for NA in cm.NAS:
            r = [x for x in rows if x[0] == NA and abs(x[2]) <= R * 1.02]
            ax.plot([x[2] for x in r], [x[3] for x in r], color=cm.NA_COLORS[NA], label=cm.na_label(NA))
        ax.set_xlim(-R, R); ax.set_ylim(0, 1.02)
        ax.set_title(f"± {R} µm")
        ax.set_xlabel("focus shift (µm)")
    axs[0].set_ylabel(cm.YLABEL)
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.9))
    fig.text(0.01, 0.97, "Focus moved by beam divergence at the back aperture, refocused",
             ha="left", va="top", fontsize=9)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=3,
               bbox_to_anchor=(1.0, 1.0), handlelength=1.6, columnspacing=1.2)
    return fig


if __name__ == "__main__":
    rows = compute()
    cm.write_csv("divergence", ["NA", "paraxial_shift_um", "focus_shift_um", "rel_2p_peak", "rms_waves"], rows)
    cm.save(plot(rows), "divergence")
