"""
plot_axial_lobes.py -- why the NA 1.0 curves have kinks and small bumps.

Strong spherical aberration splits the focus into several lobes along the
optical axis. The plotted "2P peak" is the brightest of these lobes. As the
aberration grows, the lobes change height at different rates, and at some
point a different lobe becomes the brightest: the curve of the peak then has a
kink, and between two hand-overs it can even rise a little. This is physics,
not numerical noise: the brightest point stays on the axis (checked against a
search off the axis), and finer sampling does not change the curves.

The figure shows the 2P intensity along the axis at NA 1.0 for three depths in
grey matter (n = 1.36): 300 um (one main lobe), 600 um (the main lobe still the
brightest, side lobes growing) and 700 um (a lobe further up has taken over).

    python plot_axial_lobes.py      -> output/plots/axial_lobes.png, .svg
"""
import numpy as np
import matplotlib.pyplot as plt

import psf_core as pc
import plot_common as cm

NA = 1.0
DEPTHS = (300, 600, 700)          # nominal (stage) depth in grey matter, um
STYLES = ("-", "--", ":")


def axial_profile(obj, T, zs, n_rho=8000):
    """2P intensity on the axis, relative to the aberration-free peak, refocused
    as in peak_2p_radial (z = 0 is the least-squares best focus)."""
    rp = pc.RadialPupil(obj, n_rho)
    phase = rp.layers([(T, pc.TISSUE)])
    kz = rp.kz(pc.TISSUE)
    A = np.stack([np.ones_like(kz), kz], 1)
    sw = np.sqrt(rp.rho)
    c = np.linalg.lstsq(A * sw[:, None], phase * sw, rcond=None)[0]
    resid = phase - A @ c
    ref = rp.onaxis_intensity(np.zeros_like(rp.rho), pc.TISSUE, np.array([0.0]))[0]
    return (rp.onaxis_intensity(resid, pc.TISSUE, zs) / ref) ** 2


def plot():
    cm.style()
    obj = pc.Objective(NA)
    zs = np.linspace(-10, 10, 2001)
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    rows = []
    for T, ls in zip(DEPTHS, STYLES):
        I2 = axial_profile(obj, T, zs)
        ax.plot(zs, I2, ls=ls, color=cm.NA_COLORS[NA], label=f"{T} µm deep")
        rows += [[T, z, v] for z, v in zip(zs, I2)]
    ax.set_xlim(-10, 10); ax.set_ylim(0, None)
    ax.set_xlabel("z along the axis (µm, + = deeper; 0 = least-squares focus)")
    ax.set_ylabel("2P intensity (rel. to no aberration)")
    ax.set_title(f"NA {NA:.1f} in grey matter: the focus splits into axial lobes")
    ax.legend(loc="upper right", handlelength=2.4)
    return fig, rows


if __name__ == "__main__":
    fig, rows = plot()
    cm.write_csv("axial_lobes", ["nominal_depth_um", "z_um", "rel_2p_intensity"], rows)
    cm.save(fig, "axial_lobes")
