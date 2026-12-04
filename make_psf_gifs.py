"""
make_psf_gifs.py -- animated z-stacks of aberrated two-photon PSFs.

Each GIF steps through focus and shows
  * the back-aperture illumination and wavefront error,
  * the xy plane scaled to the brightest voxel of the whole stack,
  * the same plane saturated at 10 % of that maximum, which brings out the
    faint structure that identifies each aberration,
  * xz and yz sections through the brightest voxel (objective at the top),
    with a dashed line at the current plane.

Usage
    python make_psf_gifs.py                      # all cases, NA 0.6 and 0.8
    python make_psf_gifs.py --na 0.8 --cases astigmatism coma
    python make_psf_gifs.py --saturate 0.05      # saturate at 5 % instead
"""
from __future__ import annotations

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from PIL import Image

import psf_core as pc

AMP = 0.15   # RMS wavefront error of the Zernike cases (waves)

# name, title, Zernike coefficients {(n, m): waves RMS}, illumination, z-range factor
CASES = [
    ("01_normal", "No aberration", {}, {}, 1.0),
    ("02_underfilled", "Under-filled back aperture", {}, {"w": 0.35}, 2.0),
    ("03_beam_off_centre", "Beam off-centre on the back aperture", {}, {"w": 1.0, "x0": 0.5}, 1.0),
    ("04_astigmatism", "Astigmatism", {(2, 2): AMP}, {}, 1.0),
    ("05_coma", "Coma", {(3, 1): AMP}, {}, 1.0),
    ("06_spherical", "Spherical aberration", {(4, 0): AMP}, {}, 1.0),
    ("07_trefoil", "Trefoil", {(3, 3): AMP}, {}, 1.0),
]


def windows(obj: pc.Objective, z_factor: float = 1.0):
    """Half-widths (um) of the lateral and axial window: about 5 lateral and 3
    axial FWHMs of the aberration-free 2P focus."""
    half_xy = math.ceil(4.0 * obj.wavelength / 0.920 / obj.NA) / 2
    half_z = float(math.ceil(3.5 * obj.axial_scale * z_factor))
    return half_xy, half_z


def simulate(obj: pc.Objective, coeffs: dict, illum: dict, z_factor: float = 1.0,
             nxy: int = 201, nz: int = 81):
    pupil = pc.Pupil(obj)
    amp = pc.illumination(pupil, **illum)
    phase = pc.phase_zernike(pupil, coeffs) if coeffs else np.zeros_like(pupil.rho)
    hx, hz = windows(obj, z_factor)
    x = np.linspace(-hx, hx, nxy)
    z = np.linspace(-hz, hz, nz)
    I2 = pc.intensity_stack(pupil, amp, phase, obj.n_imm, x, z) ** 2
    return dict(x=x, z=z, I2=I2, amp=amp, phase=phase, mask=pupil.mask)


def scale_bar_length(span: float) -> float:
    """A round length of about a quarter of the panel width."""
    for L in (0.5, 1, 2, 5, 10, 20):
        if L >= span / 5:
            return L
    return 50


def add_scale_bar(ax, length, hx, hy, vertical=False, origin="upper"):
    """White bar with its length in the lower right corner of an image panel."""
    pad_x, pad_y = 0.08 * hx, 0.07 * hy
    if not vertical:
        x1 = hx - pad_x
        y = -hy + pad_y if origin == "lower" else hy - pad_y
        ax.plot([x1 - length, x1], [y, y], color="w", lw=2.2, solid_capstyle="butt")
        dy = 0.04 * hy * (1 if origin == "lower" else -1)
        ax.text(x1 - length / 2, y + dy, f"{length:g} µm", color="w", fontsize=8,
                ha="center", va="bottom" if origin == "lower" else "top")
    else:
        x = hx - pad_x
        y1 = hy - pad_y               # bottom of the panel (z axis points down)
        ax.plot([x, x], [y1 - length, y1], color="w", lw=2.2, solid_capstyle="butt")
        ax.text(x - 0.12 * hx, y1 - length / 2, f"{length:g} µm", color="w", fontsize=8,
                ha="right", va="center", rotation=90)


def render_gif(obj: pc.Objective, res: dict, path: str, saturate: float = 0.1, fps: int = 12):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
                         "axes.titlepad": 3})
    x, z, I2 = res["x"], res["z"], res["I2"]
    S = I2 / I2.max()                         # whole stack scaled to its brightest voxel
    iz0, iy0, ix0 = np.unravel_index(np.argmax(I2), I2.shape)
    hx, hz = x[-1], z[-1]

    P, b0, top = 2.0, 0.10, 0.30              # image panel height, bottom margin, title space
    wz = P * hx / hz                          # xz / yz width for equal aspect
    x_xy = [1.55, 1.55 + P + 0.12]
    x_xz = x_xy[1] + P + 0.30
    x_yz = x_xz + wz + 0.10
    W, H = x_yz + wz + 0.95, P + b0 + top
    fig = plt.figure(figsize=(W, H), dpi=100)
    at = lambda l, b, w, h: fig.add_axes([l / W, b / H, w / W, h / H])

    # back aperture: illumination (top) and wavefront error (bottom)
    mask, amp = res["mask"], res["amp"]
    ext = (-1, 1, -1, 1)
    ax_il = at(0.12, b0 + 1.18, 0.72, 0.72)
    # white = light, on a black square like the PSF panels
    ax_il.imshow(amp ** 2 / (amp ** 2).max(), extent=ext, origin="lower", cmap="gray",
                 vmin=0, vmax=1)
    ax_il.set_title("illumination")
    ax_wf = at(0.12, b0 + 0.08, 0.72, 0.72)
    wf = res["phase"] / (2 * np.pi)
    wf = wf - np.sum(wf * amp ** 2 * mask) / np.sum(amp ** 2 * mask)
    vlim = max(0.25, math.ceil(np.abs(wf[mask]).max() * 4) / 4)
    im_wf = ax_wf.imshow(np.where(mask, wf, np.nan), extent=ext, origin="lower", cmap="RdBu_r",
                         vmin=-vlim, vmax=vlim)
    ax_wf.set_title("wavefront (λ)")
    ax_wf.add_patch(Circle((0, 0), 1, fill=False, lw=0.7, color="0.45"))
    ax_il.add_patch(Circle((0, 0), 1, fill=False, lw=0.7, color="0.6"))
    for a in (ax_il, ax_wf):
        a.set_xlim(-1, 1); a.set_ylim(-1, 1)
        a.set_xticks([]); a.set_yticks([])
    for sp in ax_wf.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im_wf, cax=at(0.92, b0 + 0.12, 0.06, 0.64), ticks=[-vlim, 0, vlim])
    cb.ax.tick_params(labelsize=7, length=2, pad=1); cb.outline.set_linewidth(0.5)

    # xy plane: scaled to the stack maximum, then saturated
    bar_xy = scale_bar_length(2 * hx)
    panels = [(S, "max = stack peak"), (np.clip(S / saturate, 0, 1),
                                         f"saturated at {100 * saturate:g} % of peak")]
    ims = []
    for i, ((arr, label), left) in enumerate(zip(panels, x_xy)):
        a = at(left, b0, P, P)
        ims.append((a.imshow(arr[0], extent=(-hx, hx, -hx, hx), origin="lower", cmap="gray",
                             vmin=0, vmax=1, interpolation="bilinear"), arr))
        a.set_xticks([]); a.set_yticks([])
        a.text(0.03, 0.97, label, transform=a.transAxes, color="w", fontsize=8.5,
               va="top", ha="left")
        add_scale_bar(a, bar_xy, hx, hx, origin="lower")
        if i == 0:
            title = a.set_title(f"xy, z = {z[0]:+.1f} µm")
        else:
            a.set_title("xy, same plane")

    # xz and yz sections through the brightest voxel, linear, objective at the top
    sec = (-hx, hx, hz, -hz)
    ax_xz, ax_yz = at(x_xz, b0, wz, P), at(x_yz, b0, wz, P)
    ax_xz.imshow(S[:, iy0, :], extent=sec, origin="upper", cmap="gray", vmin=0, vmax=1,
                 interpolation="bilinear", aspect="equal")
    im_yz = ax_yz.imshow(S[:, :, ix0], extent=sec, origin="upper", cmap="gray", vmin=0, vmax=1,
                         interpolation="bilinear", aspect="equal")
    ax_xz.set_title("xz"); ax_yz.set_title("yz")
    for a in (ax_xz, ax_yz):
        a.set_xticks([]); a.set_yticks([])
    add_scale_bar(ax_xz, scale_bar_length(2 * hz) , hx, hz, vertical=True)
    lines = [a.axhline(z[0], color="w", lw=0.8, ls=(0, (3, 2))) for a in (ax_xz, ax_yz)]
    cb2 = fig.colorbar(im_yz, cax=at(x_yz + wz + 0.12, b0, 0.08, P), ticks=[0, 0.5, 1])
    cb2.ax.tick_params(labelsize=7, length=2, pad=1); cb2.outline.set_linewidth(0.5)
    cb2.set_label("2P excitation\n(fraction of stack peak)", fontsize=8, labelpad=3)

    frames = []
    for k in range(len(z)):
        for im, arr in ims:
            im.set_data(arr[k])
        title.set_text(f"xy, z = {z[k] + 0.0:+.1f} µm")
        for ln in lines:
            ln.set_ydata([z[k], z[k]])
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    save_gif(frames, path, fps)
    return fig


def save_gif(frames, path, fps=12):
    sample = np.concatenate(frames[::max(1, len(frames) // 8)], axis=0)
    pal = Image.fromarray(sample).quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    imgs = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=round(1000 / fps),
                 loop=0, disposal=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--na", type=float, nargs="+", default=[0.6, 0.8])
    ap.add_argument("--cases", nargs="+", help="case names or parts of them (default: all)")
    ap.add_argument("--saturate", type=float, default=0.1)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--out", default=os.path.join("output", "gifs"))
    args = ap.parse_args(argv)
    cases = [c for c in CASES if not args.cases or any(s in c[0] for s in args.cases)]
    for NA in args.na:
        obj = pc.Objective(NA)
        folder = os.path.join(args.out, f"na{NA:g}")
        os.makedirs(folder, exist_ok=True)
        for name, title, coeffs, illum, zf in cases:
            res = simulate(obj, coeffs, illum, zf)
            fig = render_gif(obj, res, os.path.join(folder, name + ".gif"), args.saturate, args.fps)
            plt.close(fig)
            print(f"NA {NA:g}  {name}")


if __name__ == "__main__":
    main()
