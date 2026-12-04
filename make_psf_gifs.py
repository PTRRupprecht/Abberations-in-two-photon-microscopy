"""
make_psf_gifs.py -- animated z-stacks of aberrated two-photon PSFs.

Each GIF steps through focus and shows
  * the wavefront error across the back aperture (one colour scale, +-0.5
    waves, for all cases; a dashed circle marks the 1/e^2 radius of a
    Gaussian beam),
  * "raw": the xy plane scaled to the brightest voxel of the whole stack,
  * "saturated": the same plane saturated at 10 % of that maximum, which
    brings out the faint structure that identifies each aberration,
  * xz and yz sections through the brightest voxel (objective at the top),
    with a dashed line at the current plane.
All cases have the same power through the aperture.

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
    return dict(x=x, z=z, I2=I2, amp=amp, phase=phase, mask=pupil.mask, illum=illum)


def scale_bar_length(span: float) -> float:
    """A round length of about a quarter of the panel width."""
    for L in (0.5, 1, 2, 5, 10, 20):
        if L >= span / 5:
            return L
    return 50


FONT = 11          # titles and labels in the GIF (points; the GIF is drawn at 100 dpi)
FONT_SMALL = 10    # colour-bar tick labels


def add_scale_bar(ax, length, hx, hy, vertical=False):
    """White bar with its length in the lower right corner of an image panel
    (xy panels: y axis up; xz / yz panels: z axis pointing down)."""
    pad_x, pad_y = 0.08 * hx, 0.06 * hy
    if not vertical:
        x1, y = hx - pad_x, -hy + pad_y
        ax.plot([x1 - length, x1], [y, y], color="w", lw=2.5, solid_capstyle="butt")
        ax.text(x1 - length / 2, y + 0.04 * hy, f"{length:g} µm", color="w", fontsize=FONT,
                ha="center", va="bottom")
    else:
        x, y1 = hx - pad_x, hy - pad_y
        ax.plot([x, x], [y1 - length, y1], color="w", lw=2.5, solid_capstyle="butt")
        ax.text(x - 0.15 * hx, y1 - length / 2, f"{length:g} µm", color="w", fontsize=FONT,
                ha="right", va="center", rotation=90)


def render_gif(obj: pc.Objective, res: dict, path: str, saturate: float = 0.1, fps: int = 12):
    plt.rcParams.update({"font.size": FONT, "axes.titlesize": FONT, "axes.titlelocation": "left",
                         "axes.titlepad": 4})
    x, z, I2 = res["x"], res["z"], res["I2"]
    S = I2 / I2.max()                         # whole stack scaled to its brightest voxel
    iz0, iy0, ix0 = np.unravel_index(np.argmax(I2), I2.shape)
    hx, hz = x[-1], z[-1]

    P, b0, top = 2.2, 0.16, 0.34              # image panel height, bottom margin, title space
    D = 1.45                                  # diameter of the wavefront map
    wz = P * hx / hz                          # xz / yz width for equal aspect
    x_xy = [2.25, 2.25 + P + 0.12]
    x_xz = x_xy[1] + P + 0.30
    x_yz = x_xz + wz + 0.10
    W, H = x_yz + wz + 0.85, P + b0 + top
    fig = plt.figure(figsize=(W, H), dpi=100)
    at = lambda l, b, w, h: fig.add_axes([l / W, b / H, w / W, h / H])

    # wavefront error across the back aperture
    mask, amp = res["mask"], res["amp"]
    ax_wf = at(0.10, b0 + (P - D) / 2, D, D)
    wf = res["phase"] / (2 * np.pi)
    wf = wf - np.sum(wf * amp ** 2 * mask) / np.sum(amp ** 2 * mask)
    # one colour scale for all cases, so that the maps compare directly
    vlim = max(0.5, math.ceil(np.abs(wf[mask]).max() * 2) / 2)
    im_wf = ax_wf.imshow(np.where(mask, wf, np.nan), extent=(-1, 1, -1, 1), origin="lower",
                         cmap="RdBu_r", vmin=-vlim, vmax=vlim)
    rim = Circle((0, 0), 1, fill=False, lw=0.8, color="0.45")
    ax_wf.add_patch(rim)
    ax_wf.set_xlim(-1.02, 1.02); ax_wf.set_ylim(-1.02, 1.02); ax_wf.axis("off")
    ax_wf.set_title("wavefront (λ)", pad=8)
    illum = res.get("illum") or {}
    if illum.get("w"):
        # a Gaussian beam: dashed circle at its 1/e^2 intensity radius, clipped to the aperture
        beam = Circle((illum.get("x0", 0.0), illum.get("y0", 0.0)), illum["w"], fill=False,
                      lw=1.4, ls=(0, (4, 2)), color="0.1")
        ax_wf.add_patch(beam)
        beam.set_clip_path(rim)
        ax_wf.text(0.5, -0.04, "dashed: beam, 1/e²", transform=ax_wf.transAxes, ha="center",
                   va="top", fontsize=FONT_SMALL)
    cb = fig.colorbar(im_wf, cax=at(0.10 + D + 0.08, b0 + (P - D) / 2 + 0.1, 0.08, D - 0.2),
                      ticks=[-vlim, 0, vlim])
    cb.ax.tick_params(labelsize=FONT_SMALL, length=2, pad=2); cb.outline.set_linewidth(0.5)

    # xy plane: scaled to the stack maximum ("raw"), then saturated
    bar_xy = scale_bar_length(2 * hx)
    panels = [(S, "raw"), (np.clip(S / saturate, 0, 1), "saturated")]
    ims = []
    for i, ((arr, label), left) in enumerate(zip(panels, x_xy)):
        a = at(left, b0, P, P)
        ims.append((a.imshow(arr[0], extent=(-hx, hx, -hx, hx), origin="lower", cmap="gray",
                             vmin=0, vmax=1, interpolation="bilinear"), arr))
        a.set_xticks([]); a.set_yticks([])
        a.text(0.04, 0.96, label, transform=a.transAxes, color="w", fontsize=FONT,
               va="top", ha="left")
        add_scale_bar(a, bar_xy, hx, hx)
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
    add_scale_bar(ax_xz, scale_bar_length(2 * hz), hx, hz, vertical=True)
    lines = [a.axhline(z[0], color="w", lw=0.9, ls=(0, (3, 2))) for a in (ax_xz, ax_yz)]
    cb2 = fig.colorbar(im_yz, cax=at(x_yz + wz + 0.12, b0, 0.09, P), ticks=[0, 0.5, 1])
    cb2.ax.tick_params(labelsize=FONT_SMALL, length=2, pad=2); cb2.outline.set_linewidth(0.5)
    cb2.set_label("2P excitation", fontsize=FONT, labelpad=4)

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
