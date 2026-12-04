"""
psf_core.py -- the optics shared by all scripts in this repository.

Two-photon point spread functions of a water-immersion objective, computed
with vectorial Debye (Richards-Wolf) focusing of an x-polarised beam by an
aplanatic objective (sine condition). The 2P PSF is the square of the
excitation intensity, I^2.

Aberrations are phases across the back aperture (the pupil):
  * Zernike modes (Noll normalisation: a coefficient is the RMS wavefront
    error in waves);
  * layers of another refractive index above the focus (tissue, corpus
    callosum, coverslip glass, immersion liquid), exact for every plane-wave
    component of the focus because the transverse wave vector is conserved;
  * a tilted glass plate (tilted cranial window);
  * a divergent or convergent beam entering the objective.
For the physical cases the piston, tip/tilt and defocus terms are removed by
a least-squares fit, which is what refocusing the microscope does.

Everything is in micrometres. z > 0 is deeper, away from the objective.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WATER = 1.333            # immersion water at 920 nm
TISSUE = 1.36            # mean index of brain grey matter (cortex, CA1)
CORPUS_CALLOSUM = 1.40   # white matter, lipid-rich
GLASS = 1.51             # coverslip (borosilicate) at 920 nm


@dataclass
class Objective:
    NA: float
    wavelength: float = 0.920    # vacuum wavelength (um)
    n_imm: float = WATER         # the medium the objective is designed for
    n_pupil: int = 192           # pupil samples across the aperture (2D pupil)

    @property
    def k0(self) -> float:
        return 2 * math.pi / self.wavelength

    @property
    def axial_scale(self) -> float:
        """Length of the focus relative to NA 1.0 in water at 920 nm."""
        ref = WATER - math.sqrt(WATER ** 2 - 1.0)
        return (ref / (self.n_imm - math.sqrt(self.n_imm ** 2 - self.NA ** 2))
                * self.wavelength / 0.920)


# ---------------------------------------------------------------------------
# Pupil (back aperture) sampled on a square grid
# ---------------------------------------------------------------------------

class Pupil:
    """u, v: back-aperture coordinates in units of the aperture radius. The point
    (u, v) carries the plane wave with transverse wave vector k0*NA*(u, v)."""

    def __init__(self, obj: Objective):
        self.obj = obj
        N = obj.n_pupil
        self.u = -1 + (np.arange(N) + 0.5) * 2.0 / N
        self.U, self.V = np.meshgrid(self.u, self.u)         # rows: y, columns: x
        self.rho = np.hypot(self.U, self.V)
        self.phi = np.arctan2(self.V, self.U)
        self.mask = self.rho <= 1.0
        self.kperp_max = obj.k0 * obj.NA
        self.kx = self.kperp_max * self.U
        self.ky = self.kperp_max * self.V
        s = np.clip(obj.NA * self.rho / obj.n_imm, 0, 1)
        self.cos_imm = np.sqrt(1 - s ** 2)                    # cos(theta) in the design medium

    def kz(self, n: float) -> np.ndarray:
        return np.sqrt(np.clip((self.obj.k0 * n) ** 2 - self.kx ** 2 - self.ky ** 2, 0, None))


def zernike(n: int, m: int, rho, phi):
    """Zernike polynomial Z_n^m, Noll normalised (RMS over the unit disk = 1).
    m > 0: cos(m phi), m < 0: sin(|m| phi)."""
    ma = abs(m)
    R = np.zeros_like(rho, dtype=float)
    for k in range((n - ma) // 2 + 1):
        R += ((-1) ** k * math.factorial(n - k)
              / (math.factorial(k) * math.factorial((n + ma) // 2 - k)
                 * math.factorial((n - ma) // 2 - k))) * rho ** (n - 2 * k)
    if m == 0:
        return math.sqrt(n + 1) * R
    return math.sqrt(2 * (n + 1)) * R * (np.cos(ma * phi) if m > 0 else np.sin(ma * phi))


def phase_zernike(pupil: Pupil, coeffs: dict) -> np.ndarray:
    """coeffs: {(n, m): waves RMS} -> phase in radians."""
    r = np.where(pupil.mask, pupil.rho, 0.0)
    return sum(2 * np.pi * c * zernike(n, m, r, pupil.phi) for (n, m), c in coeffs.items())


def phase_layers(pupil: Pupil, layers) -> np.ndarray:
    """Flat layers [(thickness, n), ...] that replace the design medium (water)
    between objective and focus. Each adds thickness * (kz(n) - kz(water))."""
    return sum(t * (pupil.kz(n) - pupil.kz(pupil.obj.n_imm)) for t, n in layers)


def phase_tilted_plate(pupil: Pupil, thickness: float, n_plate: float, tilt_deg: float):
    """Plane-parallel plate whose normal is tilted by tilt_deg about the y axis,
    in the design medium. Exact per plane wave: the wave-vector component along
    the plate normal changes inside the plate."""
    obj = pupil.obj
    a = math.radians(tilt_deg)
    k = obj.k0 * obj.n_imm
    c = (pupil.kx * math.sin(a) + pupil.kz(obj.n_imm) * math.cos(a)) / k   # cosine to the normal
    kn = obj.k0 * np.sqrt(np.clip(n_plate ** 2 - obj.n_imm ** 2 + (obj.n_imm * c) ** 2, 0, None))
    return thickness * (kn - k * c)


def phase_divergence(pupil: Pupil, dz_paraxial: float):
    """Quadratic phase from a divergent (dz > 0) or convergent beam at the back
    aperture, scaled to move the paraxial focus by dz_paraxial (um)."""
    obj = pupil.obj
    return obj.k0 * dz_paraxial * obj.NA ** 2 * pupil.rho ** 2 / (2 * obj.n_imm)


def illumination(pupil: Pupil, w=None, x0: float = 0.0, y0: float = 0.0):
    """Back-aperture field amplitude. Gaussian beam with 1/e^2 intensity radius w
    (in units of the aperture radius; None = uniform), centred at (x0, y0),
    clipped by the aperture. Scaled so that the power through the aperture is the
    same as for uniform illumination: every PSF compares at equal power."""
    a = np.ones_like(pupil.rho) if w is None else np.exp(
        -((pupil.U - x0) ** 2 + (pupil.V - y0) ** 2) / w ** 2)
    a = a * pupil.mask
    return a * np.sqrt(pupil.mask.sum() / np.sum(a ** 2))


def refocus(pupil: Pupil, phase, weight, n_focus: float):
    """Remove piston, tip/tilt and (high-NA) defocus by a weighted least-squares
    fit. Returns the residual aberration and the focus position (x, y, z) in um
    that the removed terms correspond to."""
    m = pupil.mask & (weight > 1e-6 * weight.max())
    kz = pupil.kz(n_focus)
    A = np.stack([np.ones(m.sum()), pupil.kx[m], pupil.ky[m], kz[m]], 1)
    sw = np.sqrt(weight[m])
    c = np.linalg.lstsq(A * sw[:, None], phase[m] * sw, rcond=None)[0]
    fit = c[0] + c[1] * pupil.kx + c[2] * pupil.ky + c[3] * kz
    return np.where(pupil.mask, phase - fit, 0.0), (-c[1], -c[2], -c[3])


def rms_waves(phase, weight, mask) -> float:
    w = weight * mask / np.sum(weight * mask)
    mean = np.sum(phase * w)
    return float(np.sqrt(np.sum((phase - mean) ** 2 * w)) / (2 * np.pi))


# ---------------------------------------------------------------------------
# Vectorial focusing on a 3D grid
# ---------------------------------------------------------------------------

def _field_components(pupil: Pupil, amp, phase, n_focus: float):
    """Back-aperture field of each Cartesian component in the focal medium
    (x-polarised input, Richards & Wolf), with the aplanatic apodisation
    sqrt(cos theta) times the 1/cos theta Jacobian of d(kx) d(ky)."""
    k = pupil.obj.k0 * n_focus
    st = np.clip(np.hypot(pupil.kx, pupil.ky) / k, 0, 1)
    ct = np.sqrt(1 - st ** 2)
    c, s = np.cos(pupil.phi), np.sin(pupil.phi)
    apod = np.where(pupil.mask, 1 / np.sqrt(np.maximum(pupil.cos_imm, 1e-9)), 0.0)
    base = amp * apod * np.exp(1j * phase) * pupil.mask
    return [base * e for e in (c ** 2 * ct + s ** 2, c * s * (ct - 1), -st * c)]


def intensity_stack(pupil: Pupil, amp, phase, n_focus: float, x, z, y=None, chunk: int = 21):
    """Excitation intensity |E|^2 on the grid (z, y, x); y defaults to x.
    Matrix Fourier transforms of the pupil field: no paraxial approximation."""
    y = x if y is None else y
    kz = pupil.kz(n_focus)
    comps = [c.astype(np.complex64) for c in _field_components(pupil, amp, phase, n_focus)]
    My = np.exp(1j * np.outer(y, pupil.kperp_max * pupil.u)).astype(np.complex64)
    MxT = np.ascontiguousarray(np.exp(1j * np.outer(x, pupil.kperp_max * pupil.u)).T
                               .astype(np.complex64))
    out = np.zeros((len(z), len(y), len(x)), np.float32)
    for i0 in range(0, len(z), chunk):
        prop = np.exp(1j * z[i0:i0 + chunk, None, None] * kz[None]).astype(np.complex64)
        for A in comps:
            E = My @ ((A[None] * prop) @ MxT)
            out[i0:i0 + chunk] += E.real ** 2 + E.imag ** 2
    return out


def peak_2p_3d(obj: Objective, phase_fn, n_focus=None):
    """2P peak searched in 3D, for aberrations that move the brightest point off
    the axis (coma from a tilted window). Refocused (tip/tilt/defocus removed),
    uniform illumination, relative to the aberration-free focus in water.
    Returns (relative peak, focus position (x, y, z) in um, RMS error in waves)."""
    n_focus = n_focus or obj.n_imm
    p = Pupil(obj)
    a = illumination(p)
    ph, (x0, y0, z0) = refocus(p, phase_fn(p), a ** 2, n_focus)
    zero = np.array([0.0])
    ref = float(intensity_stack(p, a, np.zeros_like(ph), obj.n_imm, zero, zero)[0, 0, 0])
    r, s = 1.5 * obj.wavelength / obj.NA, obj.axial_scale
    xs, zs = np.linspace(-r, r, 41), np.linspace(-8 * s, 8 * s, 161)
    I = intensity_stack(p, a, ph, n_focus, xs, zs)
    iz, iy, ix = np.unravel_index(np.argmax(I), I.shape)
    if min(iz, iy, ix) == 0 or iz == len(zs) - 1 or max(iy, ix) == len(xs) - 1:
        raise RuntimeError("peak at the edge of the search window")
    # refine: 4x finer grid around the coarse maximum
    dx, dz = xs[1] - xs[0], zs[1] - zs[0]
    fx = xs[ix] + np.linspace(-dx, dx, 9)
    fy = xs[iy] + np.linspace(-dx, dx, 9)
    fz = zs[iz] + np.linspace(-dz, dz, 9)
    J = intensity_stack(p, a, ph, n_focus, fx, fz, y=fy)
    jz, jy, jx = np.unravel_index(np.argmax(J), J.shape)
    pos = (x0 + fx[jx], y0 + fy[jy], z0 + fz[jz])
    return float((J.max() / ref) ** 2), pos, rms_waves(ph, a ** 2, p.mask)


def fwhm(profile, coords, i_peak) -> float:
    """Full width at half maximum around index i_peak (linear interpolation)."""
    half = profile[i_peak] / 2.0

    def edge(step):
        i = i_peak
        while 0 <= i + step < len(profile) and profile[i + step] >= half:
            i += step
        j = i + step
        if not 0 <= j < len(profile):
            return np.nan
        return coords[i] + (half - profile[i]) * (coords[j] - coords[i]) / (profile[j] - profile[i])

    return float(edge(+1) - edge(-1))


# ---------------------------------------------------------------------------
# Fast on-axis 2P peak for rotationally symmetric aberrations (1D pupil)
# ---------------------------------------------------------------------------
# For an aberration that depends only on the pupil radius (layers, glass, beam
# divergence), the brightest point stays on the optical axis and the azimuthal
# integral can be done analytically: with x-polarised input only E_x survives
# on the axis, with the factor (1 + cos theta) / 2. That leaves a 1D integral
# over the pupil radius, which can be sampled finely enough for wavefront errors
# of many waves.

class RadialPupil:
    def __init__(self, obj: Objective, n: int = 4000):
        self.obj = obj
        self.rho = (np.arange(n) + 0.5) / n
        self.kperp = obj.k0 * obj.NA * self.rho
        cos_imm = np.sqrt(1 - (obj.NA * self.rho / obj.n_imm) ** 2)
        self.weight = self.rho / np.sqrt(cos_imm)       # ring area x apodisation

    def kz(self, n: float):
        return np.sqrt(np.clip((self.obj.k0 * n) ** 2 - self.kperp ** 2, 0, None))

    def layers(self, layers):
        """Same as phase_layers, on the radial grid."""
        return sum(t * (self.kz(n) - self.kz(self.obj.n_imm)) for t, n in layers)

    def divergence(self, dz_paraxial: float):
        obj = self.obj
        return obj.k0 * dz_paraxial * obj.NA ** 2 * self.rho ** 2 / (2 * obj.n_imm)

    def onaxis_intensity(self, phase, n_focus: float, zs):
        kz = self.kz(n_focus)
        pol = (1 + kz / (self.obj.k0 * n_focus)) / 2
        E = np.exp(1j * np.outer(zs, kz)) @ (self.weight * pol * np.exp(1j * phase))
        return np.abs(E) ** 2


def peak_2p_radial(obj: Objective, phase_fn, n_focus: float, n_rho: int = 4000,
                   search: float = 40.0):
    """2P peak (max of I^2 on the axis) after refocusing, relative to the
    aberration-free focus of the same objective in the same medium (n_focus).
    (Without aberration, a focus in n = 1.36 or 1.40 is 1-4 % brighter than in
    water in this model, because the cone is narrower inside the denser medium;
    normalising in the same medium keeps that out of the aberration loss.)

    phase_fn(radial_pupil) -> phase (radians). Returns (relative peak, focus
    shift in um relative to the nominal focus, RMS wavefront error in waves).
    The radial sampling is refined until neighbouring samples differ by less
    than 0.3 rad, and the axial search window is widened if the peak sits at
    its edge."""
    while True:
        rp = RadialPupil(obj, n_rho)
        phase = phase_fn(rp)
        kz = rp.kz(n_focus)
        A = np.stack([np.ones_like(kz), kz], 1)
        sw = np.sqrt(rp.rho)                           # area weight of each ring
        c = np.linalg.lstsq(A * sw[:, None], phase * sw, rcond=None)[0]
        resid = phase - A @ c
        if np.max(np.abs(np.diff(resid))) < 0.3 or n_rho >= 256000:
            break
        n_rho *= 2
    s = obj.axial_scale
    step = 0.1 * s                       # coarse search along the axis ...
    while True:
        zs = np.arange(-search * s, search * s + 1e-9, step)
        I = rp.onaxis_intensity(resid, n_focus, zs)
        i = int(np.argmax(I))
        if 2 < i < len(zs) - 3:
            break
        search *= 2
    zs = zs[i] + np.arange(-step, step + 1e-9, step / 20)    # ... then 20x finer
    I = rp.onaxis_intensity(resid, n_focus, zs)
    i = int(np.argmax(I))
    ref = rp.onaxis_intensity(np.zeros_like(rp.rho), n_focus, np.array([0.0]))[0]
    w = rp.rho / rp.rho.sum()
    rms = float(np.sqrt(np.sum(w * (resid - np.sum(w * resid)) ** 2)) / (2 * np.pi))
    return float((I[i] / ref) ** 2), float(-c[1] + zs[i]), rms
