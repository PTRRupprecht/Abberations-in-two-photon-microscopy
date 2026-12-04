# Two-photon PSFs and optical aberrations

Simulated z-stacks of aberrated two-photon point spread functions, for ideal NA 0.6-1.0 objectives at 920 nm, simulated using wave optics with the help of Claude (Opus 5.5). The results are described and discussed in [this blog post](https://gcamp6f.com/2026/12/04/typical-aberrations-of-two-photon-point-spread-functions/).

![Coma aberrations](05_coma.gif)

## Reproduce results

```
python make_psf_gifs.py        # 7 GIFs each at NA 0.6 and 0.8, saved in output/gifs/
python plot_depth.py           # each plot script writes PNG, SVG and CSV to output/plots/
python plot_coverslip.py
python plot_window_tilt.py
python plot_divergence.py
python plot_axial_lobes.py
```

## Model

Vectorial Debye (Richards–Wolf) focusing of a linearly polarized beam by an ideal
objective. Wavelength 920 nm, water immersion (n = 1.33). Refractive index of gray matter 1.36, refractive index of corpus callosum 1.40. Aberrations are defined by phases at the back aperture using Zernike modes. The simulation does not include scattering and absorption in brain tissue (which can be the dominant factor in depth).
