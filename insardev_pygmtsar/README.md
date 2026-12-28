# InSAR.dev Preprocessors: Python Ecosystem for Interferometric Synthetic Aperture Radar

Process SLC and RAW SAR imagery and perform SAR and InSAR analysis using interactive Jupyter notebooks or Python scripts. Run locally, on servers, or on Google Colab. InSAR.dev provides **pure Python, cross-platform libraries** with **high performance and low memory usage**, using Numba’s LLVM-based just-in-time compilation **without requiring external binaries**.

Supported missions: **ALOS-1, ALOS-2, ENVISAT, ERS-1, ERS-2, NISAR, and Sentinel-1.**

## Features

- **Per-frame processing** — each frame/burst/subswath processed independently on a geocoded grid, no frame stitching required
- **Geometric and xcorr coregistration** — frames aligned to a reference via radar-to-geographic transforms with differential topo phase correction between reference and repeat geometries, refined by xcorr for ALOS-1, ALOS-2, ENVISAT, ERS-1, ERS-2 and NISAR
- **Dual-polarization support** — all polarization channels (VV+VH or HH+HV) processed together
- **Precise orbit integration** — the orbit stored in each Sentinel-1 burst by the download, or, for a burst without it, the restituted and precise orbit files of the data folder; the precise orbit embedded in the ENVISAT and ERS products
- **DEM preparation** — geocoding and coordinate transformations to a common geographic grid
- **User-defined coordinate system and resolution** — output in any EPSG projection at any resolution, from small large-area overviews to precise local analysis grids
- **Solid Earth tidal phase correction** — per-date tidal displacement projected onto the radar line-of-sight using IERS 2003 solid Earth tide model and satellite look vectors, computed efficiently via 2×2 radar-grid corner interpolation
- **Geocoded Zarr output** — stacks stored as Zarr v3 with per-pixel azi, rng, and elevation; the samples are int16 to keep the stacks small, which limits the amplitude of the brightest samples (NISAR first) and never their phase

## License

This software is released under the **BSD 3-Clause License**.
See [LICENSE](https://github.com/InSARdev/core/blob/main/insardev_pygmtsar/LICENSE) for full terms.

## Contact

- Author: Aleksei Pechnikov
- Email: alexey@pechnikov.dev
- ORCID: https://orcid.org/0000-0001-9626-8615

## Bug Reports

Bug reports and suggestions are welcome via the project's issue tracker.
